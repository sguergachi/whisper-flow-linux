"""One test for each fault found by reading the whole code base (Dec 2026).

Each failed on the code as it was, or on the first attempt at mending it, bar
the Windows half of the engine one. They share a file because they
share an origin, not a module; the behaviour each one guards is in its name.
"""

import http.server
import sys
import threading
import time
import types
from unittest.mock import Mock, patch

import numpy as np
import pytest

from .test_audio import _live_recorder
from .test_failure_report import _clipboard, daemon  # noqa: F401
from .test_hotkey_win import listener  # noqa: F401


def _app():
    from whisper_flow.app import WhisperFlow
    app = WhisperFlow.__new__(WhisperFlow)
    app.system_manager = Mock()
    app.system_manager.paste_text.return_value = True
    app.audio_recorder = Mock()
    app.config = Mock()
    app.transcription_service = Mock()
    app._aborted = False
    app._discarded = False
    return app


def _quiet_daemon(daemon):  # noqa: F811
    """Everything around _record_audio_thread that is not under test."""
    daemon.notify = Mock()
    daemon._ensure_backend_running = Mock(return_value=False)
    daemon._stop_recording = Mock()
    daemon._release_stuck_modifiers = Mock()
    daemon._finish_processing = Mock()
    daemon.config.local_whisper_url = "http://x"
    daemon.config.auto_stop_silence_duration = 2.0
    daemon.backend._process = None
    daemon.backend.cli_mode.return_value = False


def _watch(daemon, loops, start):  # noqa: F811
    """Run the watchdog for `loops` ticks on a clock that only it moves."""
    clock, ticks = [start], [0]

    def sleep(seconds):
        clock[0] += max(seconds, 1)
        ticks[0] += 1
        if ticks[0] > loops:
            daemon.is_running = False

    fake = types.SimpleNamespace(
        time=lambda: clock[0], monotonic=lambda: clock[0], sleep=sleep,
        strftime=time.strftime)
    with patch("whisper_flow.daemon.time", fake):
        daemon._watchdog_loop()


# --- transcripts -----------------------------------------------------------

@pytest.mark.parametrize("text", [
    "42", "555 1234", "Привет, как дела?", "你好,世界", "Γειά σου"])
def test_numbers_and_other_alphabets_are_speech(text):
    from whisper_flow.transcription import is_hallucination
    assert not is_hallucination(text)


def test_a_recording_can_never_be_longer_than_the_speech_worker_accepts():
    from whisper_flow.config import MAX_RECORDING_SECONDS, Config
    assert Config(max_recording_duration=1800).max_recording_duration \
        == MAX_RECORDING_SECONDS < 600


# --- dictation -------------------------------------------------------------

def test_escape_while_an_auto_dictation_is_transcribed_pastes_nothing(
        daemon, tmp_path):  # noqa: F811
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    app = _app()
    daemon.auto_transcribe_app = app
    app.audio_recorder.record_until_silence.return_value = str(wav)
    daemon.is_recording = True
    daemon.current_mode = "auto_transcribe"
    daemon.stop_recording_event = threading.Event()

    def cancelled_meanwhile(_path):
        daemon.cancel_recording()
        return "hello"

    app._transcribe_allowing_for_a_whisper = cancelled_meanwhile
    app.run_voice_flow_auto_stop(2.0)
    app.system_manager.paste_text.assert_not_called()


def test_a_failed_auto_dictation_is_reported(daemon):  # noqa: F811
    app = _app()
    app._process_recorded_audio = lambda _path: False
    app.audio_recorder.record_until_silence.return_value = "/x.wav"
    _quiet_daemon(daemon)
    daemon.auto_transcribe_app = app
    daemon._report_failure = Mock()
    daemon._record_audio_thread("auto_transcribe")
    daemon._report_failure.assert_called_once()


def test_holding_the_key_in_silence_leaves_the_clipboard_alone(
        daemon, tmp_path):  # noqa: F811
    copied = _clipboard(daemon)
    app = _app()
    app._live = None
    app._transcribe_allowing_for_a_whisper = lambda _path: None

    def record(*_args, **_kwargs):
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"x")
        return str(wav)

    app.audio_recorder.record_push_to_talk = record
    app.config.live_interval = 1.0
    app.config.sample_rate = 16000
    app.system_manager = daemon.transcribe_app.system_manager
    daemon.transcribe_app = app
    _quiet_daemon(daemon)
    daemon._record_audio_thread("transcribe")
    assert "text" not in copied


def test_a_second_press_stops_an_auto_dictation(daemon):  # noqa: F811
    daemon.is_recording = daemon.is_processing = True
    daemon.current_mode = "auto_transcribe"
    daemon.stop_recording_event = threading.Event()
    daemon.recording_start_time = time.time()
    daemon._handle_hotkey_press("transcribe")
    assert daemon.stop_recording_event.is_set()


# --- the daemon ------------------------------------------------------------

def test_compatibility_mode_is_not_mistaken_for_a_crashing_engine(
        daemon):  # noqa: F811
    told = []
    daemon.notify = told.append
    daemon.watchdog_interval = 2.0
    daemon.max_recording_duration = 300.0
    daemon.config.local_whisper_url = ""
    daemon.backend._process = None
    daemon.backend.cli_mode.return_value = True
    daemon.backend.working_model.return_value = "ggml-base.en"
    daemon.is_running = True
    daemon.is_recording = daemon.is_processing = False
    _watch(daemon, 90, 1e9)
    assert not [line for line in told if "crashing" in line]


def test_the_watchdog_lets_the_recorder_end_a_full_length_recording(
        daemon):  # noqa: F811
    """Both limits are the same number, and the recorder has to win."""
    daemon.watchdog_interval = 2.0
    daemon.max_recording_duration = 60.0
    daemon.notify = Mock()
    daemon._external_server = True
    daemon.processing_lock.acquire()
    daemon.is_processing = daemon.is_recording = daemon.is_running = True
    daemon.current_mode = "transcribe"
    daemon.stop_recording_event = threading.Event()
    done = threading.Event()
    daemon.recording_thread = threading.Thread(target=done.wait)
    daemon.recording_thread.start()
    daemon.recording_start_time = 1e9
    try:
        _watch(daemon, 5, 1e9 + 58)
        assert daemon.is_recording and daemon.is_processing
    finally:
        done.set()
        daemon.recording_thread.join()


def test_a_server_of_the_users_own_is_never_swapped_for_ours(
        daemon):  # noqa: F811
    daemon.config.local_whisper_url = "http://192.0.2.9:8080"
    daemon._external_server = True          # as __init__ reads it
    daemon.backend._process = None
    daemon.backend.cli_mode.return_value = False
    daemon.backend.working_model.return_value = "ggml-base.en"
    daemon.backend.is_installed.return_value = True
    daemon._backend_start = Mock(return_value="http://127.0.0.1:8178")
    daemon._warm_backend_for_recording()
    for thread in threading.enumerate():
        if thread.name == "whisper-flow-backend-warm":
            thread.join(5)
    assert daemon.config.local_whisper_url == "http://192.0.2.9:8080"


def test_a_restart_that_cannot_start_leaves_the_app_running(
        daemon, monkeypatch):  # noqa: F811
    from whisper_flow import daemon as module
    monkeypatch.setattr(module.restart, "systemd_unit_active", lambda: False)

    def refuse(*_args, **_kwargs):
        raise OSError("blocked")

    monkeypatch.setattr(module.restart, "_spawn", refuse)
    daemon.is_running = True
    daemon.reload_daemon()
    assert daemon.is_running


def test_a_restart_works_without_systemd(daemon, monkeypatch):  # noqa: F811
    from whisper_flow import daemon as module
    monkeypatch.setattr(module.restart, "systemd_unit_active", lambda: False)
    spawned = Mock()
    monkeypatch.setattr(module.restart, "_spawn", spawned)
    daemon.is_running = True
    daemon.reload_daemon()
    spawned.assert_called_once()
    assert not daemon.is_running


def test_a_leftover_address_of_our_own_does_not_stop_the_engine_healing(
        daemon):  # noqa: F811
    """The Linux installer used to write it into every config."""
    daemon.config.local_server_port = 8082
    daemon._external_server = True
    app = daemon.transcribe_app
    app.transcription_service.local_url = "http://127.0.0.1:8082"
    answers = iter([RuntimeError("Cannot reach 127.0.0.1"), "words"])

    def transcribe(*_args, **_kwargs):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    app.transcription_service.transcribe_audio = transcribe
    daemon._ensure_backend_running = Mock(return_value=True)
    assert daemon._healing_transcribe(app)("a.wav") == "words"
    assert not daemon._external_server


def test_escape_closes_the_microphone_before_waiting_for_live_typing(
        daemon):  # noqa: F811
    order = []
    daemon.is_recording = True
    daemon.current_mode = "transcribe"
    daemon.transcribe_app.abort = lambda: order.append("live typing")
    daemon._stop_recording = lambda: order.append("microphone")
    daemon.cancel_recording()
    assert order == ["microphone", "live typing"]
    assert daemon.transcribe_app.audio_recorder.cancel_requested is True


def test_a_tap_just_after_the_pause_does_not_start_another_recording(
        daemon):  # noqa: F811
    daemon.is_recording = False
    daemon.is_processing = True
    daemon._ended_itself_at = time.monotonic()
    daemon._handle_hotkey_press("auto_transcribe")
    assert daemon.request_queue.empty()
    # A later one is a request for the next dictation.
    daemon._ended_itself_at = time.monotonic() - 60
    daemon._handle_hotkey_press("auto_transcribe")
    assert daemon.request_queue.qsize() == 1


# --- microphones -----------------------------------------------------------

def test_a_dead_chosen_microphone_costs_one_dictation_not_every_other():
    recorder = _live_recorder(pinned=7)
    loud = [(np.zeros(480, dtype=np.int16) + 500).tobytes()] * 40
    dead = [b"\0" * 960] * 40
    used = []
    for _ in range(6):
        device = recorder._input_device_index()
        used.append(device)
        recorder._last_open_device = (device, "name")
        recorder._note_capture_result(dead if device == 7 else loud, 2.0)
    assert used.count(7) == 1


def test_an_unplugged_microphone_stays_chosen_in_settings():
    pytest.importorskip("gi")
    from whisper_flow import settings_gtk
    window = types.SimpleNamespace(
        _rows={"mic_device_index": Mock()},
        _choice_values={"mic_device_index": "7"},
        _current={"mic_device_index": "7"},
        config=types.SimpleNamespace(mic_device_index=7))
    owner = next(c for c in vars(settings_gtk).values()
                 if isinstance(c, type) and "_apply_mics" in vars(c))
    owner._apply_mics(window, [(3, "Laptop mic")], None, "Laptop mic")
    assert window._choice_values["mic_device_index"] == "7"


# --- hotkeys ---------------------------------------------------------------

def test_a_tap_key_outside_the_chord_is_seen_while_the_hook_lives(
        listener):  # noqa: F811
    module = listener._module
    listener.register_hotkey("ptt", "super+alt", lambda: None)
    listener.register_hotkey("auto", "ctrl", lambda: None, tap=True)
    listener._hook = types.SimpleNamespace(
        state=set(), usable=lambda: True, changed_at=0.0, exited=lambda: False)
    ctrl = module.NAME_TO_VK["ctrl"]

    def held(vk):
        return module.HELD_MASK if vk == ctrl else 0

    down = listener._read_keys(listener._watched, held)
    time.sleep(module.HOOK_BLIND_AFTER_S + 0.05)
    listener._read_keys(listener._watched, held)
    assert ctrl in down
    assert not listener._hook_blind


@pytest.mark.skipif(sys.platform == "win32", reason="evdev is Linux's")
def test_an_unknown_key_does_not_shrink_the_shortcut():
    """ctrl+<typo> was read as plain ctrl, which then fired on every ctrl."""
    from whisper_flow.hotkey_evdev_observer import EvdevHotkeyObserver
    assert (EvdevHotkeyObserver._parse_key_string("ctrl+nonsense")
            != EvdevHotkeyObserver._parse_key_string("ctrl"))


def test_a_portal_that_drops_the_session_reads_as_dead_not_failed():
    from whisper_flow.hotkey_portal import PortalHotkeyListener
    portal = PortalHotkeyListener.__new__(PortalHotkeyListener)
    released = Mock()
    portal._lock = threading.Lock()
    portal._running = portal._bound = True
    portal._lost = False
    portal._bind_error = None
    portal._bindings = {"ptt": ("super+alt", Mock(), released)}
    portal._callbacks = Mock()
    portal._io = Mock()
    portal._session_lost()
    portal._callbacks.put.assert_called_once_with(("ptt", "release", released))
    portal._io.quit_loop.assert_called_once_with()
    assert not portal._bound and not portal.bind_pending
    assert portal._bind_error is None


# --- pasting and the clipboard ---------------------------------------------

def _x11(monkeypatch, returncode):
    from whisper_flow import system
    manager = system.SystemManager.__new__(system.SystemManager)
    manager._is_wayland = lambda: False
    order = []
    manager.copy_to_clipboard = lambda text: order.append("copy") or True
    monkeypatch.setattr(system.shutil, "which", lambda name: "/usr/bin/" + name)

    def run(command, **_kwargs):
        order.append(command[0])
        return Mock(returncode=returncode)

    monkeypatch.setattr(system.subprocess, "run", run)
    return manager, order


def test_x11_paste_copies_the_words_before_pressing_the_key(monkeypatch):
    manager, order = _x11(monkeypatch, returncode=0)
    assert manager._paste_linux("my words")
    assert order[0] == "copy" and len(order) > 1


def test_x11_paste_that_was_refused_is_a_failure(monkeypatch):
    manager, _order = _x11(monkeypatch, returncode=1)
    assert not manager._paste_linux("my words")


def test_a_busy_clipboard_does_not_lose_what_the_user_had_copied():
    from whisper_flow.clipboard_win import Paster
    paster = Paster()
    paster._hwnd = 1
    api = paster._api = Mock()
    opens = iter([0, 1, 1, 1, 1])
    api.OpenClipboard.side_effect = lambda _hwnd: next(opens)
    api.GetClipboardOwner.return_value = 1
    paster._saved = [(13, b"theirs")]
    paster._lent = True
    paster._restore()
    api.SetClipboardData.assert_not_called()
    paster._restore()
    assert api.SetClipboardData.called


def test_pasting_recovers_after_a_restore_ran_out_of_tries():
    from whisper_flow.clipboard_win import Paster
    paster = Paster()
    paster._start = lambda: True
    paster._outstanding = True
    paster._timer = None
    paster._restore_tries = 99
    paster._schedule_restore = Mock()
    assert paster.paste("words", Mock()) is None
    paster._schedule_restore.assert_called_once()
    assert paster._restore_tries == 0


# --- the engine ------------------------------------------------------------

@pytest.mark.parametrize(("platform", "expected"),
                         [("linux", False), ("win32", True)])
def test_only_windows_falls_back_to_the_command_line_engine(
        monkeypatch, platform, expected):
    from whisper_flow import backend
    engine = backend.LocalBackend.__new__(backend.LocalBackend)
    engine._resident = Mock(alive=False)
    engine._ready = True
    engine.set_cli_mode = Mock()
    monkeypatch.setattr(backend.sys, "platform", platform)
    engine.note_crash(1)
    assert engine.set_cli_mode.called is expected


def test_an_unreadable_model_is_not_taken_for_a_broken_one():
    from whisper_flow import backend
    path = Mock()
    path.exists.side_effect = PermissionError("in use")
    assert backend._verify_model_file("ggml-base.en-q8_0", path)


def test_exit_does_not_wait_for_a_model_that_is_still_loading(tmp_path):
    from whisper_flow import backend
    engine = backend.LocalBackend.__new__(backend.LocalBackend)
    engine.config = Mock(config_dir=tmp_path)
    engine._lock = threading.RLock()
    engine._closing = False
    engine._resident = engine._process = engine._active_port = None
    ended, holding = threading.Event(), threading.Event()
    engine._loading = Mock()
    engine._loading.poll.return_value = None
    engine._loading.kill.side_effect = ended.set

    def load():
        with engine._lock:
            holding.set()
            ended.wait(30)

    loader = threading.Thread(target=load)
    loader.start()
    holding.wait(5)
    began = time.monotonic()
    engine.close()
    loader.join(5)
    assert time.monotonic() - began < 4
    engine.resident_available = lambda: True
    assert engine.start("ggml-base.en-q8_0") is None


def test_a_sign_in_page_is_not_saved_as_a_model(tmp_path):
    from whisper_flow import backend

    class SignIn(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            page = b"<html>log in to the wifi</html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *_args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), SignIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    target = tmp_path / "model.bin"
    # The retries wait between tries, and this answer does not change.
    clock = types.SimpleNamespace(sleep=lambda _s: None, time=time.time,
                                  monotonic=time.monotonic)
    try:
        with patch.object(backend, "time", clock), \
                pytest.raises(Exception, match="web page"):
            backend._download(f"http://127.0.0.1:{server.server_port}/m", target)
    finally:
        server.shutdown()
        server.server_close()
    assert not target.exists()


def test_releasing_a_lost_install_lock_leaves_the_new_holders_alone(tmp_path):
    from whisper_flow import backend
    lock = backend._acquire_install_lock(tmp_path)
    lock.write_text("another process", encoding="utf-8")
    backend._release_install_lock(lock)
    assert lock.read_text(encoding="utf-8") == "another process"


# --- updates and saving ----------------------------------------------------

def test_an_update_that_would_not_install_is_offered_again(monkeypatch):
    from whisper_flow import updater
    for name in ("_pending_update", "_pending_version", "_checked_version"):
        monkeypatch.setattr(updater, name, None)
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "_discover_update", object)
    monkeypatch.setattr(updater, "_version_of", lambda _update: "9.9")
    monkeypatch.setattr(updater, "_fetch_with_retries", lambda *a, **k: True)

    def busy(*_args):
        raise RuntimeError("busy")

    monkeypatch.setattr(updater, "_apply_update", busy)
    assert updater.download_in_background() == "9.9"
    assert updater.apply_pending() is False
    assert updater.download_in_background() == "9.9"


def test_two_writers_never_lose_each_others_settings(tmp_path):
    from whisper_flow import envfile
    path = tmp_path / ".env"
    path.write_text("", encoding="utf-8")
    errors = []

    def write(key):
        for i in range(60):
            try:
                envfile.set_values(path, {key: str(i)})
            except Exception as e:
                errors.append(e)

    writers = [threading.Thread(target=write, args=(key,)) for key in "AB"]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()
    assert not errors
    assert envfile.get(path, "A") == envfile.get(path, "B") == "59"


# --- nothing that looks like an attack -------------------------------------
# The app runs on machines watched by Cortex XDR, which has killed it once.

def test_no_code_starts_a_shell_on_windows():
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / "src" / "whisper_flow"
    for path in source.glob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        for name in ('"powershell', '"cmd.exe', '"cmd", "/', '"wmic', '"schtasks',
                     '"taskkill', '"reg"', "shell=true", "securitycenter2"):
            assert name not in text, f"{path.name} uses {name}"


def test_windows_messages_go_through_the_tray_icon(monkeypatch):
    from whisper_flow import system
    monkeypatch.setattr(system, "IS_WINDOWS", True)
    monkeypatch.setattr(system.subprocess, "Popen",
                        Mock(side_effect=AssertionError("started a process")))
    manager = system.SystemManager(Mock(
        notifications_enabled=True, notification_min_interval=5.0))
    manager.notify("no tray yet")           # the log, and no process
    tray = Mock()
    manager.tray = lambda: tray
    manager.notify("No speech heard")
    tray.notify.assert_called_once_with("No speech heard", "Whisper Flow")


def test_what_is_said_before_the_tray_is_up_is_shown_once_it_is(
        daemon):  # noqa: F811
    daemon.notify = types.MethodType(type(daemon).notify, daemon)
    daemon._tray_starting = True
    daemon.tray_icon = None
    daemon.notify("No speech model yet")
    daemon.tray_icon = icon = Mock()
    daemon.transcribe_app.system_manager.should_notify.return_value = True
    daemon._tray_is_up(icon)
    assert icon.visible is True
    icon.notify.assert_called_once_with("No speech model yet", "Whisper Flow")


def test_retries_of_a_blank_recording_share_one_file(tmp_path, monkeypatch):
    import os
    import wave
    from pathlib import Path

    audio = tmp_path / "speech.wav"
    tone = (np.sin(np.arange(32000) / 12) * 90).astype(np.int16)
    with wave.open(str(audio), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(tone.tobytes())
    app = _app()
    app.config = Mock(config_dir=tmp_path / "config",
                      smart_voice_amplification=True)
    heard = []
    app.transcription_service.transcribe_audio = (
        lambda path, **_kw: heard.append(path))
    app._finalize_audio_debug = lambda **_kw: None
    app._copy_debug_wav = lambda *_args: None
    deleted = []
    unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (
        os.path.exists(self) and deleted.append(self.name),
        unlink(self, *a, **k))[1])
    app._transcribe_allowing_for_a_whisper(str(audio))
    assert len(heard) > 2, "the retries did not run"
    assert deleted == ["speech.wav.retry.wav"]

"""Tests for what the user gets when something fails.

A toast holds one line. The rule these pin down is that every failure the
user sees also puts the log that explains it on the clipboard, so it can be
pasted into a message rather than described from memory.
"""

import sys
import tempfile
from unittest.mock import Mock, patch

import pytest

from whisper_flow import logging as wf_logging
from whisper_flow.daemon import WhisperFlowDaemon


@pytest.fixture(autouse=True)
def clean_log():
    wf_logging.clear_log()
    yield
    wf_logging.clear_log()


@pytest.fixture
def daemon():
    with (
        patch("whisper_flow.daemon.Config") as config_class,
        patch("whisper_flow.daemon.WhisperFlow"),
        patch("whisper_flow.daemon.HotkeyManager"),
        patch("whisper_flow.daemon.HUD"),
        patch("whisper_flow.daemon.LocalBackend"),
    ):
        config = Mock()
        config.hotkey_transcribe = "super+alt"
        config.hotkey_auto_transcribe = "ctrl+alt+space"
        config.local_whisper_url = None
        config.model_name = "ggml-base.en"
        config.live_transcription = True
        config.logging_enabled = False
        config_class.return_value = config
        d = WhisperFlowDaemon(tempfile.mkdtemp())

    d.backend.describe.return_value = "Windows / cpu"
    d.hud.crash_log.return_value = ""
    d.notify = Mock()
    return d


def _clipboard(daemon):
    """Capture what gets copied, and report success.

    The mock is spec'd against the real SystemManager, so if the daemon ever
    calls a clipboard method that does not exist, this fails instead of
    silently reporting "not copied" the way the shipped bug did.
    """
    from whisper_flow.system import SystemManager

    seen = {}
    manager = Mock(spec=SystemManager)
    manager.copy_to_clipboard.side_effect = (
        lambda text: seen.setdefault("text", text) is None or True
    )
    daemon.transcribe_app.system_manager = manager
    return seen


# ------------------------------------------------------------------ the ring
def test_lines_are_kept_even_when_logging_is_off():
    """The frozen Windows build has no console, so printing records nothing."""
    wf_logging.set_logging_enabled(False)
    wf_logging.log("[AUDIO] the microphone gave nothing")
    assert "the microphone gave nothing" in wf_logging.recent_log()


def test_the_ring_does_not_grow_without_bound():
    for i in range(wf_logging._RING_SIZE + 50):
        wf_logging.log(f"line {i}")
    kept = wf_logging.recent_log(10_000).splitlines()
    assert len(kept) == wf_logging._RING_SIZE
    assert "line 0" not in wf_logging.recent_log(10_000)


def test_logging_never_raises_on_an_awkward_argument():
    class Hostile:
        def __str__(self):
            raise RuntimeError("nope")

    wf_logging.log(Hostile())           # must not propagate


# --------------------------------------------------------------- the report
def test_a_failure_copies_the_log_that_explains_it(daemon):
    seen = _clipboard(daemon)
    wf_logging.log("[AUDIO] no frames captured - the microphone gave nothing")
    daemon._report_failure("Recording failed (transcribe)")

    report = seen["text"]
    assert "the microphone gave nothing" in report
    assert "Recording failed (transcribe)" in report
    assert "super+alt" in report                 # the binding actually in use
    assert "ggml-base.en" in report


def test_the_notification_says_the_details_were_copied(daemon):
    _clipboard(daemon)
    daemon._report_failure("Recording failed")
    assert "on your clipboard" in daemon.notify.call_args[0][0]


def _run_dictation(daemon, outcome):
    """Run one push-to-talk dictation whose flow does `outcome(app)`."""
    app = daemon.transcribe_app
    app.run_voice_flow_push_to_talk_live.side_effect = (
        lambda **kwargs: outcome(app))
    daemon._ensure_backend_running = Mock(return_value=False)
    daemon._stop_recording = Mock()
    daemon._release_stuck_modifiers = Mock()
    daemon._finish_processing = Mock()
    daemon._record_audio_thread("transcribe")
    return daemon._finish_processing.call_args


def test_failed_typing_keeps_the_transcript_instead_of_overwriting_it(daemon):
    """The lock held the words: they go on the clipboard, and the pill says so.

    Not a "Dictation failed" notification - nothing failed, the field the
    dictation started in could not be reached and so nothing was typed
    anywhere else.
    """
    seen = _clipboard(daemon)

    def held(app):
        app._undelivered_transcript = "the complete dictated sentence"
        return False

    finished = _run_dictation(daemon, held)

    assert seen["text"] == "the complete dictated sentence"
    assert finished.kwargs["toast"] == "Saved to clipboard"
    daemon.notify.assert_not_called()
    # Diagnostics remain available via Copy last error.
    assert "transcript kept on the clipboard" in daemon._last_failure


def test_a_clipboard_that_refuses_the_held_words_is_a_failure(daemon):
    from whisper_flow.system import SystemManager
    manager = Mock(spec=SystemManager)
    manager.copy_to_clipboard.return_value = False
    daemon.transcribe_app.system_manager = manager

    def held(app):
        app._undelivered_transcript = "the complete dictated sentence"
        return False

    finished = _run_dictation(daemon, held)

    assert finished.kwargs["toast"] is None
    assert "Dictation failed" in daemon.notify.call_args[0][0]


def test_words_pasted_from_the_clipboard_say_so_on_the_pill(daemon):
    """A dictation that ended on the clipboard still succeeded."""
    def kept(app):
        app._saved_to_clipboard = True
        return True

    assert _run_dictation(daemon, kept).kwargs["toast"] == "Saved to clipboard"


def test_typed_words_show_no_label(daemon):
    assert _run_dictation(daemon, lambda app: True).kwargs["toast"] is None


def test_the_label_shows_after_the_pill_and_before_the_next_dictation(daemon):
    """Shown on top of a queued recording, it would replace its pill."""
    import queue as queue_module
    order = []
    daemon.is_processing = True
    daemon.request_queue = queue_module.Queue()
    daemon._update_apply_deferred = False
    daemon.hotkey_manager.sweep_input = Mock()
    daemon._take_down_overlay = Mock(side_effect=lambda: order.append("down"))
    daemon.hud.toast = Mock(side_effect=lambda text: order.append(text))
    daemon._process_next_in_queue = Mock(
        side_effect=lambda: order.append("next"))

    daemon._finish_processing("transcribe", toast="Saved to clipboard")

    assert order == ["down", "Saved to clipboard", "next"]


def test_no_label_unless_one_is_asked_for(daemon):
    import queue as queue_module
    daemon.is_processing = True
    daemon.request_queue = queue_module.Queue()
    daemon._update_apply_deferred = False
    daemon._take_down_overlay = Mock()
    daemon._finish_processing("transcribe")
    daemon.hud.toast.assert_not_called()


def test_a_failure_is_still_announced_when_the_clipboard_refuses(daemon):
    from whisper_flow.system import SystemManager
    manager = Mock(spec=SystemManager)
    manager.copy_to_clipboard.return_value = False
    daemon.transcribe_app.system_manager = manager
    daemon._report_failure("Recording failed")
    message = daemon.notify.call_args[0][0]
    assert "Recording failed" in message
    assert "couldn't copy" in message.lower()


def test_a_broken_clipboard_does_not_swallow_the_failure(daemon):
    from whisper_flow.system import SystemManager
    manager = Mock(spec=SystemManager)
    manager.copy_to_clipboard.side_effect = OSError("no clipboard")
    daemon.transcribe_app.system_manager = manager
    daemon._report_failure("Recording failed")
    daemon.notify.assert_called_once()


def test_a_crashing_overlay_is_included(daemon):
    """No HUD plus a failure should say why the HUD never appeared."""
    seen = _clipboard(daemon)
    daemon.hud.crash_log.return_value = "overlay exited 1\nModuleNotFoundError"
    daemon._report_failure("Recording failed")
    assert "ModuleNotFoundError" in seen["text"]


def test_a_traceback_is_included_when_there_is_one(daemon):
    seen = _clipboard(daemon)
    daemon._report_failure("Recording error", "Traceback...\nValueError: bad")
    assert "ValueError: bad" in seen["text"]


def test_an_unreachable_backend_does_not_break_the_report(daemon):
    seen = _clipboard(daemon)
    daemon.backend.describe.side_effect = RuntimeError("engine gone")
    daemon._report_failure("Recording failed")
    assert "engine gone" in seen["text"]


# ----------------------------------------------------------- copy last error
def test_the_last_error_can_be_copied_again_later(daemon):
    seen = _clipboard(daemon)
    daemon._report_failure("Recording failed")
    first = seen["text"]

    seen.clear()
    daemon.copy_last_error()
    assert seen["text"] == first                # same report, copied again


def test_copying_says_so_when_nothing_has_failed(daemon):
    _clipboard(daemon)
    daemon.copy_last_error()
    assert "No errors" in daemon.notify.call_args[0][0]


# ------------------------------------------------- the interface really exists
def test_system_manager_actually_has_the_method_the_daemon_calls():
    """The bug: the daemon called copy_to_clipboard, the method was private.

    Every other test mocked the name it wished for, so nothing noticed until
    a real failure produced an empty clipboard.
    """
    from whisper_flow.system import SystemManager

    assert callable(getattr(SystemManager, "copy_to_clipboard", None))


def test_the_daemon_only_calls_methods_system_manager_defines(daemon):
    """A spec'd mock raises on anything SystemManager does not define."""
    from whisper_flow.system import SystemManager

    manager = Mock(spec=SystemManager)
    daemon.transcribe_app.system_manager = manager
    daemon._report_failure("Recording failed (transcribe)")
    manager.copy_to_clipboard.assert_called_once()


@pytest.mark.skipif(sys.platform == "win32",
                    reason="drives the POSIX helper path; Windows is covered "
                           "for real in test_windows_native.py")
def test_the_report_reaches_a_real_system_manager(tmp_path, monkeypatch):
    """End to end through the actual class, not a mock of it.

    This is the test that would have caught the shipped bug: it exercises
    the real SystemManager, with only the platform clipboard call replaced.
    """
    from whisper_flow.config import Config
    from whisper_flow.system import SystemManager

    monkeypatch.setenv("WHISPER_FLOW_CONFIG_DIR", str(tmp_path))
    manager = SystemManager(Config(config_dir=tmp_path))

    captured = {}
    monkeypatch.setattr(manager, "_is_wayland", lambda: False)
    monkeypatch.setattr("whisper_flow.system.shutil.which",
                        lambda name: "/usr/bin/xclip" if name == "xclip" else None)

    class FakeStdin:
        def write(self, data):
            captured["data"] = data

        def close(self):
            captured["closed"] = True

    class FakeProc:
        stdin = FakeStdin()

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("whisper_flow.system.subprocess.Popen",
                        lambda *a, **k: FakeProc())

    assert manager.copy_to_clipboard("hello report") is True
    assert b"hello report" in captured["data"]


def test_a_clipboard_helper_that_stays_alive_counts_as_success(monkeypatch):
    """wl-copy and xclip keep running to serve the selection; that is normal."""
    import subprocess

    from whisper_flow.system import SystemManager

    class Stdin:
        def write(self, data): pass
        def close(self): pass

    class Lingering:
        stdin = Stdin()

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("wl-copy", timeout)

    monkeypatch.setattr("whisper_flow.system.subprocess.Popen",
                        lambda *a, **k: Lingering())
    assert SystemManager._pipe_to_clipboard(["wl-copy"], "text") is True


def test_a_helper_that_will_not_take_the_text_is_a_failure(monkeypatch):
    from whisper_flow.system import SystemManager

    class Stdin:
        def write(self, data):
            raise BrokenPipeError("gone")

        def close(self): pass

    class Dead:
        stdin = Stdin()

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr("whisper_flow.system.subprocess.Popen",
                        lambda *a, **k: Dead())
    assert SystemManager._pipe_to_clipboard(["wl-copy"], "text") is False


def test_the_press_to_listen_latency_is_reported(daemon):
    """PTL: the one number the user feels, hotkey to being able to speak."""
    from whisper_flow import logging as wf
    from whisper_flow.daemon import PressToListen

    _clipboard(daemon)
    daemon._ptl = PressToListen()
    daemon._show_hud_now()

    assert "[PTL]" in wf.recent_log()
    assert "mic open" in wf.recent_log()


def test_showing_the_overlay_survives_never_having_been_pressed(daemon):
    """Reload and other paths can show it without a press behind them."""
    _clipboard(daemon)
    daemon._ptl = None
    daemon._show_hud_now()          # must not raise
    daemon.hud.show.assert_called()


# ------------------------------------------------------- copying a good run
def test_the_log_can_be_copied_without_anything_having_failed(daemon):
    """A run that worked but felt slow is exactly what a timing question
    needs, and there was no way to hand one over."""
    from whisper_flow import logging as wf

    seen = _clipboard(daemon)
    wf.log("[PTL] 310ms press-to-listen (dispatch 2, mic open 300, overlay 6)")
    daemon.copy_log()

    assert "[PTL] 310ms" in seen["text"]
    assert "Configuration" in seen["text"]
    assert "super+alt" in seen["text"]


def test_copying_the_log_says_whether_it_worked(daemon):
    from whisper_flow.system import SystemManager

    manager = Mock(spec=SystemManager)
    manager.copy_to_clipboard.return_value = False
    daemon.transcribe_app.system_manager = manager
    daemon.copy_log()
    assert "Couldn't copy" in daemon.notify.call_args[0][0]


def test_a_broken_clipboard_does_not_take_the_tray_down(daemon):
    from whisper_flow.system import SystemManager

    manager = Mock(spec=SystemManager)
    manager.copy_to_clipboard.side_effect = OSError("clipboard locked")
    daemon.transcribe_app.system_manager = manager
    daemon.copy_log()               # a tray callback must never raise
    daemon.notify.assert_called_once()


def test_the_log_copy_carries_more_history_than_a_failure_needs(daemon):
    """A timing question spans several dictations, not one moment."""
    from whisper_flow import logging as wf

    seen = _clipboard(daemon)
    for i in range(150):
        wf.log(f"[PTL] line {i}")
    daemon.copy_log()
    assert "line 149" in seen["text"]
    assert "line 30" in seen["text"]        # well beyond a 120-line window


# ------------------------------------------------- which build is this
def test_the_report_names_the_build_not_the_source_version(tmp_path,
                                                           monkeypatch):
    """A log that cannot say which build it is cannot say what is in it.

    __version__ is the same in every build made from a commit series, so
    every log said 0.4.0 - and three builds failed and published nothing
    while we compared logs that all claimed the same version.
    """
    from whisper_flow import daemon as daemon_module

    exe = tmp_path / "whisper-flow.exe"
    exe.write_bytes(b"")
    (tmp_path / "BUILD.txt").write_text("0.4.171", encoding="utf-8")
    monkeypatch.setattr(daemon_module.sys, "executable", str(exe))

    assert daemon_module.build_version() == "0.4.171"


def test_a_source_checkout_says_so_rather_than_inventing_a_build(tmp_path,
                                                                 monkeypatch):
    from whisper_flow import daemon as daemon_module

    exe = tmp_path / "python.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(daemon_module.sys, "executable", str(exe))

    assert "source" in daemon_module.build_version()


def test_an_unreadable_stamp_is_not_allowed_to_break_the_report(tmp_path,
                                                                monkeypatch):
    """This runs while building a failure report; raising here loses it."""
    from whisper_flow import daemon as daemon_module

    monkeypatch.setattr(daemon_module.sys, "executable", "\0not a path")
    assert daemon_module.build_version()

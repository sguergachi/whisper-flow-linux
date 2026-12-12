"""The overlay's start: how soon it is ready, and what waits on it.

The first press of a session is slow on Windows because the overlay is not
there yet - a process start and a cold load of the GTK runtime, begun late and
against everything else the app is loading. What follows guards the ordering
that shortens it: the overlay is started before the daemon is built, it says
when it is actually ready, and the things that do not need to compete with it
wait their turn.

None of this can show how long a cold start takes on Windows. It checks that
the pieces which are meant to make it shorter are wired and cannot make
anything worse.
"""

import os
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from whisper_flow import hud as hud_module

ROOT = Path(__file__).resolve().parents[1]


class FakeProcess:
    def __init__(self):
        self.stdin = Mock()
        self.written = []
        self.stdin.write.side_effect = self.written.append
        self._returncode = None

    def poll(self):
        return self._returncode

    def wait(self, timeout=None):
        self._returncode = 0
        return 0

    def die(self):
        self._returncode = 1


@pytest.fixture
def hud(monkeypatch):
    monkeypatch.setattr(hud_module, "RESIDENT", True)
    monkeypatch.setattr(hud_module, "READY_POLL_S", 0.005)
    return hud_module.HUD()


def _wait_for(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


# ------------------------------------------------------------ being ready
def test_started_is_not_ready(hud, tmp_path):
    """Popen returning says a process exists, not that it can show a pill."""
    hud._process = FakeProcess()
    hud._ready_path = str(tmp_path / "hud.log.ready")
    assert hud.wait_ready(0.05) is False


def test_the_overlay_is_ready_when_it_leaves_its_marker(hud, tmp_path):
    marker = tmp_path / "hud.log.ready"
    hud._process = FakeProcess()
    hud._ready_path = str(marker)
    threading.Timer(0.05, marker.write_text, args=("1",)).start()
    assert hud.wait_ready(5) is True


def test_a_dead_overlay_is_not_waited_for(hud, tmp_path):
    process = FakeProcess()
    process.die()
    hud._process = process
    hud._ready_path = str(tmp_path / "never")
    started = time.monotonic()
    assert hud.wait_ready(10) is False
    assert time.monotonic() - started < 2, "a dead overlay must not be waited out"


def test_there_is_nothing_to_wait_for_when_none_was_ever_started(hud):
    started = time.monotonic()
    assert hud.wait_ready(10) is False
    assert time.monotonic() - started < 2


def test_an_overlay_about_to_be_spawned_is_waited_for(hud, tmp_path):
    """Between prewarm being asked for and its process existing, a waiter must
    not read the gap as there being no overlay at all."""
    hud._prewarming = True
    marker = tmp_path / "hud.log.ready"

    def spawn():
        hud._process = FakeProcess()
        hud._ready_path = str(marker)
        hud._prewarming = False
        marker.write_text("1")

    threading.Timer(0.05, spawn).start()
    assert hud.wait_ready(5) is True


def test_residency_off_has_nothing_to_wait_for(monkeypatch):
    monkeypatch.setattr(hud_module, "RESIDENT", False)
    assert hud_module.HUD().wait_ready(10) is True


def test_a_ready_overlay_that_then_dies_is_not_ready(hud, tmp_path):
    process = FakeProcess()
    hud._process = process
    marker = tmp_path / "hud.log.ready"
    marker.write_text("1")
    hud._ready_path = str(marker)
    assert hud.wait_ready(1) is True
    process.die()
    assert hud.wait_ready(0.05) is False


def test_the_overlay_is_told_where_to_say_it_is_ready(hud, monkeypatch):
    seen = {}

    def fake_popen(*args, **kwargs):
        seen.update(kwargs)
        return FakeProcess()

    monkeypatch.setattr(hud_module.subprocess, "Popen", fake_popen)
    process = hud._resident_process()
    try:
        assert process is not None
        path = seen["env"][hud_module.READY_FILE_ENV]
        assert path == hud._log_path + hud_module.READY_SUFFIX
        assert not os.path.exists(path), "the marker is the overlay's to write"
    finally:
        hud._cleanup_files()


def test_the_ready_marker_is_removed_with_the_log(hud, monkeypatch):
    monkeypatch.setattr(hud_module.subprocess, "Popen",
                        lambda *a, **k: FakeProcess())
    hud._resident_process()
    marker = hud._ready_path
    with open(marker, "w") as handle:
        handle.write("1")
    hud._cleanup_files()
    assert not os.path.exists(marker)
    assert hud._ready_path is None


def test_a_fresh_overlay_does_not_inherit_the_last_ones_readiness(
        hud, monkeypatch):
    monkeypatch.setattr(hud_module.subprocess, "Popen",
                        lambda *a, **k: FakeProcess())
    hud._ready = True
    hud._resident_process()
    try:
        assert hud._ready is False
    finally:
        hud._cleanup_files()


def test_the_overlay_marker_name_matches_on_both_sides():
    source = (ROOT / "src/whisper_flow/hud_app.py").read_text(encoding="utf-8")
    assert f'READY_FILE_ENV = "{hud_module.READY_FILE_ENV}"' in source


def test_the_overlay_says_it_is_ready_once_it_is_reading_orders():
    """Ready means the commands are being read. Before the thread starts a
    pill asked for would still wait; after it, the pipe is being drained."""
    source = (ROOT / "src/whisper_flow/hud_app.py").read_text(encoding="utf-8")
    body = source.split("def main(", 1)[1]
    assert "_signal_ready()" in body
    assert body.index("hud-commands") < body.index("_signal_ready()")
    assert body.index("win.realize()") < body.index("_signal_ready()")


def test_prewarming_reports_when_the_overlay_is_actually_ready(
        hud, monkeypatch, tmp_path):
    messages = []
    monkeypatch.setattr(hud_module, "log", messages.append)
    marker = tmp_path / "hud.log.ready"

    def start():
        hud._process = FakeProcess()
        hud._ready_path = str(marker)
        hud._started_at = time.monotonic()
        return hud._process

    monkeypatch.setattr(hud, "_resident_process", start)
    hud.prewarm()
    assert not any("ready," in m for m in messages)
    marker.write_text("1")
    assert _wait_for(lambda: any("overlay ready," in m for m in messages))


def test_prewarming_twice_starts_one_overlay(hud, monkeypatch):
    """The entry point asks, and so does the daemon, and then so does the
    hotkey setup. One process."""
    started = []
    release = threading.Event()

    def start():
        started.append(1)
        release.wait(5)
        hud._process = FakeProcess()
        return hud._process

    monkeypatch.setattr(hud, "_resident_process", start)
    hud.prewarm()
    assert _wait_for(lambda: started)
    hud.prewarm()                       # while the first is still spawning
    release.set()
    assert _wait_for(lambda: hud._process is not None)
    hud.prewarm()                       # once it is up
    time.sleep(0.05)
    assert started == [1]


# ----------------------------------------------------------- early start
def test_the_overlay_started_early_is_handed_to_the_daemon_once(monkeypatch):
    monkeypatch.setattr(hud_module, "RESIDENT", True)
    monkeypatch.setattr(hud_module, "_early", None)
    started = []
    monkeypatch.setattr(hud_module.HUD, "prewarm",
                        lambda self: started.append(self))

    hud_module.start_early()
    hud_module.start_early()            # idempotent
    assert len(started) == 1

    taken = hud_module.take_early()
    assert taken is started[0]
    assert hud_module.take_early() is None


def test_nothing_is_started_early_where_the_overlay_is_not_resident(
        monkeypatch):
    monkeypatch.setattr(hud_module, "RESIDENT", False)
    monkeypatch.setattr(hud_module, "_early", None)
    hud_module.start_early()
    assert hud_module.take_early() is None


def test_starting_early_never_stops_the_app(monkeypatch):
    monkeypatch.setattr(hud_module, "RESIDENT", True)
    monkeypatch.setattr(hud_module, "_early", None)
    monkeypatch.setattr(hud_module.HUD, "prewarm",
                        Mock(side_effect=OSError("no")))
    hud_module.start_early()
    assert hud_module.take_early() is None


def test_the_daemon_adopts_the_overlay_started_early(tmp_path, monkeypatch):
    from unittest.mock import patch

    from whisper_flow import daemon as daemon_module

    early = hud_module.HUD()
    monkeypatch.setattr(daemon_module, "take_early_hud", lambda: early)
    with (
        patch("whisper_flow.daemon.Config") as config,
        patch("whisper_flow.daemon.WhisperFlow"),
        patch("whisper_flow.daemon.HotkeyManager"),
        patch("whisper_flow.daemon.LocalBackend"),
    ):
        config.return_value = Mock()
        daemon = daemon_module.WhisperFlowDaemon(tmp_path)
    assert daemon.hud is early


def test_the_daemon_builds_its_own_overlay_when_none_was_started(
        tmp_path, monkeypatch):
    from unittest.mock import patch

    from whisper_flow import daemon as daemon_module

    monkeypatch.setattr(daemon_module, "take_early_hud", lambda: None)
    with (
        patch("whisper_flow.daemon.Config") as config,
        patch("whisper_flow.daemon.WhisperFlow"),
        patch("whisper_flow.daemon.HotkeyManager"),
        patch("whisper_flow.daemon.LocalBackend"),
    ):
        config.return_value = Mock()
        daemon = daemon_module.WhisperFlowDaemon(tmp_path)
    assert isinstance(daemon.hud, hud_module.HUD)


def _main_win_source() -> str:
    return (ROOT / "src/whisper_flow/__main__win__.py").read_text(
        encoding="utf-8")


def test_the_entry_point_starts_the_overlay_before_importing_the_daemon():
    """The daemon module is a long list of imports, and building the daemon is
    three audio scans. Neither is the overlay's business, and both ran first."""
    body = _main_win_source().split("def main(", 1)[1]
    assert "_start_overlay_early()" in body
    assert body.index("_start_overlay_early()") < body.index(
        "from whisper_flow.daemon import")


def test_the_entry_point_leaves_hooks_and_children_alone():
    """Velopack's hooks, --hud and --settings are not the daemon. An overlay
    started for an installer hook would be started for nothing."""
    body = _main_win_source().split("def main(", 1)[1]
    early = body.index("_start_overlay_early()")
    for guard in ('"--hud" in sys.argv', '"--settings" in sys.argv',
                  '"--selftest" in sys.argv', "if hook:"):
        assert body.index(guard) < early, guard


def test_a_second_copy_does_not_start_an_overlay(monkeypatch):
    import importlib

    main_win = importlib.import_module("whisper_flow.__main__win__")
    started = []
    monkeypatch.setattr(hud_module, "start_early",
                        lambda: started.append(1))
    monkeypatch.setattr(main_win, "_another_instance_running", lambda: True)
    main_win._start_overlay_early()
    assert started == []

    monkeypatch.setattr(main_win, "_another_instance_running", lambda: False)
    main_win._start_overlay_early()
    assert started == [1]


def test_looking_for_another_instance_does_not_take_the_mutex():
    """Taking it here would make the daemon's own check, later, see itself."""
    source = _main_win_source()
    body = source.split("def _another_instance_running(", 1)[1].split(
        "\ndef ", 1)[0]
    assert "OpenMutexW" in body and "CreateMutexW" not in body


# ----------------------------------------------- what waits for the overlay
@pytest.mark.real_settings_prewarm
def test_the_settings_window_waits_for_the_overlay(tmp_path, monkeypatch):
    """Both are GTK processes loading the same runtime off the same disk, and
    the one a first press needs is the overlay."""
    from unittest.mock import patch

    from whisper_flow import daemon as daemon_module

    monkeypatch.setattr(daemon_module.sys, "platform", "win32")
    monkeypatch.setattr(daemon_module, "_has_display", lambda: True)
    with (
        patch("whisper_flow.daemon.Config"),
        patch("whisper_flow.daemon.WhisperFlow"),
        patch("whisper_flow.daemon.HotkeyManager"),
        patch("whisper_flow.daemon.LocalBackend"),
    ):
        daemon = daemon_module.WhisperFlowDaemon(tmp_path)
    order = []
    gate = threading.Event()
    daemon.hud = Mock()
    daemon.hud.wait_ready.side_effect = lambda t: (
        order.append("overlay"), gate.wait(5))[1]
    daemon._start_tool_window = lambda *a, **k: order.append("settings") or True

    daemon.prewarm_settings()
    assert _wait_for(lambda: order == ["overlay"])
    time.sleep(0.05)
    assert order == ["overlay"], "settings started before the overlay was ready"
    gate.set()
    assert _wait_for(lambda: order == ["overlay", "settings"])
    daemon.hud.wait_ready.assert_called_once_with(
        daemon_module.SETTINGS_WAITS_FOR_OVERLAY_S)


# ---------------------------------------------------------- the press path
def test_preparing_never_waits_on_a_lock_held_across_a_spawn(hud, monkeypatch):
    """The lock is held while the overlay's process starts, which on a machine
    that scans new processes is seconds. prepare is on the path to the
    microphone; it must not be the thing that waits."""
    process = FakeProcess()
    hud._process = process
    monkeypatch.setattr(hud_module, "PREPARE_LOCK_WAIT_S", 0.02)
    held, release = threading.Event(), threading.Event()

    def spawn():
        with hud._lock:
            held.set()
            release.wait(5)

    thread = threading.Thread(target=spawn)
    thread.start()
    try:
        assert held.wait(5)
        started = time.monotonic()
        assert hud.prepare("/tmp/levels") is False
        assert time.monotonic() - started < 1.0
        assert process.written == [], "nothing was sent past the lock"
    finally:
        release.set()
        thread.join()


def test_preparing_does_not_start_an_overlay_on_the_microphones_time(
        hud, monkeypatch):
    """No overlay running: starting one here is a process start with the
    microphone still closed. It is started on its own thread instead, and the
    show that follows finds it."""
    started_here = []
    monkeypatch.setattr(hud, "_resident_process",
                        lambda: started_here.append(1) or FakeProcess())
    prewarmed = []
    monkeypatch.setattr(hud, "prewarm", lambda: prewarmed.append(1))

    assert hud.prepare("/tmp/levels") is False
    assert started_here == []
    assert prewarmed == [1]


def test_a_dead_overlay_is_not_commanded_by_a_prepare(hud, monkeypatch):
    process = FakeProcess()
    process.die()
    hud._process = process
    monkeypatch.setattr(hud, "prewarm", lambda: None)
    assert hud.prepare("/tmp/levels") is False
    assert process.written == []


# ----------------------------------------------------- the overlay's side
def test_an_overlay_started_on_windows_is_above_normal_priority(
        hud, monkeypatch):
    """It loads beside the speech model, the settings window and the audio
    probes, and is the one of them somebody is waiting to see."""
    monkeypatch.setattr(hud_module, "IS_WINDOWS", True)
    seen = {}
    monkeypatch.setattr(
        hud_module.subprocess, "Popen",
        lambda *a, **k: seen.update(k) or FakeProcess())
    hud._resident_process()
    try:
        flags = seen["creationflags"]
        assert flags & hud_module.ABOVE_NORMAL_PRIORITY_CLASS
        assert flags & hud_module.CREATE_NO_WINDOW
        assert flags & hud_module.CREATE_NEW_PROCESS_GROUP
    finally:
        hud._cleanup_files()


def test_orders_are_posted_at_one_priority_so_they_stay_in_order():
    source = (ROOT / "src/whisper_flow/hud_app.py").read_text(encoding="utf-8")
    loop = source.split("def _command_loop(", 1)[1].split(
        "\ndef _signal_ready", 1)[0]
    assert "GLib.idle_add" not in loop, (
        "an order posted at another priority can overtake one sent before it")
    helper = source.split("def _post(", 1)[1].split("\n\n\n", 1)[0]
    assert "PRIORITY_DEFAULT" in helper


_ORDERS_CHILD = """
import io, sys
sys.path.insert(0, sys.argv[1] + "/src")
import gi
gi.require_version("Gtk", "4.0")
from whisper_flow import hud_app

posted = []
hud_app._post = lambda fn, *args: posted.append((fn.__name__, args))

class Win:
    def begin_prepare(self): pass
    def begin_show(self): pass
    def begin_processing(self): pass
    def begin_hide(self): pass

class Done(Exception):
    pass

def leave(code):
    raise Done()

hud_app.os._exit = leave
live = sys.argv[2]
gone = sys.argv[2] + ".gone"
sys.stdin = io.StringIO(
    f"prepare 1,2 1 {gone}\\n"
    f"show - 0 {gone}\\n"
    f"processing\\n"
    f"hide\\n"
    f"prepare - 0 {live}\\n"
    f"show - 0 {live}\\n"
    f"show - 0 \\n")
try:
    hud_app._command_loop(Win())
except Done:
    pass
print([name for name, _ in posted])
print("OK")
"""


def _gtk_importable() -> bool:
    import subprocess
    import sys
    if sys.platform != "win32" and not os.environ.get("DISPLAY"):
        return False
    probe = "import gi; gi.require_version('Gtk', '4.0'); "
    if sys.platform != "win32":
        probe += "gi.require_version('Gtk4LayerShell', '1.0'); "
    probe += "from gi.repository import Gtk; Gtk.init()"
    return subprocess.run([sys.executable, "-c", probe],
                          capture_output=True, check=False).returncode == 0


@pytest.mark.skipif(not _gtk_importable(), reason="needs GTK4 and a display")
def test_a_press_that_outlived_its_recording_does_not_flash_a_pill(tmp_path):
    """Pressed before the overlay was up, the orders wait in the pipe and are
    replayed when it is. A recording that is over by then has had its level
    file deleted - putting the pill up for it is a flash, closed again by the
    level thread the moment it looked."""
    import subprocess
    import sys

    live = tmp_path / "levels"
    live.write_bytes(b"")
    result = subprocess.run(
        [sys.executable, "-c", _ORDERS_CHILD, str(ROOT), str(live)],
        capture_output=True, text=True, check=False, timeout=60)
    assert "OK" in result.stdout, result.stderr
    posted = result.stdout.splitlines()[-2]
    assert posted == str([
        "begin_processing", "begin_hide",       # the ended one: no pill
        "begin_prepare", "begin_show",          # the live one
        "begin_show",                           # no level file named: shown
    ]), posted

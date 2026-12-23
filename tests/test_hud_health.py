"""The daemon keeps the resident overlay working, not merely running.

A live overlay process used to be taken for a working one for the rest of the
session. Hung, or with a window Windows had hidden, cloaked or moved off every
screen, it went on taking orders down its pipe and showing nothing, and only
restarting the app brought the pill back. Now every show is confirmed - the
overlay answers a numbered ping from its main loop with whether the pill can
be seen - and an overlay that cannot be seen, or does not answer, is replaced
and the show sent again.

These run a real child process that speaks the real protocol (orders down
stdin, a ready marker, answers in a file beside it) with scripted answers, so
the pipe, the files and the timing are the genuine article on both platforms.
"""

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from whisper_flow import hud as hud_module

ROOT = Path(__file__).resolve().parents[1]

# One process per start. Each takes the next of FAKE_HUD_MODES (the last one
# repeats): "ok" answers that the pill is seen, "bad" that it is cloaked,
# "silent" reads its orders and never answers (a hung main loop), "deaf"
# never reads its pipe at all, and "crash" leaves with code 3 once ready.
FAKE_OVERLAY = textwrap.dedent("""
    import os, sys, time
    log = os.environ["FAKE_HUD_LOG"]
    ready = os.environ["WHISPER_FLOW_HUD_READY_FILE"]
    modes = os.environ.get("FAKE_HUD_MODES", "ok").split(",")
    try:
        with open(log, encoding="utf-8") as f:
            started = sum(1 for line in f if line.split(" ", 1)[1] == "start\\n")
    except OSError:
        started = 0
    mode = modes[min(started, len(modes) - 1)]

    def note(text):
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {text}\\n")

    note("start")
    with open(ready, "w") as f:
        f.write("1")
    if mode == "crash":
        sys.exit(3)
    if mode == "deaf":
        time.sleep(120)
    for line in sys.stdin:
        line = line.strip()
        note(line)
        if line.startswith("ping ") and mode != "silent":
            status = "ok" if mode == "ok" else "bad the window is cloaked (2)"
            scratch = ready + ".pong.tmp"
            with open(scratch, "w", encoding="utf-8") as f:
                f.write(f"{line[5:]} {status}")
            os.replace(scratch, ready + ".pong")
""")


def _until(condition, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


class Overlays:
    """What the fake overlays were told, by process."""

    def __init__(self, path: Path):
        self.path = path

    def lines(self):
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            return []
        return [line.split(" ", 1) for line in text.splitlines() if " " in line]

    def starts(self):
        return [pid for pid, what in self.lines() if what == "start"]

    def told(self, pid):
        return [what for p, what in self.lines() if p == pid and what != "start"]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    script = tmp_path / "fake_overlay.py"
    script.write_text(FAKE_OVERLAY, encoding="utf-8")
    log_path = tmp_path / "overlays.log"
    monkeypatch.setenv("FAKE_HUD_LOG", str(log_path))
    monkeypatch.setattr(hud_module, "RESIDENT", True)
    monkeypatch.setattr(hud_module, "IS_WINDOWS", sys.platform == "win32")
    monkeypatch.setattr(hud_module, "_layer_shell_library", lambda: None)
    monkeypatch.setattr(hud_module, "find_wayland_socket", lambda: None)
    # The idle check is driven by the tests that want it.
    monkeypatch.setattr(hud_module, "HEARTBEAT_S", 3600.0)
    messages = []
    monkeypatch.setattr(hud_module, "log", messages.append)
    hud = hud_module.HUD()
    monkeypatch.setattr(hud, "_overlay_command",
                        lambda: [sys.executable, str(script)])
    level = tmp_path / "rec.levels"
    level.write_text("")
    hud.overlays = Overlays(log_path)
    hud.messages = messages
    hud.level = str(level)
    yield hud
    hud.shutdown()
    # Whatever was replaced was killed; reap anything the test left behind.
    time.sleep(0.05)


def _started(hud, modes, monkeypatch):
    monkeypatch.setenv("FAKE_HUD_MODES", modes)
    hud.start_health_checks()
    hud.prewarm()
    assert _until(lambda: hud.wait_ready(0)), "the fake overlay never got ready"


# --------------------------------------------------------- confirming a show
def test_a_pill_that_is_seen_is_left_alone(rig, monkeypatch):
    _started(rig, "ok", monkeypatch)
    rig.show(level_file=rig.level)
    first = rig.overlays.starts()[0]
    assert _until(lambda: any(w.startswith("ping ")
                              for w in rig.overlays.told(first)))
    time.sleep(0.3)
    assert rig.overlays.starts() == [first]
    assert not any("replacing" in m for m in rig.messages)


def test_an_overlay_that_cannot_be_seen_is_replaced_and_shown_again(
        rig, monkeypatch):
    _started(rig, "bad,ok", monkeypatch)
    rig.show(level_file=rig.level, point=(10, 20))
    assert _until(lambda: len(rig.overlays.starts()) == 2), rig.messages
    second = rig.overlays.starts()[1]
    assert _until(lambda: f"show 10,20 0 {rig.level}"
                  in rig.overlays.told(second)), (
        "the press that found the broken overlay must still get its pill")
    assert any("cloaked" in m and "replacing" in m for m in rig.messages)


def test_a_hung_overlay_is_replaced(rig, monkeypatch):
    monkeypatch.setattr(hud_module, "SHOW_CONFIRM_S", 0.5)
    _started(rig, "silent,ok", monkeypatch)
    rig.show(level_file=rig.level)
    assert _until(lambda: len(rig.overlays.starts()) == 2), rig.messages
    assert any("did not answer" in m for m in rig.messages)
    second = rig.overlays.starts()[1]
    assert _until(lambda: any(w.startswith("show ")
                              for w in rig.overlays.told(second)))


def test_a_replacement_is_told_the_recording_is_processing(rig, monkeypatch):
    _started(rig, "bad,ok", monkeypatch)
    Path(rig.level + hud_module.PROCESSING_SUFFIX).write_text("1")
    rig.show(level_file=rig.level)
    assert _until(lambda: len(rig.overlays.starts()) == 2)
    second = rig.overlays.starts()[1]
    assert _until(lambda: "processing" in rig.overlays.told(second))
    told = rig.overlays.told(second)
    assert told.index(f"show - 0 {rig.level}") < told.index("processing")


def test_a_recording_that_is_over_is_not_shown_again(rig, monkeypatch):
    _started(rig, "bad,ok", monkeypatch)
    rig.show(level_file=rig.level)
    os.unlink(rig.level)
    assert _until(lambda: len(rig.overlays.starts()) == 2)
    time.sleep(0.5)
    second = rig.overlays.starts()[1]
    assert not any(w.startswith("show ") for w in rig.overlays.told(second))


def test_replacements_are_rationed(rig, monkeypatch):
    """A check that is wrong on some machine must not restart the overlay
    on every press for ever."""
    monkeypatch.setattr(hud_module, "REPLACE_BUDGET", 2)
    _started(rig, "bad", monkeypatch)
    for _ in range(5):
        rig.show(level_file=rig.level)
        _until(lambda: rig.wait_ready(0), timeout=10)
        time.sleep(0.4)
    assert len(rig.overlays.starts()) == 3, rig.messages
    assert any("left as it is" in m for m in rig.messages)


def test_nothing_is_confirmed_until_the_daemon_starts_the_checks(
        rig, monkeypatch):
    monkeypatch.setenv("FAKE_HUD_MODES", "bad,ok")
    rig.prewarm()
    assert _until(lambda: rig.wait_ready(0))
    rig.show(level_file=rig.level)
    time.sleep(0.6)
    first = rig.overlays.starts()[0]
    assert rig.overlays.starts() == [first]
    assert not any(w.startswith("ping ") for w in rig.overlays.told(first))


# -------------------------------------------------- between recordings
def test_an_overlay_that_died_between_recordings_is_started_again(
        rig, monkeypatch):
    monkeypatch.setattr(hud_module, "HEARTBEAT_S", 0.2)
    _started(rig, "ok", monkeypatch)
    rig._process.kill()
    assert _until(lambda: len(rig.overlays.starts()) == 2), rig.messages
    assert _until(lambda: rig.wait_ready(0))


def test_an_idle_overlay_that_stops_answering_is_replaced(rig, monkeypatch):
    monkeypatch.setattr(hud_module, "HEARTBEAT_S", 0.2)
    monkeypatch.setattr(hud_module, "HEARTBEAT_ANSWER_S", 0.2)
    _started(rig, "silent,ok", monkeypatch)
    assert _until(lambda: len(rig.overlays.starts()) == 2), rig.messages
    assert any("not answered 2 checks in a row" in m for m in rig.messages)


def test_a_crash_reaches_the_daemon_log(rig, monkeypatch):
    monkeypatch.setenv("FAKE_HUD_MODES", "crash")
    rig.prewarm()
    assert _until(lambda: any("exited with code 3" in m
                              for m in rig.messages)), rig.messages


# --------------------------------------------------------------- the pipe
def test_an_overlay_that_stops_reading_cannot_wedge_the_daemon(
        rig, monkeypatch):
    """A pipe nobody reads fills, and a write into a full pipe blocks - under
    the lock every show, hide and shutdown needs."""
    _started(rig, "deaf", monkeypatch)
    order = "x" * 20000
    began = time.monotonic()
    for _ in range(40):                 # far more than any pipe buffers
        assert rig._command(f"toast {order}") is True
    assert time.monotonic() - began < 5, "orders waited on a stalled pipe"
    assert rig._lock.acquire(timeout=1), "the lock was left held"
    rig._lock.release()
    assert any("not reading its orders" in m for m in rig.messages)
    # Nor stop it leaving: closing the pipe waits for the stuck write.
    began = time.monotonic()
    rig.shutdown()
    assert time.monotonic() - began < 6, "shutdown waited on a stalled pipe"


def test_the_answer_file_is_agreed_on_both_sides():
    source = (ROOT / "src/whisper_flow/hud_app.py").read_text(encoding="utf-8")
    assert f'PONG_SUFFIX = "{hud_module.PONG_SUFFIX}"' in source
    loop = source.split("def _command_loop(", 1)[1].split("\ndef ", 1)[0]
    assert '"ping "' in loop and "answer_ping" in loop


def test_the_daemon_starts_the_checks():
    source = (ROOT / "src/whisper_flow/daemon.py").read_text(encoding="utf-8")
    assert "self.hud.start_health_checks()" in source


@pytest.mark.skipif(sys.platform != "win32", reason="Windows pipe semantics")
def test_the_windows_overlay_is_started_without_a_console():
    flags = hud_module.CREATE_NO_WINDOW
    assert flags == subprocess.CREATE_NO_WINDOW


def _overlay_module():
    pytest.importorskip("cairo")
    pytest.importorskip("gi")
    import whisper_flow.hud_app as hud_app
    return hud_app


def test_a_pill_that_just_moved_itself_is_not_judged_by_where_it_was(
        monkeypatch):
    """A screen unplugged as the check ran: the pill moved to the one that is
    left, and was then replaced for having been on the one that is gone."""
    import ctypes
    from unittest.mock import Mock
    hud_app = _overlay_module()
    gone, here = (2385, 673, 2479, 692), (889, 951, 1030, 979)
    at = [gone]
    user32 = Mock()
    user32.IsIconic.return_value = 0

    def window_rect(_hwnd, out):
        out._obj[:] = at[0]
        return 1

    user32.GetWindowRect = Mock(side_effect=window_rect)
    user32.MonitorFromRect = Mock(
        side_effect=lambda out, _flag: 1 if tuple(out._obj) == here else 0)
    dwmapi = Mock()
    dwmapi.DwmGetWindowAttribute.return_value = 0
    monkeypatch.setattr(ctypes, "windll",
                        Mock(user32=user32, dwmapi=dwmapi), raising=False)
    win = hud_app.HudWindow.__new__(hud_app.HudWindow)
    win._hwnd = 1
    win._is_up = lambda: True
    win._bring_back_win32 = lambda: None

    def move():
        at[0] = here

    win._keep_placed_win32 = move
    assert win._win32_problem() is None


def test_a_passing_fault_gets_a_second_look_before_the_pill_is_replaced(
        monkeypatch):
    hud_app = _overlay_module()
    later, answers = [], []
    monkeypatch.setattr(hud_app.GLib, "timeout_add",
                        lambda _ms, call, *args: later.append((call, args)))
    monkeypatch.setattr(hud_app, "_leave_pong",
                        lambda seq, health: answers.append((seq, health)))
    win = hud_app.HudWindow.__new__(hud_app.HudWindow)
    win._is_up = lambda: True
    win._shown_at = -1e9
    for second, expected in (("ok", "ok"), ("bad still", "bad still")):
        health = iter(["bad for now", second])
        win._health = lambda: next(health)
        win.answer_ping("7")
        assert not answers
        call, args = later.pop()
        call(*args)
        assert answers.pop() == ("7", expected)

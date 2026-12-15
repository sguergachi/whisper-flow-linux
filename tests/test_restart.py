"""Restarting the daemon from outside it.

The settings window owns this because the daemon cannot respawn itself: on
Windows the replacement would trip the single-instance mutex while the old
process still held it.
"""

import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whisper_flow import restart


def test_systemd_installations_restart_through_systemd(monkeypatch):
    """Kill only the main process - not the settings child in the cgroup.

    ``systemctl restart`` uses KillMode=control-group by default and took
    the settings window down mid-Save, so the toast never appeared.
    """
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: True)
    monkeypatch.setattr(restart, "daemon_pid", lambda: None)
    run = Mock(return_value=Mock(returncode=0, stderr=b""))
    monkeypatch.setattr(restart.subprocess, "run", run)
    kill = Mock()
    monkeypatch.setattr(restart.os, "kill", kill)

    ok, _detail = restart.restart_daemon()

    assert ok
    assert run.call_count == 2
    assert run.call_args_list[0][0][0] == [
        "systemctl", "--user", "kill", "-s", "SIGTERM",
        "--kill-who=main", restart.UNIT]
    assert run.call_args_list[1][0][0] == [
        "systemctl", "--user", "start", restart.UNIT]
    kill.assert_not_called()


def test_a_running_daemon_is_stopped_then_respawned(monkeypatch):
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: 4321)
    monkeypatch.setattr(restart, "_wait_for_exit",
                        lambda pid, timeout=10.0: True)
    kill = Mock()
    monkeypatch.setattr(restart.os, "kill", kill)
    popen = Mock()
    monkeypatch.setattr(restart.subprocess, "Popen", popen)
    monkeypatch.setattr(restart, "_replacement_is_up", lambda old_pid, proc=None: True)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    # Source path: command[0] is this interpreter, which exists.
    monkeypatch.setattr(restart, "respawn_command", lambda: [
        sys.executable, "-m", "whisper_flow.cli", "daemon", "--foreground"])

    ok, _detail = restart.restart_daemon()

    assert ok
    kill.assert_called_once_with(4321, 15)
    assert popen.call_args[0][0] == [
        sys.executable, "-m", "whisper_flow.cli", "daemon", "--foreground"]


def test_frozen_respawn_prefers_the_appimage_file(monkeypatch, tmp_path):
    """sys.executable under AppImage is the FUSE mount; it dies with the daemon."""
    img = tmp_path / "WhisperFlow.AppImage"
    img.write_bytes(b"ELF")
    mount = tmp_path / ".mount_dead" / "whisper-flow"
    mount.parent.mkdir()
    # Mount path deliberately does NOT exist - that is the Save race.
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(mount))
    monkeypatch.setenv("APPIMAGE", str(img))

    assert restart.respawn_command() == [str(img.resolve())]


def test_frozen_respawn_falls_back_to_desktop_entry(monkeypatch, tmp_path):
    img = tmp_path / "WhisperFlow.AppImage"
    img.write_bytes(b"ELF")
    data = tmp_path / "share"
    apps = data / "applications"
    apps.mkdir(parents=True)
    (apps / "whisper-flow.desktop").write_text(
        f'[Desktop Entry]\nExec="{img}"\n', encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/tmp/.mount_gone/whisper-flow")
    monkeypatch.delenv("APPIMAGE", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))

    assert restart.respawn_command() == [str(img)]


def test_restart_resolves_binary_before_killing_daemon(monkeypatch, tmp_path):
    """Killing first unmounted the AppImage; resolve while the path still exists."""
    img = tmp_path / "WhisperFlow.AppImage"
    img.write_bytes(b"ELF")
    order = []

    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: 99)
    monkeypatch.setattr(restart, "_wait_for_exit", lambda *a, **k: True)
    monkeypatch.setattr(restart, "respawn_command", lambda: order.append("cmd") or [str(img)])
    monkeypatch.setattr(
        restart.os, "kill",
        lambda pid, sig: order.append(("kill", pid)))
    popen = Mock(side_effect=lambda *a, **k: order.append("popen"))
    monkeypatch.setattr(restart.subprocess, "Popen", popen)
    monkeypatch.setattr(restart, "_replacement_is_up", lambda old_pid, proc=None: True)

    ok, _ = restart.restart_daemon()

    assert ok
    assert order[0] == "cmd"
    assert order[1] == ("kill", 99)
    assert order[2] == "popen"


def test_restart_fails_clearly_when_binary_is_gone(monkeypatch):
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: None)
    monkeypatch.setattr(
        restart, "respawn_command",
        lambda: ["/tmp/.mount_WhispeaEGLho/whisper-flow"])
    kill = Mock()
    monkeypatch.setattr(restart.os, "kill", kill)
    popen = Mock()
    monkeypatch.setattr(restart.subprocess, "Popen", popen)
    monkeypatch.setattr(restart, "_replacement_is_up", lambda old_pid, proc=None: True)

    ok, detail = restart.restart_daemon()

    assert ok is False
    assert "cannot find the daemon binary" in detail
    kill.assert_not_called()
    popen.assert_not_called()


def test_respawn_hides_the_console_on_windows(monkeypatch):
    """Save restarts the daemon; a console python.exe must not flash a prompt."""
    import subprocess

    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: None)
    monkeypatch.setattr(sys, "platform", "win32")
    popen = Mock()
    monkeypatch.setattr(restart.subprocess, "Popen", popen)
    monkeypatch.setattr(restart, "_replacement_is_up", lambda old_pid, proc=None: True)
    monkeypatch.setattr(restart, "respawn_command", lambda: [sys.executable])

    ok, _detail = restart.restart_daemon()

    assert ok
    expected = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    assert popen.call_args.kwargs.get("creationflags") == expected


def test_no_running_daemon_just_starts_one(monkeypatch):
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: None)
    kill = Mock()
    monkeypatch.setattr(restart.os, "kill", kill)
    popen = Mock()
    monkeypatch.setattr(restart.subprocess, "Popen", popen)
    monkeypatch.setattr(restart, "_replacement_is_up", lambda old_pid, proc=None: True)
    monkeypatch.setattr(restart, "respawn_command", lambda: [
        sys.executable, "-m", "whisper_flow.cli", "daemon", "--foreground"])

    ok, _detail = restart.restart_daemon()

    assert ok
    kill.assert_not_called()
    popen.assert_called_once()


def test_a_stubborn_daemon_still_gets_a_replacement(monkeypatch):
    """Do not freeze settings for 10s if the old process is slow to exit.

    Save runs restart from the settings window; a long hard wait made the
    UI look locked until the old daemon finally died. Prefer starting the
    replacement after a short wait.
    """
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: 4321)
    monkeypatch.setattr(restart, "_wait_for_exit", lambda pid, timeout=10.0: False)
    monkeypatch.setattr(restart.os, "kill", Mock())
    popen = Mock()
    monkeypatch.setattr(restart.subprocess, "Popen", popen)
    monkeypatch.setattr(restart, "_replacement_is_up", lambda old_pid, proc=None: True)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(restart, "respawn_command", lambda: [
        sys.executable, "-m", "whisper_flow.cli", "daemon", "--foreground"])

    ok, _detail = restart.restart_daemon()

    assert ok
    popen.assert_called_once()


def test_restart_daemon_never_raises(monkeypatch):
    """Settings treats every failure as (False, reason), never an exception."""
    monkeypatch.setattr(restart, "systemd_unit_active",
                        Mock(side_effect=RuntimeError("dbus dead")))

    ok, detail = restart.restart_daemon()

    assert ok is False
    assert "dbus dead" in detail


def test_systemctl_os_error_is_reported(monkeypatch):
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: True)
    monkeypatch.setattr(
        restart.subprocess, "run",
        Mock(side_effect=OSError(2, "No such file or directory")),
    )

    ok, detail = restart.restart_daemon()

    assert ok is False
    assert "systemctl" in detail.lower() or "No such file" in detail


def test_wait_for_exit_returns_immediately_when_the_pid_is_gone():
    """A ctypes WaitForSingleObject held the GIL for the whole timeout.

    Sleep-and-probe must notice a dead pid on the first check, not after
    the full wait - Save runs this on a worker and a GIL hold freezes GTK.
    """
    import time

    t0 = time.monotonic()
    assert restart._wait_for_exit(2**30, timeout=5.0) is True
    assert time.monotonic() - t0 < 1.0


def test_a_replacement_that_never_comes_up_is_reported_not_claimed(monkeypatch):
    """Popen succeeding is not a restart: the tray never returned that way."""
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: 4321)
    monkeypatch.setattr(restart, "_wait_for_exit", lambda pid, timeout=10.0: True)
    monkeypatch.setattr(restart.os, "kill", Mock())
    popen = Mock()
    monkeypatch.setattr(restart.subprocess, "Popen", popen)
    monkeypatch.setattr(restart, "_replacement_is_up", lambda old_pid, proc=None: False)
    monkeypatch.setattr(restart, "RETRY_PAUSE_S", 0.0)
    monkeypatch.setattr(restart, "respawn_command", lambda: [
        sys.executable, "-m", "whisper_flow.cli", "daemon", "--foreground"])

    ok, detail = restart.restart_daemon()

    assert ok is False
    assert "did not stay up" in detail
    assert popen.call_count == restart.SPAWN_ATTEMPTS



# ------------------------------------------- a pid file is not proof of life
def test_a_stale_pid_file_names_no_daemon_on_windows(tmp_path, monkeypatch):
    """The file survives a kill and a reboot, and Windows reuses pids; the
    number is handed to TerminateProcess, so a stale one would end whatever
    process holds it now."""
    pid_path = tmp_path / "daemon.pid"
    pid_path.write_text("4321")
    monkeypatch.setattr(restart, "pid_file", lambda: pid_path)
    monkeypatch.setattr(restart.sys, "platform", "win32")
    monkeypatch.setattr(restart, "daemon_mutex_held", lambda: False)
    assert restart.daemon_pid() is None


def test_a_live_daemons_pid_is_returned(tmp_path, monkeypatch):
    pid_path = tmp_path / "daemon.pid"
    pid_path.write_text("4321")
    monkeypatch.setattr(restart, "pid_file", lambda: pid_path)
    monkeypatch.setattr(restart, "daemon_mutex_held", lambda: True)
    monkeypatch.setattr(restart, "_pid_alive", lambda pid: pid == 4321)
    assert restart.daemon_pid() == 4321


def test_off_windows_a_dead_pid_in_the_file_names_no_daemon(tmp_path,
                                                           monkeypatch):
    """The file outlives a crash; the Status row has to say the app is
    down, or it never offers to start it."""
    pid_path = tmp_path / "daemon.pid"
    pid_path.write_text("4321")
    monkeypatch.setattr(restart, "pid_file", lambda: pid_path)
    monkeypatch.setattr(restart.sys, "platform", "linux")
    monkeypatch.setattr(restart, "_pid_alive", lambda pid: False)
    assert restart.daemon_pid() is None


def test_off_windows_the_pid_file_is_left_to_say(monkeypatch):
    monkeypatch.setattr(restart.sys, "platform", "linux")
    assert restart.daemon_mutex_held() is True


def test_stopping_for_an_update_waits_for_the_daemon_to_go(monkeypatch):
    monkeypatch.setattr(restart, "daemon_pid", lambda: 4321)
    waited = []
    monkeypatch.setattr(restart, "_wait_for_exit",
                        lambda pid, timeout=10.0: waited.append(pid) or True)
    kill = Mock()
    monkeypatch.setattr(restart.os, "kill", kill)

    assert restart.stop_daemon() is True
    kill.assert_called_once_with(4321, 15)
    assert waited == [4321]


def test_stopping_with_no_daemon_running_does_nothing(monkeypatch):
    monkeypatch.setattr(restart, "daemon_pid", lambda: None)
    kill = Mock()
    monkeypatch.setattr(restart.os, "kill", kill)
    assert restart.stop_daemon() is False
    kill.assert_not_called()


def test_starting_after_a_failed_update_never_raises(monkeypatch):
    monkeypatch.setattr(restart, "respawn_command", lambda: ["/nowhere"])
    monkeypatch.setattr(restart.subprocess, "Popen",
                        Mock(side_effect=OSError("gone")))
    assert restart.start_daemon() is False


# ------------------------------------------- a slow start is not a failed one
class _Clock:
    """time.monotonic and time.sleep for restart, with no real waiting."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class _Proc:
    def __init__(self, clock, exits_at=None):
        self.clock, self.exits_at = clock, exits_at

    def poll(self):
        if self.exits_at is not None and self.clock.now >= self.exits_at:
            return 1
        return None


def _slow_daemon(monkeypatch, pid_at, old_pid=4321, new_pid=9876):
    """A replacement whose pid file appears `pid_at` seconds in."""
    clock = _Clock()
    monkeypatch.setattr(restart.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(restart.time, "sleep", clock.sleep)
    monkeypatch.setattr(
        restart, "daemon_pid",
        lambda: new_pid if pid_at is not None and clock.now >= pid_at
        else old_pid)
    monkeypatch.setattr(restart, "_pid_alive", lambda pid: pid == new_pid)
    return clock


def test_a_daemon_that_takes_twelve_seconds_to_start_is_up(monkeypatch):
    """Issue #27: the frozen build, scanned by endpoint protection, wrote
    its pid twelve seconds in. The tray came back; Save said it had not."""
    clock = _slow_daemon(monkeypatch, pid_at=12.0)
    assert restart._replacement_is_up(4321, _Proc(clock)) is True


def test_a_replacement_that_exits_is_reported_at_once(monkeypatch):
    """Met the mutex, failed the platform check, crashed at import: the
    process is gone, and waiting the full timeout for it would only make
    the failure slower to say."""
    clock = _slow_daemon(monkeypatch, pid_at=None)
    assert restart._replacement_is_up(4321, _Proc(clock, exits_at=1.0)) is False
    assert clock.now < 3.0


def test_a_replacement_still_starting_at_the_deadline_is_not_a_failure(
        monkeypatch):
    clock = _slow_daemon(monkeypatch, pid_at=None)
    assert restart._replacement_is_up(4321, _Proc(clock), timeout=10.0) is True


def test_with_nothing_to_watch_a_missing_pid_is_still_a_failure(monkeypatch):
    _slow_daemon(monkeypatch, pid_at=None)
    assert restart._replacement_is_up(4321, None, timeout=10.0) is False


def test_the_spawned_process_is_what_restart_watches(monkeypatch):
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: 4321)
    monkeypatch.setattr(restart, "_wait_for_exit",
                        lambda pid, timeout=10.0: True)
    monkeypatch.setattr(restart.os, "kill", Mock())
    proc = Mock()
    monkeypatch.setattr(restart.subprocess, "Popen", Mock(return_value=proc))
    seen = []
    monkeypatch.setattr(restart, "_replacement_is_up",
                        lambda old_pid, p=None: seen.append(p) or True)
    monkeypatch.setattr(restart, "respawn_command", lambda: [
        sys.executable, "-m", "whisper_flow.cli", "daemon", "--foreground"])
    assert restart.restart_daemon()[0] is True
    assert seen == [proc]


# ------------------------------------------------- a restart that holds up
def _restart_harness(monkeypatch, up):
    """restart_daemon against a daemon 4321, with `up` deciding, per spawn,
    whether that replacement came up. Returns the Popen calls."""
    monkeypatch.setattr(restart, "systemd_unit_active", lambda: False)
    monkeypatch.setattr(restart, "daemon_pid", lambda: 4321)
    monkeypatch.setattr(restart, "_wait_for_exit",
                        lambda pid, timeout=10.0: True)
    monkeypatch.setattr(restart, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(restart.os, "kill", Mock())
    monkeypatch.setattr(restart, "RETRY_PAUSE_S", 0.0)
    calls = []

    def popen(cmd, **kwargs):
        calls.append(kwargs)
        proc = Mock()
        proc.poll.return_value = 1
        return proc
    monkeypatch.setattr(restart.subprocess, "Popen", popen)
    monkeypatch.setattr(restart, "_replacement_is_up",
                        lambda old_pid, proc=None: up(len(calls)))
    monkeypatch.setattr(restart, "respawn_command", lambda: [
        sys.executable, "-m", "whisper_flow.cli", "daemon", "--foreground"])
    return calls


def test_a_replacement_that_fails_once_is_started_again(monkeypatch):
    """"Couldn't restart: the daemon did not stay up" - for a launch that
    would have worked a moment later. One failed start is not the answer."""
    calls = _restart_harness(monkeypatch, lambda n: n >= 2)
    ok, detail = restart.restart_daemon()
    assert ok, detail
    assert len(calls) == 2


def test_the_replacement_is_told_which_daemon_it_replaces(monkeypatch):
    monkeypatch.delenv(restart.REPLACING_ENV, raising=False)
    calls = _restart_harness(monkeypatch, lambda n: True)
    assert restart.restart_daemon()[0]
    assert calls[0]["env"][restart.REPLACING_ENV] == "4321"
    import os
    assert restart.REPLACING_ENV not in os.environ


def test_a_failed_restart_says_what_the_new_daemon_last_said(monkeypatch):
    _restart_harness(monkeypatch, lambda n: False)
    monkeypatch.setattr(restart, "last_stage",
                        lambda since=None: "exit: another instance is "
                                           "already running")
    ok, detail = restart.restart_daemon()
    assert ok is False
    assert "another instance is already running" in detail
    assert "exit code 1" in detail


def test_last_stage_reads_the_newest_line(tmp_path, monkeypatch):
    import time
    from whisper_flow import logging as wf_logging
    stages = tmp_path / "startup-stages.log"
    stages.write_text("10:00:00 worker starting\n"
                      "10:00:01 exit: unsupported platform (x)\n",
                      encoding="utf-8")
    monkeypatch.setattr(wf_logging, "_stage_path", lambda: stages)
    assert wf_logging.last_stage() == "exit: unsupported platform (x)"
    # Written before this start: it is another daemon's.
    assert wf_logging.last_stage(since=time.time() + 60) is None

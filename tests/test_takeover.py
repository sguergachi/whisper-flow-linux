"""A newly launched copy takes over an older running one."""

import subprocess
import sys
import threading

import pytest

from whisper_flow import daemon as daemon_module
from whisper_flow import takeover
from whisper_flow.daemon import WhisperFlowDaemon


@pytest.mark.parametrize("mine, theirs, replaces", [
    ("1.0.632", None, True),            # from before builds were recorded
    ("1.0.632", "1.0.600", True),
    ("1.0.632", "0.4.409", True),
    ("1.0.632", "1.0.632", False),      # opening the app again
    ("1.0.600", "1.0.632", False),      # an old download
    ("1.0.0 (source)", "1.0.632", True),
    ("1.0.0 (source)", "1.0.0 (source)", True),
    ("1.0.632", "1.0.0 (source)", False),
])
def test_who_gives_way(mine, theirs, replaces):
    assert takeover.should_replace(mine, theirs) is replaces


# Holds the instance lock the way a daemon does, in its own process.
HOLDER = """
import fcntl, os, signal, sys, time
if sys.argv[3] == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
fd = open(sys.argv[1], "a+")
fcntl.flock(fd, fcntl.LOCK_EX)
fd.truncate(0)
fd.write(str(os.getpid()) + sys.argv[2])
fd.flush()
print("held", flush=True)
time.sleep(60)
"""


@pytest.fixture
def lock(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("Linux flock path")
    path = tmp_path / "daemon.lock"
    monkeypatch.setattr(daemon_module, "_lock_file", lambda: path)
    monkeypatch.setattr(daemon_module, "trace_stage", lambda name: None)
    monkeypatch.setattr(takeover, "STOP_S", 0.5)
    monkeypatch.delenv("WHISPER_FLOW_REPLACING", raising=False)
    return path


@pytest.fixture
def holding(lock):
    started = []

    def start(build="", temper="polite"):
        proc = subprocess.Popen(
            [sys.executable, "-c", HOLDER, str(lock),
             f"\n{build}" if build else "", temper],
            stdout=subprocess.PIPE)
        assert proc.stdout.readline().strip() == b"held"
        # Reaped as it dies: a zombie child of this process still answers
        # signal 0, which a real daemon - nobody's child here - would not.
        reaper = threading.Thread(target=proc.wait, daemon=True)
        reaper.start()
        started.append((proc, reaper))
        return proc

    yield start
    for proc, reaper in started:
        proc.kill()
        reaper.join(5)
        proc.stdout.close()


def _launch():
    daemon = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
    daemon._instance_lock = None
    got = daemon._acquire_single_instance()
    if got:
        daemon._instance_lock.close()
    return got


@pytest.mark.parametrize("temper", ["polite", "stubborn"])
def test_an_old_daemon_that_recorded_no_build_is_replaced(
        lock, holding, monkeypatch, temper):
    monkeypatch.setattr(takeover, "build_version", lambda: "1.0.632")
    old = holding(temper=temper)

    assert _launch() is True
    assert old.poll() is not None
    assert takeover.running_build(lock) == "1.0.632"


def test_a_newer_daemon_is_left_running(lock, holding, monkeypatch):
    monkeypatch.setattr(takeover, "build_version", lambda: "1.0.600")
    newer = holding(build="1.0.632")

    assert takeover.outranked(lock) is True
    assert _launch() is False
    assert newer.poll() is None


def test_a_reused_pid_is_not_signalled(lock):
    """The recorded pid now belongs to a process without the file open."""
    stranger = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        lock.write_text(str(stranger.pid))

        assert takeover.take_over(lock) is False
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait(5)

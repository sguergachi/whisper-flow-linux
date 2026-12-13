"""One settings window at a time, whichever process made it.

The daemon only remembered the settings process it started itself, so a
window left open across a restart (Save restarts the daemon from inside the
window) or opened by hand was invisible to it, and the next tray click made a
second one. The window now says it is open, and anyone wanting another asks
it to come forward instead.
"""

import os
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from whisper_flow import settings_single as single


@pytest.fixture
def cfg(tmp_path):
    return tmp_path


# ---------------------------------------------------------------- the lock
def test_nobody_owns_a_window_that_was_never_opened(cfg):
    assert single.owner(cfg) is None


def test_claiming_makes_this_process_the_owner(cfg):
    assert single.claim(cfg, pid=111) is True
    assert single.owner(cfg) == 111


def test_a_second_process_cannot_claim_a_live_window(cfg):
    single.claim(cfg, pid=111)
    assert single.claim(cfg, pid=222) is False
    assert single.owner(cfg) == 111


def test_claiming_again_from_the_owner_is_harmless(cfg):
    single.claim(cfg, pid=111)
    assert single.claim(cfg, pid=111) is True
    assert single.owner(cfg) == 111


def test_the_owner_does_not_see_itself_as_blocking(cfg):
    single.claim(cfg, pid=111)
    assert single.owner(cfg, ignore_pid=111) is None


def test_a_window_that_stopped_refreshing_is_gone(cfg):
    """A crash must not lock every later window out. A pid alone says
    nothing once the number is reused, so liveness is freshness."""
    single.claim(cfg, pid=111)
    lock = cfg / single.LOCK_NAME
    old = time.time() - single.STALE_AFTER_S - 1
    os.utime(lock, (old, old))
    assert single.owner(cfg) is None
    assert single.claim(cfg, pid=222) is True
    assert single.owner(cfg) == 222


def test_the_heartbeat_keeps_a_window_alive(cfg):
    single.claim(cfg, pid=111)
    lock = cfg / single.LOCK_NAME
    old = time.time() - single.STALE_AFTER_S - 1
    os.utime(lock, (old, old))
    single.heartbeat(cfg, pid=111)
    assert single.owner(cfg) == 111


def test_a_heartbeat_from_a_stranger_changes_nothing(cfg):
    single.claim(cfg, pid=111)
    lock = cfg / single.LOCK_NAME
    old = time.time() - single.STALE_AFTER_S - 1
    os.utime(lock, (old, old))
    single.heartbeat(cfg, pid=222)
    assert single.owner(cfg) is None


def test_releasing_lets_the_next_window_in(cfg):
    single.claim(cfg, pid=111)
    single.release(cfg, pid=111)
    assert single.owner(cfg) is None
    assert single.claim(cfg, pid=222) is True


def test_releasing_a_lock_that_is_not_ours_leaves_it(cfg):
    single.claim(cfg, pid=111)
    single.release(cfg, pid=222)
    assert single.owner(cfg) == 111


def test_a_lock_that_cannot_be_written_never_blocks_settings(tmp_path):
    """The window is worth more than the guarantee."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    assert single.claim(blocker / "sub", pid=111) is True


def test_a_garbled_lock_is_not_an_owner(cfg):
    (cfg / single.LOCK_NAME).write_text("not a pid")
    assert single.owner(cfg) is None


# ------------------------------------------------------------ raising it
def test_a_raise_request_needs_a_window_to_raise(cfg):
    assert single.request_raise(cfg) is False


def test_a_raise_request_reaches_the_owner(cfg):
    single.claim(cfg, pid=111)
    seen = time.time() - 1
    assert single.request_raise(cfg) is True
    assert single.raise_requested(cfg, seen) is not None


def test_an_old_request_is_not_raised_twice(cfg):
    single.claim(cfg, pid=111)
    single.request_raise(cfg)
    first = single.raise_requested(cfg, 0.0)
    assert first is not None
    assert single.raise_requested(cfg, first) is None


def test_no_request_means_nothing_to_do(cfg):
    assert single.raise_requested(cfg, 0.0) is None


# ------------------------------------------------------------ the daemon
@pytest.fixture
def daemon(cfg, monkeypatch):
    from whisper_flow.daemon import WhisperFlowDaemon

    instance = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
    instance.config = Mock(config_dir=str(cfg))
    import threading
    instance._setup_lock = threading.Lock()
    instance._setup_process = None
    instance._start_tool_window = Mock(return_value=True)
    monkeypatch.setattr("whisper_flow.daemon._has_display", lambda: True)
    return instance


def test_a_click_raises_an_open_window_instead_of_making_another(daemon, cfg):
    single.claim(cfg, pid=999999)           # another process's window
    assert daemon._open_tool_window("--settings", "m") is True
    daemon._start_tool_window.assert_not_called()
    assert single.raise_requested(cfg, 0.0) is not None


def test_a_click_with_no_window_open_makes_one(daemon):
    assert daemon._open_tool_window("--settings", "m") is True
    daemon._start_tool_window.assert_called_once()


def test_a_window_left_open_across_a_restart_is_found(daemon, cfg):
    """The case the daemon's own memory could not cover: a new daemon, no
    process of its own, and the old window still on screen."""
    daemon._setup_process = None
    single.claim(cfg, pid=424242)
    daemon._open_tool_window("--settings", "m")
    daemon._start_tool_window.assert_not_called()


def test_a_dead_windows_lock_does_not_stop_a_new_one(daemon, cfg):
    single.claim(cfg, pid=424242)
    lock = cfg / single.LOCK_NAME
    old = time.time() - single.STALE_AFTER_S - 1
    os.utime(lock, (old, old))
    daemon._open_tool_window("--settings", "m")
    daemon._start_tool_window.assert_called_once()


# ------------------------------------------------------- the window itself
def _settings_source() -> str:
    return (Path(__file__).resolve().parents[1]
            / "src/whisper_flow/settings_gtk.py").read_text(encoding="utf-8")


def test_showing_the_window_claims_the_lock_first():
    body = _settings_source().split("def show_for_click(", 1)[1].split(
        "\n    def ", 1)[0]
    assert "claim_single()" in body
    assert body.index("claim_single()") < body.index("_raise_to_front()"), (
        "the lock decides whether this window shows at all; raising first "
        "would put a second one up before asking")


def test_a_second_process_declines_to_build_a_window():
    body = _settings_source().split("def build(app):", 1)[1].split(
        "if resident:\n                # No window", 1)[0]
    assert "settings_single.owner" in body and "request_raise" in body


def test_the_lock_is_given_up_on_close_and_on_quit():
    source = _settings_source()
    assert "release_single()" in source.split("def _quit_settings(", 1)[1]
    assert 'connect("close-request"' in source and "release_single" in source


def test_a_windows_click_passes_the_foreground_to_the_window(daemon, monkeypatch):
    """The tray click entitles the daemon to the foreground, not the settings
    process. Without passing it on, Windows opens the window behind
    everything, or only as a flashing taskbar button."""
    import sys
    from types import SimpleNamespace

    import whisper_flow.daemon as daemon_module

    import whisper_flow

    granted = []
    fake = SimpleNamespace(allow_foreground=lambda: granted.append(1))
    # Both places `from . import system_win` looks: the package attribute,
    # which is what it finds on Windows where the real module is already
    # imported, and sys.modules, which is all there is elsewhere.
    monkeypatch.setitem(sys.modules, "whisper_flow.system_win", fake)
    monkeypatch.setattr(whisper_flow, "system_win", fake, raising=False)
    monkeypatch.setattr(daemon_module.sys, "platform", "win32")
    daemon._open_tool_window("--settings", "m")
    assert granted == [1]
    daemon._start_tool_window.assert_called_once()

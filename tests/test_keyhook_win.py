"""The key helper: owning the hotkey's keys while it is held (Windows).

The decisions are plain Python (ChordGate) and are tested here on any
platform; the hook itself, on the Windows runner, in test_windows_native.
"""

import importlib
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from whisper_flow import keyhook_win as kh  # noqa: E402

WIN, RWIN, ALT, LALT, RALT = 0x5B, 0x5C, 0x12, 0xA4, 0xA5
CTRL, LCTRL, SHIFT, LSHIFT = 0x11, 0xA2, 0x10, 0xA0
E, TAB, F9 = 0x45, 0x09, 0x78


def gate(*chords):
    return kh.ChordGate([frozenset(c) for c in chords])


# ---------------------------------------------------------------- the gate
def test_nothing_changes_until_the_chord_is_complete():
    """Win+E, Alt+Tab and a lone Windows-key tap reach Windows untouched."""
    g = gate({WIN, ALT})
    assert g.on_key(WIN, up=False) == (False, [])
    assert g.on_key(E, up=False) == (False, [])          # not a hotkey key
    assert g.on_key(E, up=True) == (False, [])
    assert g.on_key(WIN, up=True) == (False, [])
    assert g.on_key(LALT, up=False) == (False, [])
    assert g.on_key(TAB, up=False) == (False, [])
    assert g.on_key(LALT, up=True) == (False, [])
    assert g.down == set() and g.owned == set()


def test_the_completing_key_is_kept_and_the_rest_released():
    """Windows saw the Windows key go down, never Alt: release the one."""
    g = gate({WIN, ALT})
    g.on_key(WIN, up=False)
    assert g.on_key(LALT, up=False) == (True, [WIN])
    assert g.owned == {WIN, ALT}


def test_either_order_and_either_side():
    g = gate({WIN, ALT})
    g.on_key(RALT, up=False)
    assert g.on_key(RWIN, up=False) == (True, [RALT])   # the code that went down


def test_key_repeat_and_the_final_releases_are_kept_from_windows():
    """Key-repeat put the Windows key back down mid-dictation: Win+S opened
    Search. The user's own releases would open Start or the menu bar."""
    g = gate({WIN, ALT})
    g.on_key(WIN, up=False)
    g.on_key(LALT, up=False)
    for _ in range(5):
        assert g.on_key(WIN, up=False) == (True, [])
        assert g.on_key(LALT, up=False) == (True, [])
    assert g.on_key(LALT, up=True) == (True, [])
    assert g.down == {WIN}
    assert g.on_key(WIN, up=True) == (True, [])
    assert g.down == set() and g.owned == set()


def test_typing_while_held_passes_through():
    """Only the hotkey's keys are owned; Escape (cancel) still reaches us."""
    g = gate({WIN, ALT})
    g.on_key(WIN, up=False)
    g.on_key(LALT, up=False)
    assert g.on_key(0x1B, up=False) == (False, [])


def test_pressing_it_again_after_letting_go_of_one_key():
    g = gate({WIN, ALT})
    g.on_key(WIN, up=False)
    g.on_key(LALT, up=False)
    g.on_key(LALT, up=True)                 # Windows is still held, owned
    assert g.on_key(LALT, up=False) == (True, [])
    assert g.owned == {WIN, ALT}


def test_a_larger_chord_takes_its_extra_key_too():
    """super+alt firing, then Ctrl for ctrl+super+alt."""
    g = gate({WIN, ALT}, {CTRL, WIN, ALT})
    g.on_key(WIN, up=False)
    g.on_key(LALT, up=False)
    assert g.on_key(LCTRL, up=False) == (True, [])
    assert g.owned == {WIN, ALT, CTRL}


def test_a_plain_key_hotkey_never_reaches_the_app():
    g = gate({F9})
    assert g.on_key(F9, up=False) == (True, [])
    assert g.on_key(F9, up=False) == (True, [])        # repeat
    assert g.on_key(F9, up=True) == (True, [])


def test_shift_stays_shift_for_a_chord_without_it():
    g = gate({WIN, ALT})
    assert g.on_key(LSHIFT, up=False) == (False, [])
    assert g.down == set()


def test_a_release_without_a_press_is_passed_on():
    """A key held before the helper started: its release is Windows' to see."""
    g = gate({WIN, ALT})
    assert g.on_key(LALT, up=True) == (False, [])


# ------------------------------------------------------------ the protocol
def test_chords_and_state_survive_the_command_line_and_the_pipe():
    chords = [frozenset({WIN, ALT}), frozenset({CTRL, WIN, ALT})]
    assert kh.decode_chords(kh.encode_chords(chords)) == chords
    assert kh.decode_state(kh.encode_state({WIN, ALT})) == {WIN, ALT}
    assert kh.decode_state("S ") == frozenset()
    assert kh.decode_state("R") is None


def test_the_sides_are_one_key_in_a_chord_spec():
    assert kh.decode_chords("a4,5c") == [frozenset({ALT, WIN})]


def test_the_daemon_reads_what_the_helper_says():
    class Process:
        stdout = iter([b"R\n", b"S 12,5b\n", b"S 5b\n"])
        stderr = iter([])

        @staticmethod
        def poll():
            return None

    logged = []
    hook = kh.KeyHook([frozenset({WIN, ALT})], log=logged.append)
    hook._process = Process()
    hook._read()
    # The pipe ended: the helper is gone, and says nothing is held.
    assert hook.state == frozenset()
    assert not hook._ready.is_set()
    assert any("exited" in line for line in logged)


def test_state_is_kept_while_the_helper_runs():
    lines = [b"R\n", b"S 12,5b\n"]
    stop = threading.Event()

    class Stream:
        def __iter__(self):
            yield from lines
            stop.wait(2)

    class Process:
        stdout = Stream()
        stderr = iter([])

        @staticmethod
        def poll():
            return None

    hook = kh.KeyHook([frozenset({WIN, ALT})])
    hook._process = Process()
    thread = threading.Thread(target=hook._read, daemon=True)
    thread.start()
    try:
        assert hook.wait_ready(1)
        deadline = time.monotonic() + 1
        while hook.state != {WIN, ALT} and time.monotonic() < deadline:
            time.sleep(0.01)
        assert hook.state == {WIN, ALT}
        assert hook.usable()
    finally:
        stop.set()
        thread.join(2)


def test_the_frozen_app_is_told_to_be_the_helper(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    command, env = kh.helper_command("12,5b")
    assert command == [sys.executable, "--keyhook", "12,5b"]
    assert env is None


def test_from_source_it_runs_this_module(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    command, env = kh.helper_command("12,5b")
    assert command[1:] == ["-m", "whisper_flow.keyhook_win", "12,5b"]
    assert str(SRC) in env["PYTHONPATH"].split(__import__("os").pathsep)


# --------------------------------------------- the listener, fed by the hook
class FakeHook:
    def __init__(self):
        self.state = frozenset()
        self.changed_at = 0.0
        self.alive = True

    def set(self, *keys):
        self.state = frozenset(keys)
        self.changed_at = time.monotonic()

    def usable(self):
        return self.alive

    def exited(self):
        return False


@pytest.fixture
def listener(monkeypatch):
    import ctypes

    original = getattr(ctypes, "WinDLL", None)
    ctypes.WinDLL = Mock()
    try:
        module = importlib.import_module("whisper_flow.hotkey_win")
        listener = module.WinHotkeyListener()
    finally:
        if original is None:
            del ctypes.WinDLL
        else:
            ctypes.WinDLL = original
    held = set()
    listener._user32 = Mock()
    listener._user32.GetAsyncKeyState.side_effect = (
        lambda vk: module.HELD_MASK if vk in held else 0)
    listener._module, listener._held_set = module, held
    listener._hook = FakeHook()
    monkeypatch.setattr(module, "_typing_depth", 0)
    monkeypatch.setattr(module, "_settled_at", 0.0)
    monkeypatch.setattr(module, "_active_listener", listener)
    return listener


def _poll(listener, seconds=0.1):
    listener._running = True
    thread = threading.Thread(target=listener._poll_loop, daemon=True)
    thread.start()
    time.sleep(seconds)
    listener._running = False
    thread.join(timeout=2)


def _kinds(listener):
    kinds = []
    while not listener._callbacks.empty():
        kinds.append(listener._callbacks.get_nowait()[1])
    return kinds


def test_an_owned_hold_comes_from_the_hook_and_fights_nothing(
        listener, monkeypatch):
    """Windows has none of the keys down - the hook kept them - yet the hold
    is read as held, and none of the Start-menu workarounds run."""
    module = listener._module
    fought = []
    fake = Mock(strip_super=lambda: fought.append("strip") or (),
                spoil_start_menu=lambda: fought.append("spoil"),
                dismiss_start_menu=lambda: False)
    monkeypatch.setitem(sys.modules, "whisper_flow.system_win", fake)
    import whisper_flow
    monkeypatch.setattr(whisper_flow, "system_win", fake, raising=False)

    listener.register_hotkey("transcribe", "super+alt", lambda: None,
                             lambda: None)
    listener._hook.set(WIN, ALT)
    _poll(listener)
    assert listener._press_triggered == {"transcribe"}
    assert listener.hook_owns_hold()
    assert module.hook_owns_hold()
    assert module.held_combination() == frozenset()
    assert module.adopt_super_release() is False
    assert fought == []

    listener._hook.set(WIN)                 # the user lets go of Alt
    _poll(listener)
    assert listener._press_triggered == set()
    assert not module.hook_owns_hold()
    assert _kinds(listener) == ["press", "release"]


def test_a_helper_that_dies_under_the_hold_ends_it(listener):
    listener.register_hotkey("transcribe", "super+alt", lambda: None,
                             lambda: None)
    listener._hook.set(WIN, ALT)
    listener._running = True
    thread = threading.Thread(target=listener._poll_loop, daemon=True)
    thread.start()
    try:
        time.sleep(0.1)
        assert listener.hook_owns_hold()
        listener._hook.alive = False
        time.sleep(0.1)
        assert listener._press_triggered == set()
    finally:
        listener._running = False
        thread.join(timeout=2)
    assert _kinds(listener) == ["press", "release"]


def test_keys_the_hook_cannot_see_are_polled_instead(listener):
    """An elevated window in front: the hook is not called, Windows' key
    state still shows the chord, and the hotkey must still work."""
    listener.register_hotkey("transcribe", "super+alt", lambda: None)
    listener._held_set.update({WIN, ALT})   # Windows sees them; hook does not
    _poll(listener, 0.4)
    assert listener._hook_blind
    assert listener._press_triggered == {"transcribe"}
    assert not listener.hook_owns_hold()    # so typing does its own handling


def test_the_hook_is_trusted_again_once_it_hears_the_keyboard(listener):
    listener._hook_blind = True
    listener._hook_seen_change = 0.0
    listener._hook.set(ALT)
    listener._check_hook_sight(set(), listener._hook)
    assert not listener._hook_blind


def test_a_brief_mismatch_is_not_blindness(listener):
    """Windows' state lags the hook by a moment; that is not a blind hook."""
    listener._check_hook_sight({ALT}, listener._hook)
    listener._check_hook_sight({ALT}, listener._hook)
    assert not listener._hook_blind


def test_a_blind_hook_is_trusted_again_from_the_poll_loop(listener):
    """Blindness must not be permanent: the loop keeps listening for it."""
    listener.register_hotkey("transcribe", "super+alt", lambda: None)
    listener._held_set.add(ALT)             # Windows sees Alt; hook does not
    _poll(listener, 0.4)
    assert listener._hook_blind
    listener._held_set.clear()
    listener._hook.set(ALT)                 # the hook hears the keyboard
    _poll(listener, 0.1)
    assert not listener._hook_blind


def test_a_helper_that_went_away_is_started_again(listener, monkeypatch):
    module = listener._module
    monkeypatch.setattr(module, "HOOK_RESTART_AFTER_S", 0.0)
    started = []
    listener._hook.exited = lambda: True
    listener._hook.start = lambda: started.append(1) or True
    listener._revive_hook()                 # notices
    listener._revive_hook()                 # restarts
    assert started == [1]
    for _ in range(20):
        listener._revive_hook()
    assert len(started) == module.HOOK_RESTARTS


def test_it_is_not_restarted_under_a_hold(listener, monkeypatch):
    monkeypatch.setattr(listener._module, "HOOK_RESTART_AFTER_S", 0.0)
    listener._hook.exited = lambda: True
    listener._hook.start = lambda: pytest.fail("restarted mid-dictation")
    listener._press_triggered.add("transcribe")
    listener._revive_hook()
    listener._revive_hook()


# ----------------------------------- events the hook never saw (review)
def test_a_release_missed_behind_the_secure_desktop_does_not_complete_a_chord():
    """Ctrl+Alt+Del with Alt down: its release is never seen. The next
    Windows-key tap must open Start, not start a dictation."""
    windows = set()
    g = kh.ChordGate([frozenset({WIN, ALT})],
                     windows_has_down=lambda vk: vk in windows)
    windows.add(LALT)
    g.on_key(LALT, up=False)
    windows.discard(LALT)                   # let go where the hook is blind
    windows.add(WIN)
    assert g.on_key(WIN, up=False) == (False, [])
    assert g.down == {WIN} and g.owned == set()


def test_a_key_windows_still_has_down_still_counts():
    windows = {LALT}
    g = kh.ChordGate([frozenset({WIN, ALT})],
                     windows_has_down=lambda vk: vk in windows)
    g.on_key(LALT, up=False)
    assert g.on_key(WIN, up=False) == (True, [LALT])


def test_an_owned_key_windows_got_anyway_is_released_not_stranded():
    """Key-repeat reached Windows while the hook was not called; swallowing
    the release would leave the Windows key down for every app."""
    windows = set()
    g = kh.ChordGate([frozenset({WIN, ALT})],
                     windows_has_down=lambda vk: vk in windows)
    windows.add(WIN)                        # passed: not a hotkey yet
    g.on_key(WIN, up=False)
    assert g.on_key(LALT, up=False) == (True, [WIN])
    windows.discard(WIN)                    # the helper's masked release
    windows.add(WIN)                        # then a repeat that got past
    assert g.on_key(WIN, up=True) == (True, [WIN])
    assert g.on_key(LALT, up=True) == (True, [])


def test_reset_forgets_a_hold_that_ended_behind_the_secure_desktop():
    g = gate({WIN, ALT})
    g.on_key(WIN, up=False)
    g.on_key(LALT, up=False)
    g.reset()
    assert g.down == set() and g.owned == set()
    assert g.on_key(LALT, up=False) == (False, [])   # a new press, passed


def test_an_owned_hold_the_hook_stopped_seeing_ends_on_windows_state(
        listener):
    """An elevated window in front mid-hold: repeats reach Windows, so the
    hold is read from Windows' state and ends when the user lets go."""
    listener.register_hotkey("transcribe", "super+alt", lambda: None,
                             lambda: None)
    listener._hook.set(WIN, ALT)
    listener._running = True
    thread = threading.Thread(target=listener._poll_loop, daemon=True)
    thread.start()
    try:
        time.sleep(0.1)
        assert listener.hook_owns_hold()
        listener._held_set.update({WIN, ALT})       # repeats get through
        time.sleep(0.4)
        assert not listener.hook_owns_hold()
        assert listener._press_triggered == {"transcribe"}
        listener._held_set.clear()                  # the user lets go
        time.sleep(0.1)
        assert listener._press_triggered == set()
    finally:
        listener._running = False
        thread.join(timeout=2)
    assert _kinds(listener) == ["press", "release"]

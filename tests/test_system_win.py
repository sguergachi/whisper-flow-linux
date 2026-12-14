"""Tests for the Windows typing, clipboard and notification helpers.

Imported directly rather than through the package so they run on Linux: the
module only touches ctypes.windll inside functions, so everything below can
be exercised anywhere.
"""

import importlib
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))


@pytest.fixture(scope="module")
def system_win():
    """Load the module with the Win32 loader stubbed, so this runs anywhere."""
    import ctypes
    from unittest.mock import Mock

    original = getattr(ctypes, "WinDLL", None)
    ctypes.WinDLL = Mock()              # resolved at import on Windows only
    try:
        module = importlib.import_module("whisper_flow.system_win")
    finally:
        if original is None:
            del ctypes.WinDLL
        else:
            ctypes.WinDLL = original

    # The stub has to answer the call the module makes of it, as user32
    # does. pytest 9.2 remembers a monkeypatch by writing the old value into
    # the target's __dict__ and undoing it with delattr, and a Mock keeps a
    # generated child attribute out of that dict: the undo then deletes a
    # name that was never there, and Mock marks it permanently missing, so
    # every later test patching it gets "has no attribute". Setting it here
    # puts it in the __dict__ where the patch and its undo both expect it.
    if isinstance(module._user32, Mock):        # the loader was stubbed
        module._user32.GetAsyncKeyState = Mock(return_value=0)
    return module


# ------------------------------------------------------------ powershell quoting
def test_an_apostrophe_cannot_end_the_powershell_string(system_win):
    """'can't open device' used to terminate the literal and run as code."""
    quoted = system_win._ps_literal("can't open device")
    assert quoted == "can''t open device"


def test_quotes_are_doubled_not_dropped(system_win):
    assert system_win._ps_literal("'; Remove-Item C:\\ ;'") == (
        "''; Remove-Item C:\\ ;''")


def test_newlines_are_flattened(system_win):
    """A newline would end the command line mid-script."""
    assert "\n" not in system_win._ps_literal("first\nsecond\r\nthird")
    assert system_win._ps_literal("first\nsecond") == "first second"


def test_quoting_survives_non_string_input(system_win):
    assert system_win._ps_literal(42) == "42"


def test_a_quoted_message_still_reads_as_itself(system_win):
    """Escaping must not mangle ordinary text."""
    assert system_win._ps_literal("Recording failed (transcribe)") == (
        "Recording failed (transcribe)")


# ------------------------------------------------------------------- clipboard
def test_the_clip_exe_fallback_sends_a_byte_order_mark(system_win, monkeypatch):
    """Without a BOM clip.exe reads the bytes as the console code page."""
    sent = {}

    def fake_run(cmd, input=None, **kwargs):
        sent["cmd"], sent["input"] = cmd, input
        sent["kwargs"] = kwargs
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(system_win.subprocess, "run", fake_run)
    assert system_win._copy_via_clip_exe("héllo") is True
    assert sent["cmd"] == ["clip.exe"]
    assert sent["input"].startswith(b"\xff\xfe")          # UTF-16 LE BOM
    assert sent["input"].decode("utf-16") == "héllo"
    # clip.exe is a console app; without CREATE_NO_WINDOW it flashes a prompt.
    expected = getattr(system_win.subprocess, "CREATE_NO_WINDOW", 0x08000000)
    assert sent["kwargs"].get("creationflags") == expected


def test_the_fallback_reports_failure_rather_than_raising(system_win, monkeypatch):
    monkeypatch.setattr(system_win.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no clip")))
    assert system_win._copy_via_clip_exe("x") is False


def test_utf16_round_trips_through_the_fallback(system_win, monkeypatch):
    """Failure reports carry arrows and emoji; they must survive intact."""
    sent = {}
    monkeypatch.setattr(
        system_win.subprocess, "run",
        lambda cmd, input=None, **k: sent.update(input=input) or
        type("P", (), {"returncode": 0})())
    text = "❌ Recording failed → check the microphone"
    system_win._copy_via_clip_exe(text)
    assert sent["input"].decode("utf-16") == text


# ------------------------------------------------------------ struct layout
def test_the_union_is_not_padded_to_a_guessed_width(system_win):
    """The exact byte counts only mean anything on Windows - wintypes.DWORD
    is 8 bytes here and 4 there - so this asserts the relationship that
    caused the bug instead: the union must be at least as large as its
    largest member. It was padded to 24, the 32-bit width, while MOUSEINPUT
    on x64 is 32, so SendInput was handed a cbSize 8 bytes short and
    rejected every call with ERROR_INVALID_PARAMETER.
    """
    import ctypes

    assert ctypes.sizeof(system_win._INPUTunion) >= ctypes.sizeof(
        system_win.MOUSEINPUT)
    assert ctypes.sizeof(system_win._INPUTunion) >= ctypes.sizeof(
        system_win.KEYBDINPUT)
    assert ctypes.sizeof(system_win.INPUT) > ctypes.sizeof(system_win._INPUTunion)


def test_a_key_event_carries_the_tag_as_a_number(system_win):
    """dwExtraInfo is ULONG_PTR - an integer, not a pointer to one."""
    event = system_win._key_event(0, 65, system_win.KEYEVENTF_UNICODE)
    assert event.union.ki.dwExtraInfo == system_win.INJECTED_TAG
    assert event.union.ki.wScan == 65


# ----------------------------------------------------------------- focus
def test_focus_is_restored_through_the_foreground_thread(system_win, monkeypatch):
    """SetForegroundWindow refuses a caller that is not already in front.

    Which is exactly this caller. Attaching to the foreground thread's input
    queue first is the documented way round it; without the attach the call
    is a silent no-op and the transcript still lands in the wrong window.
    """
    from unittest.mock import Mock

    user32 = Mock()
    user32.IsWindow.return_value = True
    foreground = [4321]
    user32.GetForegroundWindow.side_effect = lambda: foreground[0]
    user32.GetWindowThreadProcessId.return_value = 77
    user32.AttachThreadInput.return_value = 1

    def set_foreground(hwnd):
        foreground[0] = 1234
        return 1

    user32.SetForegroundWindow.side_effect = set_foreground
    monkeypatch.setattr(system_win, "_user32", user32)
    kernel32 = Mock()
    kernel32.GetCurrentThreadId.return_value = 11
    monkeypatch.setattr(system_win, "_kernel32", kernel32)

    assert system_win.focus_window(1234) is True
    assert user32.AttachThreadInput.call_args_list[0][0][2] is True
    assert user32.AttachThreadInput.call_args_list[-1][0][2] is False, (
        "the input queues were left attached")
    user32.SendInput.assert_not_called()    # no key when none was needed


def _refusing_user32(grant_after_key):
    """user32 whose SetForegroundWindow is refused - the user's input was
    last - until this process has sent a keystroke of its own."""
    from unittest.mock import Mock

    user32 = Mock()
    user32.IsWindow.return_value = True
    user32.IsIconic.return_value = False
    foreground = [4321]
    sent = []
    user32.GetForegroundWindow.side_effect = lambda: foreground[0]
    user32.GetWindowThreadProcessId.return_value = 77
    user32.AttachThreadInput.return_value = 1

    def send_input(count, events, size):
        sent.append([events[i].union.ki.wVk for i in range(count)])
        return count

    def set_foreground(hwnd):
        if grant_after_key and sent:
            foreground[0] = 1234
        return 1

    user32.SendInput.side_effect = send_input
    user32.SetForegroundWindow.side_effect = set_foreground
    return user32, sent


def test_a_refused_window_is_let_back_after_a_no_op_key(system_win,
                                                        monkeypatch):
    """Locked on, Windows refused to bring the field's window back - the
    user's own input was the last - and the words went into the window
    they had moved to. A keystroke of ours that types nothing lifts that."""
    from unittest.mock import Mock

    user32, sent = _refusing_user32(grant_after_key=True)
    monkeypatch.setattr(system_win, "_user32", user32)
    kernel32 = Mock()
    kernel32.GetCurrentThreadId.return_value = 11
    monkeypatch.setattr(system_win, "_kernel32", kernel32)
    monkeypatch.setattr(system_win.time, "sleep", lambda s: None)

    assert system_win.focus_window(1234) is True
    assert user32.SetForegroundWindow.call_count == 2
    # The no-op key, down and up, and nothing that types or opens a menu.
    assert sent == [[system_win.VK_MENU_MASK, system_win.VK_MENU_MASK]]
    user32.BringWindowToTop.assert_called_once()
    assert user32.AttachThreadInput.call_args_list[-1][0][2] is False


def test_a_window_still_refused_says_so(system_win, monkeypatch):
    from unittest.mock import Mock

    user32, _ = _refusing_user32(grant_after_key=False)
    monkeypatch.setattr(system_win, "_user32", user32)
    kernel32 = Mock()
    kernel32.GetCurrentThreadId.return_value = 11
    monkeypatch.setattr(system_win, "_kernel32", kernel32)
    monkeypatch.setattr(system_win.time, "sleep", lambda s: None)
    assert system_win.focus_window(1234) is False


def test_the_field_itself_gets_the_focus_back(system_win, monkeypatch):
    """Raising a window gives focus to the field it last had focused; the
    user may have clicked another field in it since."""
    from unittest.mock import Mock

    user32 = Mock()
    user32.IsWindow.return_value = True
    user32.GetWindowThreadProcessId.return_value = 77
    user32.AttachThreadInput.return_value = 1
    focus = [555]
    user32.SetFocus.side_effect = lambda h: focus.__setitem__(0, h.value)
    monkeypatch.setattr(system_win, "_user32", user32)
    kernel32 = Mock()
    kernel32.GetCurrentThreadId.return_value = 11
    monkeypatch.setattr(system_win, "_kernel32", kernel32)
    monkeypatch.setattr(system_win, "focused_control", lambda: focus[0])

    assert system_win.focus_control(1234, 777) is True
    assert focus == [777]
    assert [c[0][2] for c in user32.AttachThreadInput.call_args_list] == [
        True, False]
    # A page that is its own window, or a field that still has the focus:
    # nothing to do.
    user32.SetFocus.reset_mock()
    assert system_win.focus_control(1234, 1234) is True
    assert system_win.focus_control(1234, 777) is True
    user32.SetFocus.assert_not_called()


def test_a_hop_to_the_locked_window_puts_the_focus_on_its_field(
        system_win, monkeypatch):
    calls = []
    monkeypatch.setattr(system_win, "target_alive", lambda t: True)
    monkeypatch.setattr(system_win, "foreground_window", lambda: 9999)
    monkeypatch.setattr(system_win, "_is_edit_control", lambda h: False)
    monkeypatch.setattr(system_win, "focus_window",
                        lambda h: calls.append(("window", h)) or True)
    monkeypatch.setattr(system_win, "focus_control",
                        lambda w, c: calls.append(("field", w, c)) or True)
    monkeypatch.setattr(system_win, "type_text",
                        lambda t: calls.append(("type", t)) or True)
    monkeypatch.setattr(system_win.time, "sleep", lambda s: None)
    from unittest.mock import Mock
    user32 = Mock()
    user32.IsWindow.return_value = True
    monkeypatch.setattr(system_win, "_user32", user32)

    assert system_win.deliver_to_target("hi", (4321, 777), hop=True) is True
    assert calls[:3] == [("window", 4321), ("field", 4321, 777),
                         ("type", "hi")]
    assert calls[3] == ("window", 9999)      # and back where the user was


def test_a_window_already_in_front_is_left_alone(system_win, monkeypatch):
    from unittest.mock import Mock

    user32 = Mock()
    user32.IsWindow.return_value = True
    user32.GetForegroundWindow.return_value = 1234
    monkeypatch.setattr(system_win, "_user32", user32)

    assert system_win.focus_window(1234) is True
    user32.SetForegroundWindow.assert_not_called()


def test_a_window_that_has_closed_is_not_chased(system_win, monkeypatch):
    from unittest.mock import Mock

    user32 = Mock()
    user32.IsWindow.return_value = False
    monkeypatch.setattr(system_win, "_user32", user32)

    assert system_win.focus_window(1234) is False
    user32.SetForegroundWindow.assert_not_called()


def test_no_saved_window_is_not_an_error(system_win):
    assert system_win.focus_window(0) is False


def _front_stub(iconic):
    from unittest.mock import Mock

    user32 = Mock()
    user32.IsWindow.return_value = True
    user32.IsIconic.return_value = iconic
    user32.GetForegroundWindow.return_value = 1234   # focus lands
    return user32


@pytest.mark.parametrize("iconic, show", [(True, 9), (False, 5)])
def test_a_window_brought_to_front_is_restored_only_when_minimised(
        system_win, monkeypatch, iconic, show):
    """SW_RESTORE on a minimised window; SW_SHOW otherwise, because
    restoring a maximised one would un-maximise it."""
    user32 = _front_stub(iconic)
    monkeypatch.setattr(system_win, "_user32", user32)
    assert system_win.bring_to_front(1234) is True
    assert user32.ShowWindow.call_args[0][1] == show
    user32.BringWindowToTop.assert_called_once()


def test_the_daemon_passes_the_foreground_to_any_process(system_win, monkeypatch):
    from unittest.mock import Mock

    user32 = Mock()
    user32.AllowSetForegroundWindow.return_value = 1
    monkeypatch.setattr(system_win, "_user32", user32)
    assert system_win.allow_foreground() is True
    (arg,), _ = user32.AllowSetForegroundWindow.call_args
    assert arg.value == 0xFFFFFFFF          # ASFW_ANY


# --------------------------------------------------- blinding the listener
def test_the_listener_is_blinded_for_exactly_the_injection(system_win):
    """Not for a guess at how long the injection will take.

    The guess was 0.2s plus a millisecond per character. Too short for a long
    commit, so the race it exists to close could reopen; and far too long for
    a short one, leaving the listener ignoring the keyboard for up to half a
    second after the last word - which is when the next hotkey gets pressed,
    and why holding it appeared to do nothing.
    """
    from whisper_flow import hotkey_win

    hotkey_win._typing_depth = 0
    hotkey_win._settled_at = 0.0

    assert not hotkey_win._suppressed()
    with system_win._hotkeys_blinded():
        assert hotkey_win._suppressed(), (
            "the keyboard was still being read while we typed into it")
    # Still blind through the settling window: the events we queued are not
    # necessarily readable the instant SendInput returns.
    assert hotkey_win._suppressed()
    hotkey_win._settled_at = 0.0
    assert not hotkey_win._suppressed(), (
        "suppression outlived the typing; the hotkey would stop responding")


def test_nested_injections_do_not_uncover_each_other(system_win):
    from whisper_flow import hotkey_win

    hotkey_win._typing_depth = 0
    hotkey_win._settled_at = 0.0

    with system_win._hotkeys_blinded():
        with system_win._hotkeys_blinded():
            assert hotkey_win._suppressed()
        assert hotkey_win._typing_depth == 1
        assert hotkey_win._suppressed()
    assert hotkey_win._typing_depth == 0


def test_the_listener_is_uncovered_even_when_typing_throws(system_win):
    from whisper_flow import hotkey_win

    hotkey_win._typing_depth = 0
    with pytest.raises(RuntimeError):
        with system_win._hotkeys_blinded():
            raise RuntimeError("SendInput exploded")
    assert hotkey_win._typing_depth == 0, (
        "a failed injection left the keyboard permanently ignored")


# ------------------------------------------------- modifiers we hold ourselves
@pytest.fixture
def held_keys(system_win, monkeypatch):
    """Track what is pressed and released, with nothing physically held."""
    from whisper_flow import hotkey_win

    monkeypatch.setattr(hotkey_win, "_active_listener", None, raising=False)
    system_win._injected_down.clear()
    batches = []
    monkeypatch.setattr(system_win, "_send",
                        lambda events: (batches.append(list(events)), True)[1])
    yield system_win, batches
    system_win._injected_down.clear()


def _events(batches, flags):
    return [event.union.ki.wVk for batch in batches for event in batch
            if event.union.ki.wVk in system_win_modifiers() and
            event.union.ki.dwFlags == flags]


def system_win_modifiers():
    from whisper_flow import system_win
    return system_win.MODIFIERS


def test_a_restored_modifier_is_released_again_at_the_end(held_keys):
    """The stuck Alt key, and why shortcuts would fire after a dictation.

    Typing releases Alt/Ctrl, then presses back the ones the user is still
    holding. If they let go mid-injection their own key-up lands on a key
    already released, and our press has no release coming - so Windows
    believes Alt is still down. Super is never re-pressed (that opens Start).
    """
    system_win, batches = held_keys
    system_win.restore_modifiers((system_win.VK_LWIN, system_win.VK_MENU))
    assert system_win._injected_down == {system_win.VK_MENU}
    assert _events(batches, 0) == [system_win.VK_MENU]

    batches.clear()
    released = system_win.release_injected_modifiers()

    assert set(released) == {system_win.VK_MENU}
    assert set(_events(batches, system_win.KEYEVENTF_KEYUP)) == {
        system_win.VK_MENU}, (
        "a key we pressed was never released; it stays down system-wide")
    assert system_win._injected_down == set()


def test_releasing_twice_sends_nothing_the_second_time(held_keys):
    system_win, batches = held_keys
    system_win.restore_modifiers((system_win.VK_CONTROL,))
    system_win.release_injected_modifiers()
    batches.clear()
    assert system_win.release_injected_modifiers() == ()
    assert batches == []


def test_nothing_held_leaves_nothing_to_release(held_keys):
    system_win, batches = held_keys
    system_win.restore_modifiers(())
    assert system_win._injected_down == set()
    assert system_win.release_injected_modifiers() == ()


def test_only_the_hotkeys_own_modifiers_are_pressed_back(system_win, monkeypatch):
    """A Shift the user happens to be holding is not ours to re-press.

    The snapshot covers every modifier that was down. Pressing all of them
    back makes this app responsible for releasing keys it had no business
    touching, and each one is another key that can be left stuck.
    """
    from whisper_flow import hotkey_win

    system_win._injected_down.clear()
    batches = []
    monkeypatch.setattr(system_win, "_send",
                        lambda events: (batches.append(list(events)), True)[1])

    class Listener:
        @staticmethod
        def triggered_keys():
            # super+alt, as configured on the machine that reported this
            return frozenset({hotkey_win.NAME_TO_VK["super"],
                              hotkey_win.NAME_TO_VK["alt"]})

    monkeypatch.setattr(hotkey_win, "_active_listener", Listener,
                        raising=False)
    try:
        system_win.restore_modifiers(
            (system_win.VK_LWIN, system_win.VK_MENU, system_win.VK_SHIFT))
        # Super is never re-pressed (Start menu); Shift is not part of the
        # hotkey; only Alt comes back.
        assert system_win._injected_down == {system_win.VK_MENU}
        assert system_win.VK_SHIFT not in _events(batches, 0)
        assert system_win.VK_LWIN not in _events(batches, 0)
    finally:
        system_win._injected_down.clear()


def test_super_is_never_restored(system_win, monkeypatch):
    """Re-pressing Super mid-hold is what opens Start under live words."""
    from whisper_flow import hotkey_win

    system_win._injected_down.clear()
    batches = []
    monkeypatch.setattr(system_win, "_send",
                        lambda events: (batches.append(list(events)), True)[1])

    class Listener:
        @staticmethod
        def triggered_keys():
            return frozenset({hotkey_win.NAME_TO_VK["super"],
                              hotkey_win.NAME_TO_VK["alt"]})

    monkeypatch.setattr(hotkey_win, "_active_listener", Listener,
                        raising=False)
    try:
        system_win.restore_modifiers(
            (system_win.VK_LWIN, system_win.VK_RWIN, system_win.VK_MENU))
        assert system_win.VK_LWIN not in system_win._injected_down
        assert system_win.VK_RWIN not in system_win._injected_down
        assert system_win._injected_down == {system_win.VK_MENU}
        assert not any(
            e.union.ki.wVk in system_win.WIN_KEYS
            for batch in batches for e in batch), (
            "Super was re-injected; the next release opens Start")
    finally:
        system_win._injected_down.clear()


def test_nothing_is_restored_while_no_hotkey_is_held(system_win, monkeypatch):
    """Pasting outside a push-to-talk holds nothing down on anyone's behalf."""
    from whisper_flow import hotkey_win

    system_win._injected_down.clear()
    monkeypatch.setattr(system_win, "_send", lambda events: True)

    class Listener:
        @staticmethod
        def triggered_keys():
            return frozenset()

    monkeypatch.setattr(hotkey_win, "_active_listener", Listener,
                        raising=False)
    try:
        system_win.restore_modifiers((system_win.VK_CONTROL,))
        assert system_win._injected_down == set()
    finally:
        system_win._injected_down.clear()


# ------------------------------------------------------- the Start menu
def _no_modifiers_held(system_win, monkeypatch):
    """A keyboard with nothing on it, so the escape path can be read plainly."""
    monkeypatch.setattr(system_win._user32, "GetAsyncKeyState", lambda vk: 0)


def _batches(system_win, monkeypatch) -> list:
    sent = []
    monkeypatch.setattr(system_win, "_send",
                        lambda events: (sent.append(list(events)), True)[1])
    return sent


def _in_front(system_win, monkeypatch, *answers):
    """Successive answers from start_menu_in_front, the last one repeating."""
    answers = list(answers)
    monkeypatch.setattr(
        system_win, "start_menu_in_front",
        lambda: answers.pop(0) if len(answers) > 1 else answers[0])


def test_the_start_menu_is_closed_with_escape(system_win, monkeypatch):
    """Once it is up it holds the foreground, and the dictation has nowhere
    to go for as long as the user keeps talking."""
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    _in_front(system_win, monkeypatch, True, False)

    assert system_win.dismiss_start_menu() is True

    escapes = [event.union.ki.dwFlags for batch in sent for event in batch
               if event.union.ki.wVk == system_win.VK_ESCAPE]
    assert escapes == [0, system_win.KEYEVENTF_KEYUP]


def test_a_menu_that_is_not_there_is_left_alone(system_win, monkeypatch):
    """This is asked on every live pass; the ordinary one must send nothing."""
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    _in_front(system_win, monkeypatch, False)

    assert system_win.dismiss_start_menu() is False
    assert sent == []


def test_a_menu_that_will_not_close_says_so(system_win, monkeypatch):
    """The caller reports what is in front instead, rather than typing into it."""
    _no_modifiers_held(system_win, monkeypatch)
    _batches(system_win, monkeypatch)
    _in_front(system_win, monkeypatch, True)
    monkeypatch.setattr(system_win.time, "sleep", lambda _s: None)

    assert system_win.dismiss_start_menu() is False


def test_the_modifiers_come_off_before_the_escape(system_win, monkeypatch):
    """The user is still holding Alt, and Alt+Escape cycles windows."""
    held = {system_win.VK_MENU, system_win.VK_LWIN}
    monkeypatch.setattr(system_win._user32, "GetAsyncKeyState",
                        lambda vk: -0x8000 if vk in held else 0)
    sent = _batches(system_win, monkeypatch)
    _in_front(system_win, monkeypatch, True, False)

    system_win.dismiss_start_menu()

    order = []
    for index, batch in enumerate(sent):
        for event in batch:
            if (event.union.ki.wVk in held
                    and event.union.ki.dwFlags & system_win.KEYEVENTF_KEYUP):
                order.append(("released", index))
            if event.union.ki.wVk == system_win.VK_ESCAPE:
                order.append(("escape", index))
    releases = [i for what, i in order if what == "released"]
    escapes = [i for what, i in order if what == "escape"]
    assert releases and escapes and max(releases) < min(escapes)


def test_the_keys_the_user_holds_go_back_down_afterwards(system_win,
                                                         monkeypatch):
    """Leaving Alt up tells the listener the push-to-talk was let go.

    Super is never re-pressed: that is what opens Start. Super was also never
    released for typing, so it is still down from the user's hold.
    """
    from whisper_flow import hotkey_win

    held = {system_win.VK_MENU, system_win.VK_LWIN}
    monkeypatch.setattr(system_win._user32, "GetAsyncKeyState",
                        lambda vk: -0x8000 if vk in held else 0)
    sent = _batches(system_win, monkeypatch)
    _in_front(system_win, monkeypatch, True, False)
    monkeypatch.setattr(system_win, "raise_overlay", lambda: None)

    class Listener:
        @staticmethod
        def triggered_keys():
            return frozenset(held)

    monkeypatch.setattr(hotkey_win, "_active_listener", Listener,
                        raising=False)
    system_win._injected_down.clear()
    try:
        system_win.dismiss_start_menu()
        assert system_win._injected_down == {system_win.VK_MENU}
        pressed = {event.union.ki.wVk for event in sent[-1]
                   if event.union.ki.dwFlags == 0}
        assert system_win.VK_MENU in pressed
        assert system_win.VK_LWIN not in pressed
    finally:
        system_win._injected_down.clear()


def test_the_listener_is_blind_while_the_escape_is_sent(system_win,
                                                        monkeypatch):
    """It polls the same state table; our Escape would read as the user's,
    and cancel the dictation this is trying to rescue."""
    from whisper_flow import hotkey_win

    _no_modifiers_held(system_win, monkeypatch)
    _in_front(system_win, monkeypatch, True, False)
    depths = []
    monkeypatch.setattr(
        system_win, "_send",
        lambda events: (depths.append(hotkey_win._typing_depth), True)[1])

    system_win.dismiss_start_menu()
    assert depths and all(depth > 0 for depth in depths)


def test_only_the_shell_is_ever_escaped(system_win):
    """Every UWP application shares the Start menu's window class, and
    pressing Escape into one of those because it happened to be in front is
    exactly what this must never do."""
    assert "startmenuexperiencehost.exe" in system_win.START_MENU_PROCESSES
    assert "searchhost.exe" in system_win.START_MENU_PROCESSES
    assert not any(name.endswith(".corewindow")
                   for name in system_win.START_MENU_PROCESSES)


def test_an_unreadable_window_is_not_the_start_menu(system_win, monkeypatch):
    """window_process_name answers "" when Win32 will not say, and "" must
    not match anything."""
    monkeypatch.setattr(system_win, "foreground_window", lambda: 0)
    assert system_win.start_menu_in_front() is False
    assert "" not in system_win.START_MENU_PROCESSES


# ------------------------------------------ what we did just before it
def test_what_we_last_injected_is_remembered(system_win, monkeypatch):
    """The menu opening is still unexplained, and this is the missing half.

    Three fixes have aimed at the keystrokes around it. Which of ours it
    actually followed, and by how long, is what no log has ever said.
    """
    _no_modifiers_held(system_win, monkeypatch)
    _batches(system_win, monkeypatch)

    system_win.release_modifiers()
    ago, what = system_win.last_injection()
    assert "released" in what, what
    assert ago < 1.0, "the timestamp is not being taken"

    system_win.spoil_start_menu()
    _ago, what = system_win.last_injection()
    assert "no-op" in what, what


def test_the_close_says_what_it_followed(system_win, monkeypatch):
    """A log line naming only the menu leaves the cause to be guessed at."""
    _no_modifiers_held(system_win, monkeypatch)
    _batches(system_win, monkeypatch)
    _in_front(system_win, monkeypatch, True, False)
    lines = []
    monkeypatch.setattr(system_win, "log", lines.append)

    system_win.spoil_start_menu()
    system_win.dismiss_start_menu()

    opened = [line for line in lines if "Start menu has the foreground" in line]
    assert opened, lines
    assert "no-op" in opened[0], (
        f"the line does not say what we did last: {opened[0]}")
    assert "s after we" in opened[0], "nor how long before"


def test_typing_counts_as_the_last_thing_we_did(system_win, monkeypatch):
    """Live typing is where the user says this comes from, so it has to
    be one of the answers this can give."""
    _no_modifiers_held(system_win, monkeypatch)
    _batches(system_win, monkeypatch)
    monkeypatch.setattr(system_win, "_insert_via_messages", lambda text: False)
    monkeypatch.setattr(system_win, "start_menu_in_front", lambda: False)

    system_win.type_text("hello")
    _ago, what = system_win.last_injection()
    assert "modifier" in what or "character" in what, what


# ----------------------------------------------------- message-based insert
def test_edit_classes_cover_the_common_hosts(system_win):
    """Notepad, dialogs, and Office all need to hit EM_REPLACESEL."""
    assert "edit" in system_win.EDIT_CLASSES
    assert "richedit50w" in system_win.EDIT_CLASSES
    assert "richeditd2dpt" in system_win.EDIT_CLASSES


def test_is_edit_control_accepts_richedit_prefixes(system_win, monkeypatch):
    monkeypatch.setattr(system_win, "window_class_name",
                        lambda hwnd: "richeditd2dpt")
    assert system_win._is_edit_control(1) is True
    monkeypatch.setattr(system_win, "window_class_name",
                        lambda hwnd: "chrome_widgetwin_1")
    assert system_win._is_edit_control(1) is False
    monkeypatch.setattr(system_win, "window_class_name", lambda hwnd: "")
    assert system_win._is_edit_control(1) is False


def test_type_text_prefers_the_message_path(system_win, monkeypatch):
    """No keystrokes when the focused control can take EM_REPLACESEL.

    That is the only path that is safe with Alt and Ctrl still physically
    down: it never writes the key state table the hotkey listener polls,
    and never produces the Alt KEYUP/KEYDOWN churn that opens menus.
    """
    sent = _batches(system_win, monkeypatch)
    monkeypatch.setattr(system_win, "start_menu_in_front", lambda: False)
    monkeypatch.setattr(system_win, "_insert_via_messages",
                        lambda text: text == "hello")

    assert system_win.type_text("hello") is True
    assert sent == [], "SendInput ran even though the message path took it"


def test_type_text_falls_back_to_sendinput(system_win, monkeypatch):
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    monkeypatch.setattr(system_win, "start_menu_in_front", lambda: False)
    monkeypatch.setattr(system_win, "_insert_via_messages", lambda text: False)

    assert system_win.type_text("hi") is True
    assert sent, "SendInput fallback never ran"
    unicode_events = [
        event for batch in sent for event in batch
        if event.union.ki.dwFlags & system_win.KEYEVENTF_UNICODE
    ]
    assert unicode_events, "the fallback did not type any characters"


def test_atomic_batch_restores_only_the_hotkey(system_win, monkeypatch):
    from whisper_flow import hotkey_win

    held = (system_win.VK_LWIN, system_win.VK_MENU, system_win.VK_SHIFT)

    class Listener:
        @staticmethod
        def triggered_keys():
            return frozenset({hotkey_win.NAME_TO_VK["super"],
                              hotkey_win.NAME_TO_VK["alt"]})

        @staticmethod
        def adopt_super_release():
            return True

    monkeypatch.setattr(hotkey_win, "_active_listener", Listener,
                        raising=False)
    system_win._injected_down.clear()
    try:
        events = system_win._atomic_type_events("x", held)
        downs = [e.union.ki.wVk for e in events
                 if e.union.ki.wVk in system_win.MODIFIERS
                 and e.union.ki.dwFlags == 0]
        assert system_win.VK_LWIN not in downs   # Super never re-pressed
        assert system_win.VK_MENU in downs
        assert system_win.VK_SHIFT not in downs
        ups = [e.union.ki.wVk for e in events
               if e.union.ki.wVk in system_win.MODIFIERS
               and e.union.ki.dwFlags & system_win.KEYEVENTF_KEYUP]
        assert system_win.VK_MENU in ups
        # Super is down again (a key-repeat since the listener took it out):
        # it comes out before the text, inside the no-op key, so no character
        # is a Windows shortcut - and it is never pressed back.
        assert system_win.VK_LWIN in ups
        vks = [(e.union.ki.wVk, e.union.ki.dwFlags) for e in events]
        up = vks.index((system_win.VK_LWIN, system_win.KEYEVENTF_KEYUP))
        assert vks[up - 1] == (system_win.VK_MENU_MASK, 0)
        assert vks[up + 1] == (system_win.VK_MENU_MASK,
                               system_win.KEYEVENTF_KEYUP)
        unicode_at = next(i for i, e in enumerate(events)
                          if e.union.ki.dwFlags & system_win.KEYEVENTF_UNICODE)
        assert up < unicode_at
    finally:
        system_win._injected_down.clear()


def test_a_super_held_outside_the_chord_is_left_alone(system_win, monkeypatch):
    from whisper_flow import hotkey_win

    class Listener:
        @staticmethod
        def triggered_keys():
            return frozenset({hotkey_win.NAME_TO_VK["ctrl"],
                              hotkey_win.NAME_TO_VK["alt"]})

        def adopt_super_release(self):
            return hotkey_win.WinHotkeyListener.adopt_super_release(self)

    monkeypatch.setattr(hotkey_win, "_active_listener", Listener(),
                        raising=False)
    system_win._injected_down.clear()
    try:
        events = system_win._atomic_type_events(
            "x", (system_win.VK_LWIN, system_win.VK_MENU))
        assert not any(e.union.ki.wVk == system_win.VK_LWIN for e in events)
    finally:
        system_win._injected_down.clear()


def test_a_paste_while_the_chord_is_held_does_not_use_ctrl_v(
        system_win, monkeypatch):
    """Ctrl+V with the Windows key held is Win+Ctrl+V: the sound output page.

    Releasing the key in the same batch does not stop it - the shell reads
    the key the user is still holding - so the paste goes out as
    Shift+Insert, which no Windows chord claims.
    """
    from whisper_flow import hotkey_win

    class Listener:
        @staticmethod
        def triggered_keys():
            return frozenset({hotkey_win.NAME_TO_VK["super"],
                              hotkey_win.NAME_TO_VK["alt"]})

        @staticmethod
        def adopt_super_release():
            return True

    monkeypatch.setattr(hotkey_win, "_active_listener", Listener,
                        raising=False)
    system_win._injected_down.clear()
    try:
        events = system_win._atomic_type_events("", (), paste=True)
        vks = [(e.union.ki.wVk, e.union.ki.dwFlags) for e in events]
        assert (system_win.VK_CONTROL, 0) not in vks
        assert (system_win.VK_V, 0) not in vks
        assert (system_win.VK_SHIFT, 0) in vks
        assert (system_win.VK_INSERT, system_win.KEYEVENTF_EXTENDEDKEY) in vks
        # The Windows key still comes out, wrapped in the no-op key.
        up = vks.index((system_win.VK_LWIN, system_win.KEYEVENTF_KEYUP))
        assert vks[0] == (system_win.VK_MENU_MASK, 0)
        mask_up = vks.index((system_win.VK_MENU_MASK,
                             system_win.KEYEVENTF_KEYUP))
        assert up < mask_up
        assert all(vk in system_win.WIN_KEYS
                   and flags & system_win.KEYEVENTF_KEYUP
                   for vk, flags in vks[1:mask_up])
        assert not any(e.union.ki.wVk == system_win.VK_LWIN
                       and e.union.ki.dwFlags == 0 for e in events)
    finally:
        system_win._injected_down.clear()


def test_a_paste_without_a_listener_leaves_super_alone(system_win, monkeypatch):
    """Nothing holds the chord, so it is not ours: the key is not touched.

    Ctrl+V would still be Win+Ctrl+V with it down, so the paste is
    Shift+Insert either way.
    """
    from whisper_flow import hotkey_win

    monkeypatch.setattr(hotkey_win, "_active_listener", None, raising=False)
    system_win._injected_down.clear()
    try:
        events = system_win._atomic_type_events(
            "", (system_win.VK_LWIN,), paste=True)
        vks = [(e.union.ki.wVk, e.union.ki.dwFlags) for e in events]
        assert (system_win.VK_INSERT, system_win.KEYEVENTF_EXTENDEDKEY) in vks
        assert (system_win.VK_V, 0) not in vks
        assert not any(vk in system_win.WIN_KEYS for vk, _ in vks)
    finally:
        system_win._injected_down.clear()


def test_shift_insert_is_the_navigation_insert_not_the_numpad_one(system_win):
    """Without the extended flag VK_INSERT is numpad 0/Ins, and with Num Lock
    on Windows cancels Shift for it: the app got a bare Insert, which turned
    on overtype mode instead of pasting."""
    events = system_win._paste_key_events(insert=True)
    keys = [(e.union.ki.wVk, e.union.ki.wScan, e.union.ki.dwFlags)
            for e in events]
    ext, up = system_win.KEYEVENTF_EXTENDEDKEY, system_win.KEYEVENTF_KEYUP
    assert keys == [
        (system_win.VK_SHIFT, 0, 0),
        (system_win.VK_INSERT, 0x52, ext),
        (system_win.VK_INSERT, 0x52, ext | up),
        (system_win.VK_SHIFT, 0, up),
    ]


def test_typing_that_takes_super_out_keeps_the_chord_held():
    """Else the listener reads the missing key as the user letting go."""
    from whisper_flow import hotkey_win

    listener = hotkey_win.WinHotkeyListener.__new__(hotkey_win.WinHotkeyListener)
    listener._synthetic_down = set()
    listener._super_came_back = True
    listener.triggered_keys = lambda: frozenset(
        {hotkey_win.SUPER_VK, hotkey_win.NAME_TO_VK["alt"]})
    assert listener.adopt_super_release() is True
    assert hotkey_win.SUPER_VK in listener._synthetic_down
    assert listener._super_came_back is False


def test_insert_via_messages_skips_non_edit_focus(system_win, monkeypatch):
    monkeypatch.setattr(system_win, "focused_control", lambda: 42)
    monkeypatch.setattr(system_win, "_is_edit_control", lambda hwnd: False)
    called = []
    monkeypatch.setattr(
        system_win, "_insert_via_replace_sel",
        lambda hwnd, text: called.append(text) or True)
    assert system_win._insert_via_messages("hello") is False
    assert called == []


def test_insert_via_messages_uses_replace_sel_on_edit(system_win, monkeypatch):
    monkeypatch.setattr(system_win, "focused_control", lambda: 42)
    monkeypatch.setattr(system_win, "_is_edit_control", lambda hwnd: True)
    monkeypatch.setattr(
        system_win, "_insert_via_replace_sel",
        lambda hwnd, text: hwnd == 42 and text == "hello")
    assert system_win._insert_via_messages("hello") is True
    _ago, what = system_win.last_injection()
    assert "EM_REPLACESEL" in what


# ------------------------------------- the Windows key, out of the hold
def test_the_windows_key_is_taken_out_of_the_hold(system_win, monkeypatch):
    """A held Windows key turns every typed character into a shell shortcut.

    Win+Down minimises the focused window, Win+D shows the desktop. Live
    dictation types while the chord is physically held, so the key has to
    leave the state table - once, at the press - or the words never reach
    the window and the desktop starts doing things on its own.
    """
    held = {system_win.VK_LWIN, system_win.VK_RWIN}
    monkeypatch.setattr(
        system_win._user32, "GetAsyncKeyState",
        lambda vk: -0x8000 if vk in held else 0)
    batches = []
    monkeypatch.setattr(system_win, "_send",
                        lambda events: (batches.append(list(events)), True)[1])

    released = system_win.strip_super()

    assert set(released) == held
    assert len(batches) == 1, "the release must be one atomic batch"
    batch = batches[0]
    vks = [event.union.ki.wVk for event in batch]
    assert vks == [system_win.VK_MENU_MASK, system_win.VK_LWIN,
                   system_win.VK_RWIN, system_win.VK_MENU_MASK], (
        "the no-op key must bracket the release, or the Windows-key release "
        "is a lone tap and opens Start")
    assert batch[0].union.ki.dwFlags == 0
    assert batch[-1].union.ki.dwFlags & system_win.KEYEVENTF_KEYUP
    for event in batch[1:-1]:
        assert event.union.ki.dwFlags & system_win.KEYEVENTF_KEYUP, (
            "the Windows key was pressed, not released")
    assert not system_win._injected_down, (
        "it is never pressed back, so there is nothing of ours to release")


def test_nothing_is_released_when_the_windows_key_is_not_down(
        system_win, monkeypatch):
    monkeypatch.setattr(system_win._user32, "GetAsyncKeyState", lambda vk: 0)
    batches = []
    monkeypatch.setattr(system_win, "_send",
                        lambda events: (batches.append(list(events)), True)[1])

    assert system_win.strip_super() == ()
    assert batches == []


def test_a_refused_release_does_not_claim_the_key_is_up(system_win, monkeypatch):
    """The listener must not fake a hold for a release that never happened."""
    monkeypatch.setattr(
        system_win._user32, "GetAsyncKeyState",
        lambda vk: -0x8000 if vk == system_win.VK_LWIN else 0)
    monkeypatch.setattr(system_win, "_send", lambda events: False)

    assert system_win.strip_super() == ()


def test_the_last_injection_says_the_windows_key_was_released(
        system_win, monkeypatch):
    monkeypatch.setattr(
        system_win._user32, "GetAsyncKeyState",
        lambda vk: -0x8000 if vk == system_win.VK_LWIN else 0)
    monkeypatch.setattr(system_win, "_send", lambda events: True)

    system_win.strip_super()
    _ago, what = system_win.last_injection()
    assert "Windows key" in what


# ------------------------------------------------ the string handed to Win32
def test_the_text_sent_to_an_edit_control_is_still_alive_when_it_is_read(
        system_win, monkeypatch):
    """The string's memory was freed before SendMessageW read it, so the first
    few characters of each chunk came out as allocator garbage - an opening
    that reads as fragments, then correct text."""
    import ctypes
    import gc
    from unittest.mock import Mock

    seen = []

    def read_the_message(hwnd, msg, wparam, lparam):
        # What the control does: read the text at lParam. First give the
        # allocator every chance to have reused a block that was freed early.
        gc.collect()
        churn = [("x" * 16 + str(i)).encode("utf-16-le") for i in range(2000)]
        seen.append(ctypes.wstring_at(lparam))
        del churn
        return 0

    stub = Mock()
    stub.SendMessageW = read_the_message
    monkeypatch.setattr(system_win, "_user32", stub)
    text = "Can you check if there is anything we can do to speed this up"
    system_win._send_message(1234, system_win.EM_REPLACESEL, 1, text)
    assert seen == [text]


def test_an_integer_lparam_is_passed_through_unchanged(system_win, monkeypatch):
    from unittest.mock import Mock

    stub = Mock()
    stub.SendMessageW = Mock(return_value=7)
    monkeypatch.setattr(system_win, "_user32", stub)
    assert system_win._send_message(1, 2, 3, 99) == 7
    assert stub.SendMessageW.call_args.args[3] == 99


# ------------------------------------------- what is typed, and what is refused
def test_a_tab_or_return_is_never_typed_as_a_key(system_win, monkeypatch):
    """Typed as a character they are Tab and Enter to the application: focus
    moves, or a chat box submits."""
    seen = []
    monkeypatch.setattr(system_win, "start_menu_in_front", lambda: False)
    monkeypatch.setattr(system_win, "raise_overlay", lambda: None)
    monkeypatch.setattr(system_win, "_insert_via_messages",
                        lambda text: seen.append(text) or True)
    system_win.type_text("one\ttwo\r\nthree")
    assert seen == ["one two three"]


def test_a_lone_surrogate_does_not_stop_the_typing(system_win):
    events = system_win._unicode_events("a\ud800b")
    assert len(events) == 6                 # three characters, down and up


def test_an_elevated_target_refusing_the_message_is_a_failure(
        system_win, monkeypatch):
    """EM_REPLACESEL returns nothing, so access denied is the only sign the
    text did not land - and 'it landed' skipped every fallback."""
    from unittest.mock import Mock

    stub = Mock()
    stub.IsWindow = Mock(return_value=1)
    stub.SendMessageW = Mock(return_value=0)
    monkeypatch.setattr(system_win, "_user32", stub)
    monkeypatch.setattr(system_win, "_last_error",
                        lambda: system_win.ERROR_ACCESS_DENIED)
    assert system_win._insert_via_replace_sel(1234, "hello") is False
    stub.SendMessageW.assert_called_once()      # it was tried, and refused


def test_an_accepted_message_is_a_success(system_win, monkeypatch):
    from unittest.mock import Mock

    stub = Mock()
    stub.IsWindow = Mock(return_value=1)
    stub.SendMessageW = Mock(return_value=0)
    monkeypatch.setattr(system_win, "_user32", stub)
    monkeypatch.setattr(system_win, "_last_error", lambda: 0)
    assert system_win._insert_via_replace_sel(1234, "hello") is True


def test_a_paste_message_to_a_browser_is_not_a_paste(system_win, monkeypatch):
    """It succeeds as a message and does nothing; claiming otherwise skipped
    the Ctrl+V that would have worked."""
    from unittest.mock import Mock

    stub = Mock()
    stub.IsWindow = Mock(return_value=1)
    monkeypatch.setattr(system_win, "_user32", stub)
    monkeypatch.setattr(system_win, "focused_control", lambda: 77)
    monkeypatch.setattr(system_win, "_is_edit_control", lambda hwnd: False)
    assert system_win._paste_via_message() is False
    stub.SendMessageW.assert_not_called()


# ================================================== delivering to a locked field
@pytest.fixture
def locked(system_win, monkeypatch):
    """system_win with the Win32 edges stubbed; records what delivery did."""
    from unittest.mock import Mock

    state = {"foreground": 100, "focused": 0, "alive": {100, 200, 300},
             "edit": {200}, "typed": [], "replaced": [], "focus_calls": [],
             "focus_ok": True}
    stub = Mock()
    stub.IsWindow = lambda hwnd: 1 if int(getattr(hwnd, "value", hwnd)) in state["alive"] else 0
    monkeypatch.setattr(system_win, "_user32", stub)
    monkeypatch.setattr(system_win, "foreground_window", lambda: state["foreground"])
    monkeypatch.setattr(system_win, "focused_control", lambda: state["focused"])
    monkeypatch.setattr(system_win, "_is_edit_control", lambda h: h in state["edit"])
    monkeypatch.setattr(system_win, "_insert_via_replace_sel",
                        lambda h, t: state["replaced"].append((h, t)) or True)
    monkeypatch.setattr(system_win, "type_text",
                        lambda t: state["typed"].append((t, state["foreground"])) or True)

    def focus(hwnd):
        state["focus_calls"].append(hwnd)
        if state["focus_ok"]:
            state["foreground"] = hwnd
        return state["focus_ok"]

    monkeypatch.setattr(system_win, "focus_window", focus)
    monkeypatch.setattr(system_win, "_passing_foreground", lambda hwnd: False)
    monkeypatch.setattr(system_win.time, "sleep", lambda s: None)
    return state


def test_a_vanished_window_has_nowhere_to_deliver(system_win, locked):
    assert system_win.deliver_to_target("hi", (999, 999)) is False
    assert locked["typed"] == [] and locked["replaced"] == []


def test_the_window_still_in_front_is_typed_into_as_normal(system_win, locked):
    locked["foreground"] = 100
    assert system_win.deliver_to_target("hi", (100, 100)) is True
    assert locked["typed"] == [("hi", 100)]


def test_a_native_field_gets_its_text_without_anything_moving(
        system_win, locked):
    """The user is working in another window; nothing is raised, no focus is
    taken, and the words arrive where they were started."""
    locked["foreground"] = 300           # somewhere else entirely
    assert system_win.deliver_to_target("hi", (100, 200), hop=False) is True
    assert locked["replaced"] == [(200, "hi")]
    assert locked["focus_calls"] == []


def test_focus_moved_to_another_field_in_the_same_window_still_reaches_the_first(
        system_win, locked):
    locked["foreground"] = 100
    locked["focused"] = 555              # a different control now has focus
    assert system_win.deliver_to_target("hi", (100, 200)) is True
    assert locked["replaced"] == [(200, "hi")]


def test_a_live_word_for_a_web_field_is_held_rather_than_hopping(
        system_win, locked):
    locked["foreground"] = 300
    assert system_win.deliver_to_target("hi", (100, 100), hop=False) is False
    assert locked["focus_calls"] == [] and locked["typed"] == []


def test_the_final_paste_hops_to_the_window_and_hands_focus_straight_back(
        system_win, locked):
    locked["foreground"] = 300
    assert system_win.deliver_to_target("hi", (100, 100), hop=True) is True
    assert locked["typed"] == [("hi", 100)]          # typed while it was up
    assert locked["focus_calls"] == [100, 300]       # and back to where they were
    assert locked["foreground"] == 300


def test_focus_is_handed_back_even_when_the_paste_fails(system_win, locked, monkeypatch):
    locked["foreground"] = 300

    def explode(text):
        raise OSError("typing refused")

    monkeypatch.setattr(system_win, "type_text", explode)
    with pytest.raises(OSError):
        system_win.deliver_to_target("hi", (100, 100), hop=True)
    assert locked["focus_calls"] == [100, 300]


def test_a_window_that_will_not_come_forward_holds_the_text(system_win, locked):
    locked["foreground"] = 300
    locked["focus_ok"] = False
    assert system_win.deliver_to_target("hi", (100, 100), hop=True) is False
    assert locked["typed"] == []


def test_capturing_the_target_names_the_window_and_the_field(system_win, locked):
    locked["foreground"] = 100
    locked["focused"] = 200
    assert system_win.capture_target() == (100, 200)
    locked["focused"] = 0
    assert system_win.capture_target() == (100, 100)    # a browser: the window
    locked["foreground"] = 0
    assert system_win.capture_target() is None


def test_without_a_listener_typing_leaves_super_alone(system_win, monkeypatch):
    """Nothing holds the chord, so taking the key out could not be undone."""
    from whisper_flow import hotkey_win

    monkeypatch.setattr(hotkey_win, "_active_listener", None, raising=False)
    system_win._injected_down.clear()
    try:
        events = system_win._atomic_type_events(
            "x", (system_win.VK_LWIN, system_win.VK_MENU))
        assert not any(e.union.ki.wVk in system_win.WIN_KEYS for e in events)
    finally:
        system_win._injected_down.clear()


# ------------------------------------------------- browsers get a paste
def _browser(system_win, monkeypatch, cls="chrome_widgetwin_1"):
    monkeypatch.setattr(system_win, "start_menu_in_front", lambda: False)
    monkeypatch.setattr(system_win, "_insert_via_messages", lambda text: False)
    monkeypatch.setattr(system_win, "focused_control", lambda: 7)
    monkeypatch.setattr(system_win, "foreground_window", lambda: 7)
    monkeypatch.setattr(system_win, "window_class_name", lambda hwnd: cls)
    monkeypatch.setattr(system_win, "raise_overlay", lambda: None)


def _clipboard(monkeypatch, answer, *, sends=True):
    """Stand in for clipboard_win.paste; it calls send() as the real one does."""
    from whisper_flow import clipboard_win

    calls = []

    def paste(text, send, timeout=None, readers=None):
        calls.append(text)
        if answer is not None and sends:
            send()
        return answer

    monkeypatch.setattr(clipboard_win, "paste", paste)
    return calls


def test_a_browser_window_is_pasted_into_not_typed_at(system_win, monkeypatch):
    """A burst of keystrokes loses letters in React/Lexical editors: "That's
    not cor that we  testi" for "That's not correct, that we are testing"."""
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    _browser(system_win, monkeypatch)
    calls = _clipboard(monkeypatch, True)

    assert system_win.type_text(" that we are testing") is True
    assert calls == ["that we are testing"]
    keys = [event.union.ki for batch in sent for event in batch]
    # Only the separating space is a keystroke; the words are one paste.
    assert [k.wScan for k in keys if k.dwFlags & system_win.KEYEVENTF_UNICODE
            and not k.dwFlags & system_win.KEYEVENTF_KEYUP] == [ord(" ")]
    assert [k.wVk for k in keys if not k.dwFlags & system_win.KEYEVENTF_KEYUP
            and k.wVk in (system_win.VK_CONTROL, system_win.VK_V)] == [
        system_win.VK_CONTROL, system_win.VK_V]


def _down_sequence(system_win, keys):
    """The presses in order: a character, or the name of a key."""
    out = []
    for k in keys:
        if k.dwFlags & system_win.KEYEVENTF_KEYUP:
            continue
        if k.dwFlags & system_win.KEYEVENTF_UNICODE:
            out.append(chr(k.wScan))
        elif k.wVk == system_win.VK_CONTROL:
            out.append("ctrl")
        elif k.wVk == system_win.VK_V:
            out.append("v")
    return out


def test_the_space_between_live_chunks_is_typed_not_pasted(system_win,
                                                           monkeypatch):
    """Teams turns a paste into HTML, where a space at its start collapses:
    "Do you seeor,get any notificationsfrom this, group chat?" - each live
    chunk intact, the space in front of it gone. The space goes in as a key,
    ahead of the paste, in the same batch."""
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    _browser(system_win, monkeypatch)
    calls = _clipboard(monkeypatch, True)

    assert system_win.type_text(" from this, group chat? ") is True
    assert calls == ["from this, group chat?"]
    assert len(sent) == 1, "the space and the paste must be one batch"
    assert _down_sequence(system_win, [e.union.ki for e in sent[0]]) == [
        " ", "ctrl", "v", " "]


def test_the_first_chunk_has_no_space_to_type(system_win, monkeypatch):
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    _browser(system_win, monkeypatch)
    calls = _clipboard(monkeypatch, True)

    assert system_win.type_text("Do you see") is True
    assert calls == ["Do you see"]
    assert _down_sequence(
        system_win, [e.union.ki for b in sent for e in b]) == ["ctrl", "v"]


def test_a_chunk_of_nothing_but_spaces_is_typed(system_win, monkeypatch):
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    _browser(system_win, monkeypatch)
    calls = _clipboard(monkeypatch, True)

    assert system_win.type_text(" ") is True
    assert calls == []
    assert " " in _down_sequence(
        system_win, [e.union.ki for b in sent for e in b])


def test_an_owned_hold_types_the_space_around_its_paste(system_win,
                                                        monkeypatch):
    _owned_hold(monkeypatch)
    events = system_win._atomic_type_events("", (), paste=True,
                                            around=(" ", ""))
    assert _down_sequence(system_win, [e.union.ki for e in events]) == [
        " ", "ctrl", "v"]


def test_firefox_and_edge_hosts_count_as_browsers(system_win, monkeypatch):
    for cls in ("chrome_renderwidgethosthwnd", "mozillawindowclass"):
        _browser(system_win, monkeypatch, cls)
        assert system_win._pastes_better() is True
    _browser(system_win, monkeypatch, "notepad")
    assert system_win._pastes_better() is False


def test_a_clipboard_that_cannot_be_borrowed_is_typed_instead(system_win,
                                                               monkeypatch):
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    _browser(system_win, monkeypatch)
    _clipboard(monkeypatch, None)

    assert system_win.type_text("hi") is True
    assert [event for batch in sent for event in batch
            if event.union.ki.dwFlags & system_win.KEYEVENTF_UNICODE]


def test_a_paste_nobody_read_is_reported_not_retyped(system_win, monkeypatch):
    """Typing it as well could put the words in twice if the app reads late."""
    _no_modifiers_held(system_win, monkeypatch)
    sent = _batches(system_win, monkeypatch)
    _browser(system_win, monkeypatch)
    _clipboard(monkeypatch, False)

    assert system_win.type_text("hi") is False
    assert not [event for batch in sent for event in batch
                if event.union.ki.dwFlags & system_win.KEYEVENTF_UNICODE]


def test_nothing_is_owed_when_the_paste_was_never_sent(system_win, monkeypatch):
    """Building the Ctrl+V batch records the hotkey's modifiers as pressed
    back; a paste refused before sending must not leave that record."""
    monkeypatch.setattr(system_win._user32, "GetAsyncKeyState",
                        lambda vk: 0x8000 if vk == system_win.VK_MENU else 0)
    _batches(system_win, monkeypatch)
    _browser(system_win, monkeypatch)
    _clipboard(monkeypatch, None)
    monkeypatch.setattr(system_win, "_type_via_sendinput", lambda text: True)
    monkeypatch.setattr(system_win, "_injected_down", set())

    system_win.type_text("hi")
    assert system_win._injected_down == set()


# ------------------------------------- a hold the key helper owns
def _owned_hold(monkeypatch):
    from whisper_flow import hotkey_win

    class Listener:
        @staticmethod
        def hook_owns_hold():
            return True

        @staticmethod
        def triggered_keys():
            return frozenset({hotkey_win.NAME_TO_VK["super"],
                              hotkey_win.NAME_TO_VK["alt"]})

        @staticmethod
        def adopt_super_release():
            raise AssertionError("an owned hold has no Windows key to adopt")

    monkeypatch.setattr(hotkey_win, "_active_listener", Listener,
                        raising=False)


def test_an_owned_hold_types_the_words_and_nothing_else(system_win,
                                                        monkeypatch):
    """Windows has none of the hotkey's keys down: no release, no no-op
    key, nothing pressed back - just the characters."""
    _owned_hold(monkeypatch)
    system_win._injected_down.clear()
    events = system_win._atomic_type_events("hi", ())
    flags = [e.union.ki.dwFlags for e in events]
    assert all(f & system_win.KEYEVENTF_UNICODE for f in flags)
    assert len(events) == 4
    assert system_win._injected_down == set()


def test_an_owned_hold_pastes_with_ctrl_v(system_win, monkeypatch):
    """No Windows key is down, so Ctrl+V is a paste, not the sound menu."""
    _owned_hold(monkeypatch)
    events = system_win._atomic_type_events("", (), paste=True)
    vks = [(e.union.ki.wVk, e.union.ki.dwFlags) for e in events]
    assert vks == [(system_win.VK_CONTROL, 0), (system_win.VK_V, 0),
                   (system_win.VK_V, system_win.KEYEVENTF_KEYUP),
                   (system_win.VK_CONTROL, system_win.KEYEVENTF_KEYUP)]


def test_an_owned_hold_lets_go_of_a_stray_modifier_and_keeps_it_up(
        system_win, monkeypatch):
    """A Shift the user happens to hold is released, masked, and not ours to
    press back."""
    _owned_hold(monkeypatch)
    system_win._injected_down.clear()
    events = system_win._atomic_type_events("a", (system_win.VK_SHIFT,))
    vks = [(e.union.ki.wVk, e.union.ki.dwFlags) for e in events]
    up = system_win.KEYEVENTF_KEYUP
    assert vks[:3] == [(system_win.VK_MENU_MASK, 0),
                       (system_win.VK_SHIFT, up),
                       (system_win.VK_MENU_MASK, up)]
    assert not any(vk == system_win.VK_SHIFT and not f & up
                   for vk, f in vks)
    assert system_win._injected_down == set()


# ------------------------------------------- the field inside a browser window
class _Capture:
    """What uia_win.FieldCapture hands back: the element, once read."""

    def __init__(self, field):
        self._field = field
        self.released = False

    def field(self, timeout=1.0):
        return self._field

    def release(self):
        self.released = True


@pytest.fixture
def fields(system_win, locked, monkeypatch):
    """UI Automation stubbed: which field has the focus, and SetFocus."""
    state = {"focused_field": "box-a", "focus_ok": True, "set": [],
             "returned": []}
    monkeypatch.setattr(system_win, "_field_check",
                        lambda field: None if field is None
                        else state["focused_field"] == field)

    def focus_field(field):
        state["set"].append(field)
        if state["focus_ok"]:
            state["focused_field"] = field
        return state["focus_ok"]

    monkeypatch.setattr(system_win, "_focus_field", focus_field)

    from whisper_flow import uia_win
    monkeypatch.setattr(uia_win, "focused_field",
                        lambda timeout=1.5: state["focused_field"])
    monkeypatch.setattr(uia_win, "focus",
                        lambda field, timeout=1.5: state["returned"].append(field) or True)
    monkeypatch.setattr(uia_win, "release", lambda field: None)

    def typed_where(text):
        locked["typed"].append((text, locked["foreground"], state["focused_field"]))
        return True

    monkeypatch.setattr(system_win, "type_text", typed_where)
    return state


def test_a_target_is_still_the_window_and_control_pair(system_win):
    target = system_win.Target(100, 200, field="anything")
    assert target == (100, 200)
    window, control = target
    assert (window, control, target.field) == (100, 200, "anything")


def test_another_box_in_the_same_browser_window_does_not_get_the_words(
        system_win, locked, fields):
    """The bug: one HWND for every tab and box, so the lock saw nothing move
    and typed into whichever box the user had clicked."""
    locked["foreground"] = 100
    fields["focused_field"] = "box-b"            # user clicked another box
    target = system_win.Target(100, 100, _Capture("box-a"))
    assert system_win.deliver_to_target("hi", target, hop=True) is True
    assert locked["typed"] == [("hi", 100, "box-a")]
    assert fields["returned"] == ["box-b"]       # and their box back after


def test_a_live_word_waits_rather_than_moving_the_focus_inside_the_window(
        system_win, locked, fields):
    locked["foreground"] = 100
    fields["focused_field"] = "box-b"
    target = system_win.Target(100, 100, _Capture("box-a"))
    assert system_win.deliver_to_target("hi", target, hop=False) is False
    assert locked["typed"] == [] and fields["set"] == []


def test_a_box_that_will_not_take_the_focus_back_is_not_typed_around(
        system_win, locked, fields):
    locked["foreground"] = 100
    fields["focused_field"] = "box-b"
    fields["focus_ok"] = False
    target = system_win.Target(100, 100, _Capture("box-a"))
    assert system_win.deliver_to_target("hi", target, hop=True) is False
    assert locked["typed"] == []


def test_the_box_still_focused_is_typed_into_as_normal(system_win, locked, fields):
    locked["foreground"] = 100
    target = system_win.Target(100, 100, _Capture("box-a"))
    assert system_win.deliver_to_target("hi", target, hop=False) is True
    assert locked["typed"] == [("hi", 100, "box-a")]
    assert fields["set"] == []


def test_a_hop_back_to_the_window_finds_the_box_it_started_in(
        system_win, locked, fields):
    """Raising the browser restores the box *it* last focused, which is the
    one the user clicked before leaving - not necessarily the starting one."""
    locked["foreground"] = 300
    fields["focused_field"] = "box-b"
    target = system_win.Target(100, 100, _Capture("box-a"))
    assert system_win.deliver_to_target("hi", target, hop=True) is True
    assert locked["typed"] == [("hi", 100, "box-a")]
    assert locked["focus_calls"] == [100, 300]


def test_a_hop_that_cannot_find_the_box_holds_and_still_hands_focus_back(
        system_win, locked, fields):
    locked["foreground"] = 300
    fields["focused_field"] = "box-b"
    fields["focus_ok"] = False
    target = system_win.Target(100, 100, _Capture("box-a"))
    assert system_win.deliver_to_target("hi", target, hop=True) is False
    assert locked["typed"] == []
    assert locked["focus_calls"] == [100, 300]


def test_when_automation_cannot_tell_delivery_is_as_before(system_win, locked, fields):
    locked["foreground"] = 100
    target = system_win.Target(100, 100, _Capture(None))
    assert system_win.deliver_to_target("hi", target) is True
    assert len(locked["typed"]) == 1


@pytest.mark.parametrize("what", ["start menu", "pill"])
def test_the_start_menu_or_the_pill_in_front_is_not_the_user_leaving(
        system_win, locked, monkeypatch, what):
    """Locked, a Start menu opened by the Win-key chord held every live word
    and left the transcript on the clipboard; unlocked, the same dictation
    closed the menu and typed. Now both type."""
    locked["foreground"] = 900
    dismissed = []
    monkeypatch.setattr(system_win, "_passing_foreground", lambda hwnd: hwnd == 900)
    monkeypatch.setattr(system_win, "start_menu_in_front",
                        lambda: what == "start menu" and locked["foreground"] == 900)
    monkeypatch.setattr(system_win, "dismiss_start_menu",
                        lambda: dismissed.append(True) or True)
    assert system_win.deliver_to_target("hi", (100, 100), hop=False) is True
    assert locked["typed"] == [("hi", 100)]
    assert locked["focus_calls"] == [100]             # not handed back to it
    assert bool(dismissed) == (what == "start menu")


def test_only_the_shell_and_our_pill_are_passing(system_win, monkeypatch):
    monkeypatch.setattr(system_win, "window_process_name",
                        lambda h: {1: "startmenuexperiencehost.exe",
                                   2: "searchhost.exe"}.get(h, "chrome.exe"))
    monkeypatch.setattr(system_win, "window_title",
                        lambda h: "whisper-flow-hud" if h == 3 else "Inbox")
    assert [system_win._passing_foreground(h) for h in (0, 1, 2, 3, 4)] == [
        False, True, True, True, False]


def test_a_new_dictation_lets_go_of_the_last_field(system_win):
    capture = _Capture("box-a")
    system_win.release_target(system_win.Target(1, 1, capture))
    assert capture.released
    system_win.release_target((1, 1))                # a plain pair: nothing


def test_our_own_pill_and_the_shell_are_never_the_users_field(system_win, monkeypatch):
    import os
    import sys as _sys

    own = os.path.basename(_sys.executable).lower()
    names = {1: "chrome.exe", 2: "startmenuexperiencehost.exe", 3: own}
    monkeypatch.setattr(system_win, "process_name", lambda pid: names.get(pid, ""))
    assert system_win._not_the_users_field(1) is False
    assert system_win._not_the_users_field(2) is True
    assert system_win._not_the_users_field(3) is True
    assert system_win._not_the_users_field(os.getpid()) is True
    assert system_win._not_the_users_field(0) is True

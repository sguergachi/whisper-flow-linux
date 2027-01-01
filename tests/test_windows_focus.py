"""The transcript has to land in the window it was dictated into.

save_active_window() had one implementation, kdotool's, and kdotool does not
exist on Windows - so `_saved_window` was None on every Windows recording and
the text went to whatever had focus at the moment it was typed. That is fine
while the words keep up with the speaking and quite wrong for the tail, which
is typed whenever the closing transcription finishes: on a machine where that
took twenty seconds, the utterance arrived in whichever field had been clicked
into since.

These run anywhere: IS_WINDOWS and the system_win module are both patched, so
nothing here touches Win32.
"""

import pytest

from whisper_flow import system as system_module


class _FakeWin:
    """Stands in for system_win, recording what the focus path did."""

    def __init__(self, foreground=100):
        self.foreground = foreground
        self.focused = []
        self.typed = []
        self.centers = {}
        self.asked_center = []
        # What the Start menu does when asked to close: False is "it was not
        # there", which is the ordinary case.
        self.start_menu = False
        self.dismissals = 0

    def foreground_window(self):
        return self.foreground

    def describe_foreground(self):
        return f"hwnd {self.foreground}"

    def focus_window(self, hwnd):
        self.focused.append(hwnd)
        self.foreground = hwnd
        return True

    def dismiss_start_menu(self):
        self.dismissals += 1
        if not self.start_menu:
            return False
        self.start_menu = False
        return True

    def type_text(self, text):
        self.typed.append((text, self.foreground))
        return True

    def copy_to_clipboard(self, text):
        return True

    def window_center(self, hwnd):
        self.asked_center.append(hwnd)
        return self.centers.get(hwnd)


@pytest.fixture
def windows_manager(monkeypatch, mock_config):
    """A SystemManager that believes it is on Windows."""
    monkeypatch.setattr(system_module, "IS_WINDOWS", True)
    fake = _FakeWin()
    monkeypatch.setattr(system_module, "system_win", fake, raising=False)
    return system_module.SystemManager(mock_config), fake


def test_windows_remembers_the_window_the_dictation_started_in(windows_manager):
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()
    assert manager._saved_window == 4321


def test_the_transcript_goes_back_to_the_window_it_was_dictated_into(
        windows_manager):
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()

    fake.foreground = 9999              # the user clicked elsewhere meanwhile
    assert manager.type_text("hello there") is True
    assert fake.focused == [4321]
    assert fake.typed == [("hello there", 4321)]


def test_a_paste_also_goes_back_to_the_right_window(windows_manager):
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()

    fake.foreground = 9999
    assert manager.paste_text("hello there") is True
    assert fake.typed == [("hello there", 4321)]


def test_focus_is_left_alone_while_it_is_already_right(windows_manager):
    """This runs between the words of a live dictation, so the ordinary case
    must not touch the foreground window at all."""
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()

    manager.type_text("one")
    manager.type_text("two")
    assert fake.focused == []
    assert [text for text, _ in fake.typed] == ["one", "two"]


def test_nothing_saved_means_nothing_is_yanked(windows_manager):
    """A recording that started with no foreground window at all."""
    manager, fake = windows_manager
    fake.foreground = 0
    manager.save_active_window()
    assert manager._saved_window is None

    fake.foreground = 9999
    manager.type_text("hello")
    assert fake.focused == []


def test_a_window_that_will_not_come_back_does_not_stop_the_typing(
        windows_manager, monkeypatch):
    """Half a transcript somewhere is better than none anywhere."""
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()
    fake.foreground = 9999
    monkeypatch.setattr(fake, "focus_window", lambda hwnd: False)

    assert manager.type_text("hello") is True
    assert fake.typed == [("hello", 9999)]


# ------------------------------------------------------- the Start menu
def test_the_start_menu_is_closed_rather_than_dictated_into(windows_manager,
                                                            monkeypatch):
    """It holds the foreground, so the whole dictation had nowhere to go.

    A stray Windows-key release opens Start mid-recording, and Start does not
    give the foreground back for the asking: every live pass found it there,
    held its words, and the user went on talking into a menu. Closing it is
    one keystroke and the dictation carries on where it began.
    """
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()

    fake.foreground = 9999
    fake.start_menu = True
    def refuse_until_closed(hwnd):
        if fake.start_menu:
            return False
        fake.focused.append(hwnd)
        fake.foreground = hwnd
        return True
    monkeypatch.setattr(fake, "focus_window", refuse_until_closed)

    assert manager.type_text("hello", only_where_it_started=True) is True
    assert fake.typed == [("hello", 4321)], (
        "the words belong in the window the dictation started in")


def test_the_start_menu_is_only_asked_about_when_focus_is_refused(
        windows_manager):
    """This runs between the words of a live dictation; the ordinary pass
    must not go poking at the shell."""
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()

    manager.type_text("one")
    manager.type_text("two")
    assert fake.dismissals == 0


def test_something_else_in_front_is_still_reported_rather_than_escaped(
        windows_manager, monkeypatch):
    """A window that refuses for its own reasons is not the Start menu, and
    the live pass must still hold its words back."""
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()
    fake.foreground = 9999
    monkeypatch.setattr(fake, "focus_window", lambda hwnd: False)

    assert manager.type_text("hello", only_where_it_started=True) is False
    assert fake.dismissals == 1, "it never even looked"
    assert fake.typed == []


def test_the_modifiers_we_hold_are_released_through_the_manager(
        windows_manager, monkeypatch):
    """The daemon reaches system_win through here, so the chain must connect."""
    manager, fake = windows_manager
    called = []
    monkeypatch.setattr(fake, "release_injected_modifiers",
                        lambda: called.append(True), raising=False)
    manager.release_stuck_modifiers()
    assert called == [True]


# ------------------------------------------ which screen the pill appears on
def test_the_overlay_is_told_where_the_dictation_is_happening(windows_manager):
    """This answered None on Windows, and the pill went to the wrong screen.

    The only implementation was kdotool's, which does not exist here, so the
    overlay was handed nothing to place itself by - and with nothing to go
    on it takes the first monitor GDK lists and stays there for the session.
    On one screen that is invisibly correct; on two it is the other one.
    """
    manager, fake = windows_manager
    fake.foreground = 4321
    fake.centers = {4321: (2800, 700)}
    manager.save_active_window()

    fake.foreground = 9999          # the user clicked elsewhere meanwhile
    assert manager.active_window_center() == (2800, 700)
    assert fake.asked_center == [4321], (
        "the pill belongs on the screen the dictation started on, not "
        "wherever the pointer wandered to during it")


def test_the_screen_is_chosen_afresh_when_nothing_was_saved(windows_manager):
    """A recording with no saved window still gets a screen, not the first."""
    manager, fake = windows_manager
    fake.foreground = 777
    fake.centers = {777: (100, 200)}

    assert manager.active_window_center() == (100, 200)


def test_no_window_means_no_placement_hint(windows_manager):
    """None, not a guess: the overlay falls back on its own from there."""
    manager, fake = windows_manager
    fake.foreground = 0
    assert manager.active_window_center() is None


def test_releasing_modifiers_off_windows_does_nothing(monkeypatch, mock_config):
    monkeypatch.setattr(system_module, "IS_WINDOWS", False)
    manager = system_module.SystemManager(mock_config)
    manager.release_stuck_modifiers()        # must not raise or reach Win32


def test_a_failure_to_release_is_not_allowed_to_escape(
        windows_manager, monkeypatch):
    """This runs in the recording thread's cleanup; raising there would lose
    the release of the processing lock behind it."""
    manager, fake = windows_manager

    def explode():
        raise OSError("user32 went away")

    monkeypatch.setattr(fake, "release_injected_modifiers", explode,
                        raising=False)
    manager.release_stuck_modifiers()


def test_a_live_pass_will_not_type_into_the_wrong_window(windows_manager,
                                                         monkeypatch):
    """The closing transcript takes what it can get; a live pass does not.

    Live words get another chance on every pass and again at the end, so
    typing them wherever focus happens to be scatters one dictation across
    two windows - which is how the tail of a sentence ended up in the Start
    menu's search box while the rest was in the editor.
    """
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()
    fake.foreground = 9999
    monkeypatch.setattr(fake, "focus_window", lambda hwnd: False)

    assert manager.type_text("hello", only_where_it_started=True) is False
    assert fake.typed == [], "it typed into the window it could not reach"


def test_the_closing_tail_goes_into_the_focused_field_if_the_starting_window_is_gone(
        windows_manager, monkeypatch):
    """A live pass holds its words for another try; the closing tail is the
    last chance and belongs in the field the user has focused now, not on the
    clipboard."""
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()
    fake.foreground = 9999
    monkeypatch.setattr(fake, "focus_window", lambda hwnd: False)

    assert manager.type_text("the rest", only_where_it_started=True,
                             final=True) is True
    assert fake.typed == [("the rest", 9999)]


# ================================================================ locking on
class _LockFake(_FakeWin):
    """system_win with the delivery calls the locked mode uses."""

    def __init__(self, foreground=100):
        super().__init__(foreground)
        self.captured = None
        self.delivered = []
        self.deliver_result = True

    def capture_target(self):
        return self.captured

    def deliver_to_target(self, text, target, hop=True):
        self.delivered.append((text, target, hop))
        return self.deliver_result


@pytest.fixture
def locked_manager(monkeypatch, mock_config):
    monkeypatch.setattr(system_module, "IS_WINDOWS", True)
    fake = _LockFake()
    monkeypatch.setattr(system_module, "system_win", fake, raising=False)
    mock_config.lock_on_target = True
    return system_module.SystemManager(mock_config), fake


def test_locking_on_remembers_the_field_not_just_the_window(locked_manager):
    manager, fake = locked_manager
    fake.foreground = 4321
    fake.captured = (4321, 777)
    manager.save_active_window()
    assert manager._locked_target == (4321, 777)


def test_without_the_option_no_field_is_tracked(monkeypatch, mock_config):
    monkeypatch.setattr(system_module, "IS_WINDOWS", True)
    fake = _LockFake()
    fake.captured = (4321, 777)
    monkeypatch.setattr(system_module, "system_win", fake, raising=False)
    mock_config.lock_on_target = False
    manager = system_module.SystemManager(mock_config)
    manager.save_active_window()
    assert manager._locked_target is None


def test_a_config_that_is_not_real_never_locks_on(monkeypatch):
    """A stand-in config answers every attribute with something truthy."""
    from unittest.mock import Mock

    monkeypatch.setattr(system_module, "IS_WINDOWS", True)
    monkeypatch.setattr(system_module, "system_win", _LockFake(), raising=False)
    assert system_module.SystemManager(Mock())._lock_on() is False


def test_live_words_are_delivered_to_the_locked_field_without_a_hop(
        locked_manager):
    manager, fake = locked_manager
    fake.captured = (4321, 777)
    manager.save_active_window()
    fake.foreground = 9999               # the user clicked elsewhere
    assert manager.type_text("hello", only_where_it_started=True) is True
    assert fake.delivered == [("hello", (4321, 777), False)]
    assert fake.focused == []            # focus was not dragged back


def test_a_live_word_that_cannot_be_delivered_is_held_not_typed_elsewhere(
        locked_manager):
    """Refused, so the live transcriber offers it again on the next pass."""
    manager, fake = locked_manager
    fake.captured = (4321, 777)
    manager.save_active_window()
    fake.deliver_result = False
    assert manager.type_text("hello", only_where_it_started=True) is False
    assert fake.typed == []


def test_the_closing_tail_may_hop_to_the_field_once(locked_manager):
    manager, fake = locked_manager
    fake.captured = (4321, 777)
    manager.save_active_window()
    manager.type_text("and the rest", only_where_it_started=True, final=True)
    assert fake.delivered[-1] == ("and the rest", (4321, 777), True)


def test_a_locked_paste_goes_to_the_field_with_a_hop(locked_manager):
    manager, fake = locked_manager
    fake.captured = (4321, 777)
    manager.save_active_window()
    fake.foreground = 9999
    assert manager.paste_text("the whole thing") is True
    assert fake.delivered == [("the whole thing", (4321, 777), True)]


def test_a_locked_paste_that_cannot_reach_the_field_is_not_typed_elsewhere(
        locked_manager, monkeypatch):
    """What Windows did: the field's window would not come back, and the
    whole transcript was typed into the window the user had moved to."""
    manager, fake = locked_manager
    fake.captured = (4321, 777)
    manager.save_active_window()
    fake.foreground = 9999
    fake.deliver_result = False
    copied = []
    monkeypatch.setattr(fake, "copy_to_clipboard",
                        lambda text: copied.append(text) or True)
    assert manager.paste_text("the whole thing") is False
    assert fake.typed == [] and fake.focused == []
    assert copied == ["the whole thing"]


def test_without_the_option_typing_is_as_it_was(windows_manager):
    manager, fake = windows_manager
    fake.foreground = 4321
    manager.save_active_window()
    fake.foreground = 9999
    manager.type_text("hello")
    assert fake.focused == [4321]        # the old behaviour: drag focus back

"""A shortcut of modifiers alone fires on a tap of them, never on a chord.

"It won't let me use Win as a hotkey. It keeps saying you need a key beyond
the modifiers." Firing as Win goes down would fire on Win+E, Win+D, Win+Tab,
so it was refused; firing on a tap - down, up, nothing between - is what the
Start menu itself answers to.
"""

from whisper_flow.hotkey_tap import TAP_MAX_SECONDS, LoneTap, is_tap_chord

WIN, ALT, CTRL, E = "win", "alt", "ctrl", "e"


def _play(tap, steps):
    """Feed (seconds, keys held) in order; the seconds at which it fired."""
    return [t for t, down in steps if tap.feed(set(down), t)]


def test_a_tap_fires_on_the_release():
    tap = LoneTap({WIN})
    assert _play(tap, [(0.0, {WIN}), (0.1, set())]) == [0.1]


def test_win_e_is_a_chord_not_a_tap():
    tap = LoneTap({WIN})
    assert _play(tap, [(0.0, {WIN}), (0.05, {WIN, E}), (0.1, {WIN}),
                       (0.15, set())]) == []
    # And the next real tap still works.
    assert _play(tap, [(1.0, {WIN}), (1.1, set())]) == [1.1]


def test_a_shortcut_inside_a_bigger_chord_is_not_a_tap():
    """Win+Alt is push-to-talk: pressing it must not also tap Win."""
    tap = LoneTap({WIN})
    assert _play(tap, [(0.0, {WIN}), (0.1, {WIN, ALT}), (0.2, {WIN}),
                       (0.3, set())]) == []


def test_a_hold_that_began_with_another_key_down_is_not_a_tap():
    tap = LoneTap({WIN})
    assert _play(tap, [(0.0, {E}), (0.1, {E, WIN}), (0.2, {WIN}),
                       (0.3, set())]) == []


def test_a_long_hold_is_not_a_tap():
    tap = LoneTap({WIN})
    assert _play(tap, [(0.0, {WIN}),
                       (TAP_MAX_SECONDS + 0.2, set())]) == []


def test_two_modifiers_tap_together_in_any_order():
    tap = LoneTap({CTRL, ALT})
    assert _play(tap, [(0.0, {CTRL}), (0.05, {CTRL, ALT}), (0.1, {ALT}),
                       (0.15, set())]) == [0.15]
    # Only one of the two is not the shortcut.
    assert _play(tap, [(1.0, {CTRL}), (1.1, set())]) == []


def test_a_click_in_the_hold_spoils_it():
    tap = LoneTap({WIN})
    tap.feed({WIN}, 0.0)
    assert tap.armed
    tap.spoil()
    assert tap.feed(set(), 0.1) is False


def test_which_shortcuts_are_taps():
    mods = {"ctrl", "cmd", "alt", "shift"}
    assert is_tap_chord({"cmd"}, mods)
    assert is_tap_chord({"ctrl", "shift"}, mods)
    assert not is_tap_chord({"ctrl", "cmd", "alt"}, mods)  # fires going down
    assert not is_tap_chord({"ctrl", "space"}, mods)
    assert not is_tap_chord(set(), mods)

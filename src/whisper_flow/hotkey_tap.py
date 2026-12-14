"""A shortcut of modifier keys alone, tapped: pressed and let go with nothing
else in between.

A single-press shortcut fires as its keys go down. Made of modifiers alone,
that is every shortcut that holds them: Win alone would start a dictation on
Win+E, Win+D, Win+Tab. So it used to be refused outright ("needs a key
beyond the modifiers"), and Win - the one key every Windows keyboard has
spare - could not be the dictation key.

A tap is what the Start menu itself answers to: the keys go down, come back
up, and nothing else was pressed meanwhile. It fires on the release, so
Win+E is still Win+E, and a hold that turns out to be the start of a chord
never fires at all.
"""

from __future__ import annotations

# Longer than this is not a tap: a hand resting on the key, or the start of
# a chord abandoned. Windows opens Start after any length of hold; a
# dictation should take a deliberate press.
TAP_MAX_SECONDS = 1.0

_IDLE, _ARMED, _SPOILT = range(3)


class LoneTap:
    """Watches the keys held, and says when they make a tap of `keys`.

    Fed the whole set of keys down after every change - every key, not only
    the shortcut's own, or a Win+E could not be told from a Win. The hold has
    to begin from nothing held, stay within `keys`, reach all of them, and
    end within TAP_MAX_SECONDS.
    """

    def __init__(self, keys):
        self.keys = frozenset(keys)
        self._state = _IDLE
        self._since = 0.0
        self._complete = False

    @property
    def armed(self) -> bool:
        """Inside a hold that may still turn out to be a tap."""
        return self._state == _ARMED

    def feed(self, down, now: float) -> bool:
        """The keys held now. True exactly when this release ends a tap."""
        down = frozenset(down)
        if self._state == _IDLE:
            if not down:
                return False
            if down <= self.keys:
                self._state = _ARMED
                self._since = now
                self._complete = down == self.keys
            else:
                # The hold began with something else down: a chord, or the
                # shortcut pressed while another key was still held.
                self._state = _SPOILT
            return False
        if self._state == _SPOILT:
            if not down:
                self._state = _IDLE
            return False
        # Armed.
        if down - self.keys:
            self._state = _SPOILT
            return False
        if down:
            self._complete = self._complete or down == self.keys
            return False
        self._state = _IDLE
        return self._complete and now - self._since <= TAP_MAX_SECONDS

    def spoil(self) -> None:
        """Something other than a key - a click - happened in the hold."""
        if self._state == _ARMED:
            self._state = _SPOILT


def is_tap_chord(keys, modifiers) -> bool:
    """Whether a single-press shortcut of these keys is a tap: one or two
    modifiers and nothing else. Three modifiers held together are
    distinctive enough to fire as they go down, as Ctrl+Super+Alt does."""
    keys = set(keys)
    return 0 < len(keys) <= 2 and keys <= set(modifiers)

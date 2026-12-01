"""Put text into a field that does not have focus, through AT-SPI.

A Wayland client cannot press keys into a window that is not in front, and
nothing may switch windows behind the user's back, so locking on to the first
field used to mean dragging focus there and back. The accessibility bus has no
such limit: a toolkit that exposes a text field over AT-SPI lets any client
insert text into it, focused or not. That is what Orca and on-screen keyboards
rely on, and it works the same on every compositor.

`FieldLock` finds the focused editable field once, when the dictation starts
(off the key-press path - walking an application's tree takes a while), then
inserts at the point the words have reached so far.

Apps that do not expose their fields - Chromium and Electron do so only with
accessibility switched on - simply yield no lock, and the caller falls back.

Plain Python on purpose: everything about the bus sits behind `_load_atspi`,
so tests can stand in for it.
"""

from __future__ import annotations

import threading
import time

from .logging import log

# A tree walk gives up after this many nodes or seconds. Toolkits with huge
# trees (a browser's page) must not hold up a dictation that has nothing to do
# with them.
MAX_NODES = 6000
MAX_SECONDS = 1.0
CAPTURE_WAIT_S = 2.0


def _load_atspi():
    """The Atspi module, or None when this machine cannot reach the bus."""
    try:
        import gi
        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
        Atspi.init()
        return Atspi
    except Exception:
        return None


def _has(state_set, state) -> bool:
    try:
        return bool(state_set.contains(state))
    except Exception:
        return False


class FieldLock:
    """The editable field focused when a dictation began."""

    def __init__(self, loader=_load_atspi):
        self._load = loader
        self._atspi = None
        self._field = None
        self._offset = 0
        self._done = threading.Event()
        self._done.set()
        self._lock = threading.Lock()

    # -- capture --------------------------------------------------------

    def start(self) -> None:
        """Begin looking for the focused field. Returns at once."""
        self._field = None
        self._done = threading.Event()
        threading.Thread(target=self._capture, args=(self._done,),
                         daemon=True, name="whisper-flow-atspi-capture").start()

    def _capture(self, done: threading.Event) -> None:
        try:
            self._atspi = self._atspi or self._load()
            if self._atspi is None:
                return
            found = self._find_focused_field()
            if found is None:
                log("[LOCK] no accessible text field has focus; the first "
                    "field cannot be locked on to")
                return
            field, offset = found
            with self._lock:
                if self._done is done:      # not superseded by a newer start()
                    self._field, self._offset = field, offset
            log("[LOCK] locked on to the focused text field")
        except Exception as exc:
            log(f"[LOCK] could not look for the focused field: {exc}")
        finally:
            done.set()

    def _find_focused_field(self):
        atspi = self._atspi
        deadline = time.monotonic() + MAX_SECONDS
        budget = [MAX_NODES]
        desktop = atspi.get_desktop(0)
        windows = []
        for i in range(desktop.get_child_count()):
            app = desktop.get_child_at_index(i)
            if app is None:
                continue
            for j in range(app.get_child_count()):
                window = app.get_child_at_index(j)
                if window is not None:
                    windows.append(window)
        # The active window first: that is where the focus is.
        active = [w for w in windows
                  if _has(w.get_state_set(), atspi.StateType.ACTIVE)]
        for window in active or windows:
            hit = self._walk(window, deadline, budget)
            if hit is not None:
                return hit
        return None

    def _walk(self, node, deadline, budget):
        atspi = self._atspi
        stack = [node]
        while stack and budget[0] > 0 and time.monotonic() < deadline:
            current = stack.pop()
            budget[0] -= 1
            try:
                states = current.get_state_set()
                if (_has(states, atspi.StateType.FOCUSED)
                        and current.get_editable_text_iface() is not None):
                    return current, self._caret(current)
                if _has(states, atspi.StateType.DEFUNCT):
                    continue
                count = current.get_child_count()
                for index in range(count - 1, -1, -1):
                    child = current.get_child_at_index(index)
                    if child is not None:
                        stack.append(child)
            except Exception:
                continue
        return None

    def _caret(self, field) -> int:
        try:
            return max(0, int(field.get_text_iface().get_caret_offset()))
        except Exception:
            return 0

    # -- delivery -------------------------------------------------------

    def locked(self, wait: float = CAPTURE_WAIT_S) -> bool:
        """Whether a field was found. Waits for the search to finish."""
        self._done.wait(wait)
        with self._lock:
            return self._field is not None

    def has_focus(self) -> bool:
        """True when the locked field is the one with focus right now."""
        with self._lock:
            field = self._field
        if field is None:
            return False
        try:
            return _has(field.get_state_set(), self._atspi.StateType.FOCUSED)
        except Exception:
            return False

    def insert(self, text: str) -> bool:
        """Insert `text` after the words delivered so far. False if it cannot."""
        if not text or not self.locked():
            return False
        with self._lock:
            field = self._field
            offset = self._offset
        try:
            if _has(field.get_state_set(), self._atspi.StateType.DEFUNCT):
                return False
            editable = field.get_editable_text_iface()
            count = field.get_text_iface().get_character_count()
            offset = min(offset, count)
            # The length is in bytes of the UTF-8 text, not characters.
            if not editable.insert_text(offset, text, len(text.encode("utf-8"))):
                return False
            offset += len(text)
            try:
                # Leave the caret after the words for whoever comes back.
                field.get_text_iface().set_caret_offset(offset)
            except Exception:
                pass
        except Exception as exc:
            log(f"[LOCK] could not insert into the locked field: {exc}")
            return False
        with self._lock:
            if self._field is field:
                self._offset = offset
        return True

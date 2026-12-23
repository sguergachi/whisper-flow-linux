"""The screens there are right now, asked of Windows every time.

GDK keeps a copy of each monitor and refreshes it in pieces when the
displays change - geometry first, scale after - telling its listeners
between the pieces. A position worked out there mixed one screen's numbers
with another's. Nothing here is remembered except a screen's name and its
last known answer, for the moment it is gone; everything is in physical
pixels, which is what SetWindowPos takes.

Imported by the overlay by path, so nothing from the package.
"""

import ctypes
from ctypes import wintypes
from types import SimpleNamespace

MONITOR_DEFAULTTONEAREST = 2
MONITORINFOF_PRIMARY = 1


class MONITORINFOEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
                ("szDevice", ctypes.c_wchar * 32)]


def snapshot() -> list:
    """Every screen: name, bounds, work, scale, primary. Empty if unknown."""
    try:
        user32 = ctypes.WinDLL("user32")
        shcore = ctypes.WinDLL("shcore")
        shcore.GetDpiForMonitor.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.c_void_p)
        def each(handle, _dc, _rect, _data):
            info = MONITORINFOEXW()
            info.cbSize = ctypes.sizeof(info)
            if not user32.GetMonitorInfoW(handle, ctypes.byref(info)):
                return True             # went while we were counting
            x, y = ctypes.c_uint(96), ctypes.c_uint(96)
            shcore.GetDpiForMonitor(handle, 0, ctypes.byref(x),
                                    ctypes.byref(y))
            m, w = info.rcMonitor, info.rcWork
            if m.right > m.left and m.bottom > m.top:
                found.append(SimpleNamespace(
                    name=info.szDevice,
                    bounds=(m.left, m.top, m.right, m.bottom),
                    work=(w.left, w.top, w.right, w.bottom),
                    scale=(x.value or 96) / 96.0,
                    primary=bool(info.dwFlags & MONITORINFOF_PRIMARY)))
            return True

        user32.EnumDisplayMonitors.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p]
        user32.EnumDisplayMonitors(
            None, None, ctypes.cast(each, ctypes.c_void_p), None)
        return found
    except Exception as e:
        print(f"[HUD] could not list the screens: {e}", flush=True)
        return []


def _distance(bounds, x, y):
    left, top, right, bottom = bounds
    dx = max(left - x, 0, x - (right - 1))
    dy = max(top - y, 0, y - (bottom - 1))
    return dx * dx + dy * dy


def choose(screens, point=None):
    """The screen holding `point`, or the nearest; with none, the primary."""
    if not screens:
        return None
    if point is not None:
        return min(screens, key=lambda s: _distance(s.bounds, *point))
    return next((s for s in screens if s.primary), screens[0])


class Screen:
    """One screen, by name, answering like a GdkMonitor but always live."""

    def __init__(self, info):
        self.name = info.name
        self._last = info

    def now(self):
        for info in snapshot():
            if info.name == self.name:
                self._last = info
                break
        return self._last

    def is_there(self) -> bool:
        """True, too, when Windows cannot say: no reason to move."""
        screens = snapshot()
        return not screens or any(s.name == self.name for s in screens)

    # What the overlay asks of a GdkMonitor, in logical units.
    def get_geometry(self):
        info = self.now()
        left, top, right, bottom = info.bounds
        return SimpleNamespace(x=round(left / info.scale),
                               y=round(top / info.scale),
                               width=round((right - left) / info.scale),
                               height=round((bottom - top) / info.scale))

    def get_scale(self) -> float:
        return self.now().scale

    def get_connector(self):
        # GDK has no name for a Windows monitor either; positions people
        # have dragged the pill to are saved under that absence.
        return None

    def insets(self):
        """What the taskbar takes: left, top, right, bottom, logical."""
        info = self.now()
        (ml, mt, mr, mb), (wl, wt, wr, wb) = info.bounds, info.work
        return tuple(max(0, round(v / info.scale))
                     for v in (wl - ml, wt - mt, mr - wr, mb - wb))

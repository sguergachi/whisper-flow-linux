"""The field a dictation started in, as UI Automation knows it.

"Lock to starting field" knew the starting *window*, and, for a native
edit box, its HWND. A browser, an Electron app (Slack, VS Code, Discord,
Teams) or any modern UI is one HWND for the whole window: every tab, every
text box. So a dictation started in one tab or one box and finished after
the user clicked another typed into the other one - the lock never saw
focus move, because to Windows it had not.

UI Automation sees inside those windows: its focused element is the text
box itself, in Chrome, Edge, Firefox, Electron, WinUI, WPF and Win32 alike.
So the field is remembered as a UIA element when the dictation starts, and
before any words are typed the element with the focus is compared with it
(CompareElements, by runtime id). When they differ the field is given the
focus back (IUIAutomationElement::SetFocus), the comparison is made again,
and only then are the words typed - or, if the field cannot be reached, not
typed anywhere.

Raw COM through ctypes, like the rest of the Windows code. Every call runs
on one worker thread in the multithreaded apartment, with a deadline: a
UIA call goes into the other app's process, and a hung app must cost a
dictation a moment, not its words. IUIAutomation2's connection and
transaction timeouts bound the call on UIA's side as well.
"""

from __future__ import annotations

import ctypes
import queue
import threading

from .logging import log

CLSID_CUIAUTOMATION8 = "{E22AD333-B25F-460C-83D0-0581107395C9}"
CLSID_CUIAUTOMATION = "{FF48DBA4-60EF-4201-AA87-54103EEF594E}"
IID_IUIAUTOMATION2 = "{34723AFF-0C9D-49D0-9896-7AB52DF8CD8A}"
IID_IUIAUTOMATION = "{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}"

# IUIAutomation
COMPARE_ELEMENTS, GET_ROOT, FROM_HANDLE, GET_FOCUSED = 3, 5, 6, 8
PUT_CONNECTION_TIMEOUT, PUT_TRANSACTION_TIMEOUT = 61, 63      # IUIAutomation2
# IUIAutomationElement
SET_FOCUS, PROCESS_ID, CONTROL_TYPE, NAME, CLASS_NAME, NATIVE_HWND = (
    3, 20, 21, 23, 30, 36)

CALL_TIMEOUT_S = 1.5
UIA_TIMEOUT_MS = 1000
FOCUS_SETTLE_S = 0.3


class Field:
    """A UIA element, held (AddRef'd) until released on the worker."""

    def __init__(self, pointer: int, describe: str = "", pid: int = 0):
        self.pointer = pointer
        self.describe = describe
        self.pid = pid

    def __repr__(self):
        return f"Field({self.describe or hex(self.pointer)})"


class _Worker:
    """One MTA thread that owns the IUIAutomation object and makes every call."""

    def __init__(self):
        self.jobs = queue.Queue()
        self.automation = None
        self.error = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name="uia-worker")
        self.thread.start()

    def _run(self):
        try:
            ctypes.windll.ole32.CoInitializeEx(None, 0)
            self.automation = _create_automation()
        except Exception as e:
            self.error = e
        finally:
            self.ready.set()
        while True:
            job, box, done = self.jobs.get()
            try:
                box.append(("ok", job(self.automation)))
            except Exception as e:
                box.append(("error", e))
            done.set()

    def call(self, job, timeout: float = CALL_TIMEOUT_S):
        if not self.ready.wait(timeout):
            raise TimeoutError("UI Automation did not start")
        if self.automation is None:
            raise OSError(f"UI Automation unavailable: {self.error}")
        box, done = [], threading.Event()
        self.jobs.put((job, box, done))
        if not done.wait(timeout):
            raise TimeoutError("UI Automation call timed out")
        kind, value = box[0]
        if kind == "error":
            raise value
        return value


_worker = None
_worker_lock = threading.Lock()


def _get_worker() -> _Worker:
    global _worker
    with _worker_lock:
        if _worker is None:
            _worker = _Worker()
        return _worker


# --------------------------------------------------------------- COM glue
def _guid(text: str):
    g = (ctypes.c_byte * 16)()
    if ctypes.windll.ole32.CLSIDFromString(ctypes.c_wchar_p(text),
                                           ctypes.byref(g)):
        raise OSError(f"bad GUID {text}")
    return g


def _call(obj, index: int, argtypes, *args, what: str = ""):
    vtable = ctypes.cast(ctypes.c_void_p(obj),
                         ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
    hr = proto(vtable[index])(obj, *args)
    if hr < 0:
        raise OSError(f"{what or f'UIA method {index}'} failed: "
                      f"0x{hr & 0xFFFFFFFF:08X}")
    return hr


def _release(obj) -> None:
    if not obj:
        return
    try:
        vtable = ctypes.cast(ctypes.c_void_p(obj),
                             ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])(obj)
    except Exception:
        pass


def _create_automation() -> int:
    """CUIAutomation8 with UIA-side timeouts where Windows has it (8+)."""
    ole32 = ctypes.windll.ole32
    out = ctypes.c_void_p()
    hr = ole32.CoCreateInstance(ctypes.byref(_guid(CLSID_CUIAUTOMATION8)), None,
                                1, ctypes.byref(_guid(IID_IUIAUTOMATION2)),
                                ctypes.byref(out))        # CLSCTX_INPROC_SERVER
    if hr >= 0 and out.value:
        for index in (PUT_CONNECTION_TIMEOUT, PUT_TRANSACTION_TIMEOUT):
            try:
                _call(out.value, index, [ctypes.c_ulong], UIA_TIMEOUT_MS)
            except OSError:
                pass
        return out.value
    hr = ole32.CoCreateInstance(ctypes.byref(_guid(CLSID_CUIAUTOMATION)), None,
                                1, ctypes.byref(_guid(IID_IUIAUTOMATION)),
                                ctypes.byref(out))
    if hr < 0 or not out.value:
        raise OSError(f"CoCreateInstance(CUIAutomation) failed: "
                      f"0x{hr & 0xFFFFFFFF:08X}")
    return out.value


def _element_out(automation, index: int, *args, argtypes=()) -> int:
    out = ctypes.c_void_p()
    _call(automation, index, [*argtypes, ctypes.POINTER(ctypes.c_void_p)],
          *args, ctypes.byref(out))
    return out.value or 0


def _focused(automation) -> int:
    return _element_out(automation, GET_FOCUSED)


def _compare(automation, a: int, b: int) -> bool:
    same = ctypes.c_int()
    _call(automation, COMPARE_ELEMENTS,
          [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
          a, b, ctypes.byref(same), what="CompareElements")
    return bool(same.value)


def _int_property(element: int, index: int) -> int:
    value = ctypes.c_int()
    _call(element, index, [ctypes.POINTER(ctypes.c_int)], ctypes.byref(value))
    return value.value


def _bstr_property(element: int, index: int) -> str:
    value = ctypes.c_void_p()
    _call(element, index, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(value))
    if not value.value:
        return ""
    try:
        return ctypes.wstring_at(value.value)
    finally:
        ctypes.windll.oleaut32.SysFreeString(value)


def _describe(element: int) -> str:
    parts = []
    for label, getter in (("class", lambda: _bstr_property(element, CLASS_NAME)),
                          ("name", lambda: _bstr_property(element, NAME)[:40]),
                          ("type", lambda: _int_property(element, CONTROL_TYPE)),
                          ("pid", lambda: _int_property(element, PROCESS_ID))):
        try:
            parts.append(f"{label}={getter()!r}")
        except Exception:
            pass
    return " ".join(parts)


# -------------------------------------------------------------------- API
def focused_field(timeout: float = CALL_TIMEOUT_S) -> Field | None:
    """The element with the keyboard focus now, held; None when UIA cannot
    say. Never raises."""
    def job(automation):
        pointer = _focused(automation)
        if not pointer:
            return None
        try:
            pid = _int_property(pointer, PROCESS_ID)
        except Exception:
            pid = 0
        return Field(pointer, _describe(pointer), pid)
    try:
        return _get_worker().call(job, timeout)
    except Exception as e:
        log(f"[UIA] could not read the focused field: {e}")
        return None


def is_focused(field: Field | None, timeout: float = CALL_TIMEOUT_S):
    """True or False: whether `field` has the keyboard focus. None when it
    cannot be told - the caller decides as it did before UIA."""
    if field is None:
        return None

    def job(automation):
        current = _focused(automation)
        try:
            return bool(current) and _compare(automation, current, field.pointer)
        finally:
            _release(current)
    try:
        return _get_worker().call(job, timeout)
    except Exception as e:
        log(f"[UIA] could not compare the focused field: {e}")
        return None


def focus(field: Field | None, timeout: float = CALL_TIMEOUT_S) -> bool:
    """Give `field` the keyboard focus and confirm it took it. Never raises."""
    if field is None:
        return False

    def job(automation):
        import time

        try:
            _call(field.pointer, SET_FOCUS, [], what="SetFocus")
        except OSError as e:
            log(f"[UIA] the field refused the focus: {e}")
            return False
        deadline = time.monotonic() + FOCUS_SETTLE_S
        while True:
            current = _focused(automation)
            try:
                if current and _compare(automation, current, field.pointer):
                    return True
            finally:
                _release(current)
            if time.monotonic() > deadline:
                return False
            time.sleep(0.02)
    try:
        return bool(_get_worker().call(job, timeout + FOCUS_SETTLE_S))
    except Exception as e:
        log(f"[UIA] could not focus the field: {e}")
        return False


def release(field: Field | None) -> None:
    if field is None or not field.pointer:
        return
    pointer, field.pointer = field.pointer, 0
    try:
        # Queued, not waited for: this runs as the next dictation starts, and
        # the app that owns the field may be the one that has hung.
        _get_worker().jobs.put(
            (lambda automation: _release(pointer), [], threading.Event()))
    except Exception:
        pass


class FieldCapture:
    """The starting field, read on the worker while the dictation starts.

    Reading a browser's focused element can take tens of milliseconds the
    first time (the page builds its accessibility tree), which the hotkey
    must not wait for. The user cannot have clicked elsewhere in the few
    milliseconds this takes.
    """

    def __init__(self, reject=None):
        self._done = threading.Event()
        self._field = None
        self._reject = reject
        threading.Thread(target=self._read, daemon=True,
                         name="uia-capture").start()

    def _read(self):
        try:
            field = focused_field()
            if field is not None and self._reject is not None:
                try:
                    refused = self._reject(field.pid)
                except Exception:
                    refused = False
                if refused:
                    log(f"[UIA] the focus had moved to {field.describe} "
                        f"before it was read; not locking on to it")
                    release(field)
                    field = None
            self._field = field
            if field is not None:
                log(f"[UIA] locked on to {field.describe}")
        finally:
            self._done.set()

    def field(self, timeout: float = 1.0) -> Field | None:
        self._done.wait(timeout)
        return self._field

    def release(self) -> None:
        if self._done.wait(0) and self._field is not None:
            release(self._field)
            self._field = None

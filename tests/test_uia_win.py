"""The starting field as UI Automation sees it (uia_win).

The COM calls themselves only run on Windows; elsewhere what is checked is
that every entry point answers "cannot tell" instead of raising, because
delivery treats that answer as "do what was done before UIA".
"""

import ctypes
import sys
import time

import pytest

from whisper_flow import uia_win

on_windows = pytest.mark.skipif(sys.platform != "win32",
                                reason="Windows UI Automation")
off_windows = pytest.mark.skipif(sys.platform == "win32",
                                 reason="the fallback when UIA is missing")


@off_windows
def test_without_automation_every_answer_is_cannot_tell():
    assert uia_win.focused_field(timeout=2) is None
    assert uia_win.is_focused(uia_win.Field(1), timeout=2) is None
    assert uia_win.focus(uia_win.Field(1), timeout=2) is False
    assert uia_win.is_focused(None) is None
    assert uia_win.focus(None) is False
    uia_win.release(None)


@off_windows
def test_the_capture_does_not_hold_up_the_press():
    started = time.monotonic()
    capture = uia_win.FieldCapture()
    assert time.monotonic() - started < 0.2
    assert capture.field(timeout=2) is None
    capture.release()


def test_a_hung_call_costs_a_moment_not_the_dictation(monkeypatch):
    worker = uia_win._Worker.__new__(uia_win._Worker)
    import queue
    import threading
    worker.jobs = queue.Queue()                  # nobody takes the job
    worker.automation = object()
    worker.ready = threading.Event()
    worker.ready.set()
    with pytest.raises(TimeoutError):
        worker.call(lambda automation: None, timeout=0.05)


@on_windows
def test_the_real_automation_answers_through_the_vtable():
    """Root element compared with itself and with the desktop's handle, the
    UIA-side timeout read back, and a property read: each a different slot,
    so a wrong index shows up here rather than on a user's machine."""
    def job(automation):
        timeout = ctypes.c_ulong()
        uia_win._call(automation, uia_win.PUT_CONNECTION_TIMEOUT - 1,
                      [ctypes.POINTER(ctypes.c_ulong)], ctypes.byref(timeout))
        root = uia_win._element_out(automation, uia_win.GET_ROOT)
        desktop = uia_win._element_out(
            automation, uia_win.FROM_HANDLE,
            ctypes.windll.user32.GetDesktopWindow(), argtypes=[ctypes.c_void_p])
        try:
            return (timeout.value, uia_win._compare(automation, root, root),
                    uia_win._compare(automation, root, desktop),
                    uia_win._describe(root))
        finally:
            uia_win._release(root)
            uia_win._release(desktop)

    timeout, same, desktop_is_root, described = uia_win._get_worker().call(job, 10)
    assert timeout == uia_win.UIA_TIMEOUT_MS
    assert same and desktop_is_root
    assert "#32769" in described


@on_windows
def test_reading_the_focus_never_raises():
    field = uia_win.focused_field(timeout=10)
    if field is not None:
        assert uia_win.is_focused(field, timeout=10) in (True, False, None)
        uia_win.release(field)


def test_a_field_read_after_the_pill_took_the_focus_is_not_locked_on(monkeypatch):
    """The read is in the background; by the time it answers, our pill or
    the Start menu may have the focus. Locking on to that sent the words
    there."""
    released = []
    monkeypatch.setattr(uia_win, "focused_field",
                        lambda timeout=1.5: uia_win.Field(5, "pill", pid=42))
    monkeypatch.setattr(uia_win, "release", released.append)
    capture = uia_win.FieldCapture(reject=lambda pid: pid == 42)
    assert capture.field(timeout=2) is None
    assert released and released[0].describe == "pill"

    monkeypatch.setattr(uia_win, "focused_field",
                        lambda timeout=1.5: uia_win.Field(6, "box", pid=7))
    capture = uia_win.FieldCapture(reject=lambda pid: pid == 42)
    assert capture.field(timeout=2).describe == "box"

"""Paste text into an app, then give the user their clipboard back (Windows).

Why paste: SendInput types a chunk as one instant burst of keystrokes, which
no person can do. Editors that keep their text in application state and write
it back into the page (React-controlled inputs, Lexical, ProseMirror) can
lose characters to that: a write-back computed from an earlier keystroke
lands in the middle of the burst and wipes the letters typed since. Live
dictation into a chat box came out as "That's not cor that we  testi" for
"That's not correct, that we are testing". A paste is one insertion, which
those editors handle like any other.

When the clipboard comes back: the text is offered with delayed rendering, so
Windows asks this process for it (WM_RENDERFORMAT) at the moment the app
reads it. That moment is the paste landing. A fixed sleep would either put
the old clipboard back before a busy app read the text, pasting the user's
old clipboard into their document, or hold the clipboard far longer than
needed. The text is marked to stay out of clipboard history and cloud sync.

What is put back: every format that is plain memory, byte for byte. A
clipboard holding something that cannot be copied that way (a metafile,
owner-drawn data, something huge) is not touched at all: `paste` returns None
and the caller types instead, as it always did.

A paste nobody reads in time is withdrawn, not left lying on the clipboard.
Live typing offers words it could not deliver again on the next pass, so a
paste keystroke that reached a busy app late used to put them in twice.
Withdrawn, the text renders as nothing: a keystroke that arrives late pastes
nothing, and the words are owed exactly once.

Only the app being pasted into is given the text. A clipboard monitor - a
clipboard manager, remote-desktop sync, security software - reads the
clipboard the moment it changes, and that read used to count as the paste
landing: the clipboard went back while the real app had not read yet, and
the user's own clipboard was pasted into their document. Whoever has the
clipboard open when Windows asks for the text is checked against the
process the keystroke went to; anyone else is given nothing, and the text
stays waiting for the app.
"""

from __future__ import annotations

import ctypes
import threading

from .logging import log

CF_UNICODETEXT = 13
# Windows makes these from another format on request, so they come back on
# their own when the format they are made from is restored.
SYNTHESIZED = frozenset({
    2,      # CF_BITMAP, from CF_DIB
    9,      # CF_PALETTE, alongside a DIB
})
# Handles to GDI objects or owner-drawn data, not memory that can be copied.
UNCOPYABLE = frozenset({3, 14, 0x80, 0x82, 0x83, 0x8E})
PRIVATE_FORMATS = range(0x200, 0x400)   # CF_PRIVATEFIRST..CF_GDIOBJLAST
# OLE's pointers to the copying app's live data object. Copied back they would
# point at an object that is no longer on the clipboard; dropped, OLE reads the
# plain formats beside them like any other clipboard.
OLE_BOOKKEEPING = frozenset({"DataObject", "Ole Private Data"})

# More than this on the clipboard is left alone rather than copied around.
MAX_SAVED_BYTES = 32 * 1024 * 1024
# How long an app has to take the text after the paste keystroke.
READ_TIMEOUT_S = 2.0
# The clipboard is put back this long after the app last took the text. The
# next live chunk usually arrives within it, and then the clipboard is
# simply handed over again rather than restored and taken in between.
RESTORE_AFTER_S = 0.5
# After a paste nobody read, the user's clipboard waits this long instead:
# the keystroke may still be sitting in a busy app's input queue, and if it
# is read after the clipboard comes back it pastes the user's clipboard into
# their document. A later paste that is read proves the queue has moved past
# it (an app reads its input in order), and restores on the short delay.
RESTORE_AFTER_UNREAD_S = 5.0

WM_RENDERFORMAT = 0x0305
WM_RENDERALLFORMATS = 0x0306
WM_APP_TAKE = 0x8001
WM_APP_RESTORE = 0x8002
HWND_MESSAGE = -3
GMEM_MOVEABLE = 0x0002


def formats_to_save(formats: list[int],
                    names: dict[int, str] | None = None) -> list[int] | None:
    """Which clipboard formats to copy, or None if it cannot all come back."""
    names = names or {}
    keep = []
    for fmt in formats:
        if fmt in SYNTHESIZED or names.get(fmt) in OLE_BOOKKEEPING:
            continue
        if fmt in UNCOPYABLE or fmt in PRIVATE_FORMATS:
            return None
        keep.append(fmt)
    return keep


class _Win32:
    """The user32/kernel32 calls this needs, with their real signatures."""

    def __init__(self):
        from ctypes import wintypes as w

        u = ctypes.WinDLL("user32", use_last_error=True)
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        lresult = ctypes.c_ssize_t
        self.WNDPROC = ctypes.WINFUNCTYPE(lresult, w.HWND, w.UINT,
                                          w.WPARAM, w.LPARAM)

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [("style", w.UINT), ("lpfnWndProc", self.WNDPROC),
                        ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int),
                        ("hInstance", w.HINSTANCE), ("hIcon", w.HICON),
                        ("hCursor", w.HANDLE), ("hbrBackground", w.HBRUSH),
                        ("lpszMenuName", w.LPCWSTR),
                        ("lpszClassName", w.LPCWSTR)]

        self.WNDCLASSW = WNDCLASSW
        self.MSG = w.MSG

        def sig(fn, restype, *argtypes):
            fn.restype = restype
            fn.argtypes = list(argtypes)
            return fn

        self.DefWindowProcW = sig(u.DefWindowProcW, lresult, w.HWND, w.UINT,
                                  w.WPARAM, w.LPARAM)
        self.RegisterClassW = sig(u.RegisterClassW, w.ATOM,
                                  ctypes.POINTER(WNDCLASSW))
        self.CreateWindowExW = sig(
            u.CreateWindowExW, w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR,
            w.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
        self.GetMessageW = sig(u.GetMessageW, w.BOOL, ctypes.POINTER(w.MSG),
                               w.HWND, w.UINT, w.UINT)
        self.TranslateMessage = sig(u.TranslateMessage, w.BOOL,
                                    ctypes.POINTER(w.MSG))
        self.DispatchMessageW = sig(u.DispatchMessageW, lresult,
                                    ctypes.POINTER(w.MSG))
        self.SendMessageW = sig(u.SendMessageW, lresult, w.HWND, w.UINT,
                                w.WPARAM, w.LPARAM)
        self.GetModuleHandleW = sig(k.GetModuleHandleW, w.HMODULE, w.LPCWSTR)

        self.OpenClipboard = sig(u.OpenClipboard, w.BOOL, w.HWND)
        self.CloseClipboard = sig(u.CloseClipboard, w.BOOL)
        self.EmptyClipboard = sig(u.EmptyClipboard, w.BOOL)
        self.EnumClipboardFormats = sig(u.EnumClipboardFormats, w.UINT, w.UINT)
        self.GetClipboardData = sig(u.GetClipboardData, w.HANDLE, w.UINT)
        self.SetClipboardData = sig(u.SetClipboardData, w.HANDLE, w.UINT,
                                    w.HANDLE)
        self.GetClipboardOwner = sig(u.GetClipboardOwner, w.HWND)
        self.GetOpenClipboardWindow = sig(u.GetOpenClipboardWindow, w.HWND)
        self.GetWindowThreadProcessId = sig(
            u.GetWindowThreadProcessId, w.DWORD, w.HWND,
            ctypes.POINTER(w.DWORD))
        self.RegisterClipboardFormatW = sig(u.RegisterClipboardFormatW,
                                            w.UINT, w.LPCWSTR)
        self.GetClipboardFormatNameW = sig(u.GetClipboardFormatNameW,
                                           ctypes.c_int, w.UINT, w.LPWSTR,
                                           ctypes.c_int)

        self.GlobalAlloc = sig(k.GlobalAlloc, w.HGLOBAL, w.UINT,
                               ctypes.c_size_t)
        self.GlobalLock = sig(k.GlobalLock, w.LPVOID, w.HGLOBAL)
        self.GlobalUnlock = sig(k.GlobalUnlock, w.BOOL, w.HGLOBAL)
        self.GlobalSize = sig(k.GlobalSize, ctypes.c_size_t, w.HGLOBAL)
        self.GlobalFree = sig(k.GlobalFree, w.HGLOBAL, w.HGLOBAL)
        self.OpenProcess = sig(k.OpenProcess, w.HANDLE, w.DWORD, w.BOOL,
                               w.DWORD)
        self.CloseHandle = sig(k.CloseHandle, w.BOOL, w.HANDLE)
        self.QueryFullProcessImageNameW = sig(
            k.QueryFullProcessImageNameW, w.BOOL, w.HANDLE, w.DWORD,
            w.LPWSTR, ctypes.POINTER(w.DWORD))

    def to_global(self, data: bytes):
        handle = self.GlobalAlloc(GMEM_MOVEABLE, max(1, len(data)))
        if not handle:
            return None
        pointer = self.GlobalLock(handle)
        if not pointer:
            self.GlobalFree(handle)
            return None
        try:
            ctypes.memmove(pointer, data, len(data))
        finally:
            self.GlobalUnlock(handle)
        return handle

    def window_pid(self, hwnd) -> int:
        from ctypes import wintypes as w

        pid = w.DWORD()
        self.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def process_name(self, pid: int) -> str:
        """Lowercased executable name of `pid`, or "" if it cannot be read."""
        from ctypes import wintypes as w

        if not pid:
            return ""
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = self.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ""
        try:
            buffer = ctypes.create_unicode_buffer(260)
            size = w.DWORD(len(buffer))
            if not self.QueryFullProcessImageNameW(
                    handle, 0, buffer, ctypes.byref(size)):
                return ""
            return buffer.value.rsplit("\\", 1)[-1].lower()
        finally:
            self.CloseHandle(handle)

    def format_name(self, fmt: int) -> str:
        if fmt < 0xC000:                # only registered formats have names
            return ""
        buffer = ctypes.create_unicode_buffer(256)
        return buffer.value if self.GetClipboardFormatNameW(
            fmt, buffer, 256) else ""

    def from_global(self, handle) -> bytes | None:
        size = self.GlobalSize(handle)
        if not size:
            return None
        pointer = self.GlobalLock(handle)
        if not pointer:
            return None
        try:
            return ctypes.string_at(pointer, size)
        finally:
            self.GlobalUnlock(handle)


class Paster:
    """Owns a hidden window, so Windows can say when the text was taken.

    Everything that touches the clipboard runs on that window's own thread:
    the window that empties the clipboard becomes its owner, and the owner is
    who Windows asks for the delayed text.
    """

    def __init__(self):
        self._api = None
        self._hwnd = None
        self._ready = threading.Event()
        self._lock = threading.Lock()       # one paste or restore at a time
        self._text: str | None = None       # what WM_RENDERFORMAT hands out
        self._taken = threading.Event()
        # Rendering and withdrawing the text exclude each other, so a read
        # racing the timeout is either the paste landing or nothing at all.
        self._render_lock = threading.Lock()
        self._saved: list[tuple[int, bytes]] | None = None
        # True from handing the text over until the user's clipboard is put
        # back: while it is, the clipboard is ours and must not be mistaken
        # for theirs.
        self._lent = False
        # A withdrawn paste whose keystroke has not been seen arriving. Until
        # it is, nothing new is offered: the stale keystroke would read it
        # and paste it, and the keystroke sent for it would paste it again.
        self._outstanding = False
        self._timer: threading.Timer | None = None
        self._result = None
        # The processes the paste keystroke goes to: the only readers given
        # the text. None when the caller could not say (anyone may read).
        self._readers: frozenset[int] | None = None
        # Their executable names. A Chromium/Electron app reads the clipboard
        # from a helper process (renderer, utility, GPU) with a different PID
        # from the window's, so identity cannot be a PID match alone.
        self._reader_names: frozenset[str] = frozenset()

    # -- the window thread ----------------------------------------------

    def _start(self) -> bool:
        if self._hwnd:
            return True
        if self._ready.is_set():
            return False                    # tried before, and it failed
        threading.Thread(target=self._pump, daemon=True,
                         name="whisper-flow-clipboard").start()
        self._ready.wait(2.0)
        return bool(self._hwnd)

    def _pump(self) -> None:
        try:
            api = self._api = _Win32()
            self._proc = api.WNDPROC(self._wndproc)    # kept alive on self
            instance = api.GetModuleHandleW(None)
            cls = api.WNDCLASSW(lpfnWndProc=self._proc, hInstance=instance,
                                lpszClassName="WhisperFlowClipboard")
            api.RegisterClassW(ctypes.byref(cls))
            self._exclude = [
                (api.RegisterClipboardFormatW(name), data) for name, data in (
                    ("ExcludeClipboardContentFromMonitorProcessing", b"\0"),
                    ("CanIncludeInClipboardHistory", b"\0\0\0\0"),
                    ("CanUploadToCloudClipboard", b"\0\0\0\0"))]
            self._hwnd = api.CreateWindowExW(
                0, "WhisperFlowClipboard", None, 0, 0, 0, 0, 0,
                ctypes.c_void_p(HWND_MESSAGE), None, instance, None)
        except Exception as exc:
            log(f"[PASTE] no clipboard window: {exc}")
            self._hwnd = None
        finally:
            self._ready.set()
        if not self._hwnd:
            return
        msg = api.MSG()
        while api.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            api.TranslateMessage(ctypes.byref(msg))
            api.DispatchMessageW(ctypes.byref(msg))

    def _wndproc(self, hwnd, msg, wparam, lparam):
        # Never takes self._lock: the thread holding it is waiting on this.
        try:
            if msg == WM_RENDERFORMAT and wparam == CF_UNICODETEXT:
                self._render()
                return 0
            if msg == WM_RENDERALLFORMATS:
                if self._api.OpenClipboard(hwnd):
                    try:
                        if self._api.GetClipboardOwner() == hwnd:
                            self._render()
                    finally:
                        self._api.CloseClipboard()
                return 0
            if msg == WM_APP_TAKE:
                self._result = self._take()
                return 0
            if msg == WM_APP_RESTORE:
                self._restore()
                return 0
        except Exception as exc:
            log(f"[PASTE] clipboard window: {exc}")
            return 0
        return self._api.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _render(self) -> None:
        with self._render_lock:
            text = self._text
            if text is None:
                # Withdrawn: the reader gets no text at all. A read now is the
                # late keystroke of a paste that timed out, and it is spent.
                self._outstanding = False
                return
            if not self._reader_allowed():
                return      # a monitor, not the app: it gets nothing
            handle = self._api.to_global((text + "\0").encode("utf-16-le"))
            if handle and not self._api.SetClipboardData(CF_UNICODETEXT,
                                                         handle):
                self._api.GlobalFree(handle)
            self._taken.set()

    def _reader_allowed(self) -> bool:
        """Whether whoever is reading the clipboard now is the paste's app.

        Unknown counts as allowed: a reader that opened the clipboard
        without a window cannot be told apart, and refusing it could leave
        the real app with nothing.
        """
        readers = self._readers
        if not readers:
            return True
        try:
            hwnd = self._api.GetOpenClipboardWindow()
            if not hwnd:
                return True
            pid = self._api.window_pid(hwnd)
        except Exception:
            return True
        if not pid or pid in readers:
            return True
        # One app, several processes: Chromium/Electron helpers share the
        # executable name with the window's process. A clipboard monitor is
        # a different program, so it is still refused.
        if not self._reader_names:
            return False
        try:
            reader_name = getattr(self._api, "process_name", lambda _pid: "")(
                pid)
        except Exception:
            reader_name = ""
        return bool(reader_name and reader_name in self._reader_names)

    def _withdraw(self) -> bool:
        """Stop offering the text. True if it was read after all."""
        with self._render_lock:
            self._text = None
            return self._taken.is_set()

    def _snapshot(self) -> list[tuple[int, bytes]] | None:
        """Copy the clipboard as it is. Caller has it open."""
        api, formats, fmt = self._api, [], 0
        while True:
            fmt = api.EnumClipboardFormats(fmt)
            if not fmt:
                break
            formats.append(fmt)
        keep = formats_to_save(
            formats, {fmt: api.format_name(fmt) for fmt in formats})
        if keep is None:
            return None
        saved, total = [], 0
        for fmt in keep:
            handle = api.GetClipboardData(fmt)
            data = api.from_global(handle) if handle else None
            if data is None:
                continue
            total += len(data)
            if total > MAX_SAVED_BYTES:
                return None
            saved.append((fmt, data))
        return saved

    def _take(self) -> bool | None:
        """Put the text on the clipboard, delayed. None if it cannot be."""
        api, hwnd = self._api, self._hwnd
        if not api.OpenClipboard(hwnd):
            return None
        try:
            # Still holding the text from the last paste: what is on the
            # clipboard is ours, and the user's is already saved. Copying it
            # would save the dictation as "the user's clipboard" - and reading
            # our own delayed text renders it, which counted as the app
            # taking the next paste before any keystroke was sent.
            if not (self._lent and api.GetClipboardOwner() == hwnd):
                saved = self._snapshot()
                if saved is None:
                    return None
                self._saved = saved
            if not api.EmptyClipboard():
                return None
            api.SetClipboardData(CF_UNICODETEXT, None)
            for fmt, data in self._exclude:
                handle = api.to_global(data)
                if handle and not api.SetClipboardData(fmt, handle):
                    api.GlobalFree(handle)
            self._lent = True
            return True
        finally:
            api.CloseClipboard()

    def _restore(self) -> None:
        api, hwnd, saved = self._api, self._hwnd, self._saved
        self._saved = None
        self._lent = False
        self._outstanding = False
        if saved is None or not api.OpenClipboard(hwnd):
            return
        try:
            # Someone copied since: theirs is the clipboard now.
            if api.GetClipboardOwner() != hwnd:
                return
            api.EmptyClipboard()
            for fmt, data in saved:
                handle = api.to_global(data)
                if handle and not api.SetClipboardData(fmt, handle):
                    api.GlobalFree(handle)
        finally:
            api.CloseClipboard()

    # -- callers --------------------------------------------------------

    def paste(self, text: str, send, timeout: float = READ_TIMEOUT_S,
              readers=None):
        """Paste `text` with `send()`. True once the app took it.

        None when the clipboard could not be borrowed and nothing was sent,
        so the caller can type instead. False when the text did not arrive:
        the keystroke could not be sent, or no app read the text in time. It
        is then withdrawn, so a keystroke that reaches the app late pastes
        nothing and the caller may offer the words again.
        """
        with self._lock:
            if not self._start():
                return None
            if self._outstanding:
                # Typed instead (None): typing leaves the clipboard alone,
                # so the stale keystroke still finds nothing to paste.
                log("[PASTE] an earlier paste was never read and its "
                    "keystroke may still arrive; typing this instead")
                return None
            if self._timer:
                self._timer.cancel()
                self._timer = None
            self._text = text
            self._readers = frozenset(readers) if readers else None
            self._reader_names = frozenset(
                name for name in (
                    getattr(self._api, "process_name", lambda _pid: "")(pid)
                    for pid in (self._readers or ()))
                if name)
            self._taken.clear()
            self._result = None
            self._api.SendMessageW(self._hwnd, WM_APP_TAKE, 0, 0)
            if not self._result:
                self._text = None
                log("[PASTE] the clipboard holds something that cannot be "
                    "put back; typing instead")
                return None
            if not send():
                # A batch SendInput cut short may still have carried the
                # keystroke, so the text is withdrawn here too.
                if self._withdraw():
                    self._schedule_restore()
                    return True
                self._outstanding = True
                self._schedule_restore(RESTORE_AFTER_UNREAD_S)
                return False
            if not self._taken.wait(timeout) and not self._withdraw():
                log(f"[PASTE] nothing read the text within {timeout:.1f}s; "
                    f"withdrew it, so a late keystroke pastes nothing")
                self._outstanding = True
                self._schedule_restore(RESTORE_AFTER_UNREAD_S)
                return False
            self._schedule_restore()
            return True

    def _schedule_restore(self, delay: float | None = None) -> None:
        self._timer = threading.Timer(
            RESTORE_AFTER_S if delay is None else delay, self._restore_now)
        self._timer.daemon = True
        self._timer.start()

    def _restore_now(self) -> None:
        with self._lock:
            self._timer = None
            if self._hwnd:
                self._api.SendMessageW(self._hwnd, WM_APP_RESTORE, 0, 0)

    def flush(self) -> None:
        """Put the user's clipboard back now, if it is still borrowed."""
        with self._lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
            if self._hwnd:
                self._api.SendMessageW(self._hwnd, WM_APP_RESTORE, 0, 0)


_paster: Paster | None = None
_paster_lock = threading.Lock()


def paster() -> Paster:
    global _paster
    with _paster_lock:
        if _paster is None:
            _paster = Paster()
        return _paster


def paste(text: str, send, timeout: float = READ_TIMEOUT_S, readers=None):
    """See Paster.paste."""
    return paster().paste(text, send, timeout, readers)

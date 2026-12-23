"""Typing, clipboard and notifications on Windows.

Live dictation types while the push-to-talk keys are still held. Normally
the key helper (keyhook_win) owns them for the hold: Windows never sees them
down, and a chunk is just its characters, or a plain Ctrl+V. Everything
below about releasing, restoring and spoiling modifiers is the fallback for
a hold the helper does not own (see _owned_hold_events).

The old path released those modifiers, typed with SendInput, and pressed them
back - three separate injections that Windows could interleave with the
physical keys still down. Alt-up/down churn became menu accelerators, the
Start menu, and closed windows.

Text is inserted without the keyboard when the focused control allows it
(EM_REPLACESEL on Edit/RichEdit). A browser engine gets a paste, with the
clipboard put back after (clipboard_win). Everything else goes through one
atomic SendInput batch: spoil, release modifiers, Unicode characters, restore the
hotkey keys, spoil again. One batch means nothing can land between those
steps.

Super is the exception to "the keys are still held": the hotkey listener
takes it out of the OS's key state at the press (strip_super) and never
presses it back, so every character below is plain text rather than a shell
combination. See strip_super.
"""

import contextlib
import ctypes
import ctypes.wintypes as wintypes
import re
import subprocess
import threading
import time

from .logging import log

INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
HELD_MASK = 0x8000      # high bit of GetAsyncKeyState means currently down

# Stamped on every event this module injects. Nothing reads it back
# today - the hotkey listener polls key state rather than hooking the
# stream, so it cannot see its own injections anyway - but it costs
# nothing and identifies our events in a trace.
INJECTED_TAG = 0x5748464C

VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN = 0x11, 0x12, 0x10, 0x5B, 0x5C
VK_V = 0x56
VK_INSERT = 0x2D
# The Insert key of the navigation block, which is an extended key (E0 52).
# Sent without the flag, VK_INSERT is the numpad's 0/Ins key instead, and with
# Num Lock on Windows cancels Shift for a numpad key so it can act as the
# navigation key: the app gets a bare Insert. That toggled overtype mode in
# the editor being dictated into, and the paste never happened.
SCAN_INSERT = 0x52
VK_ESCAPE = 0x1B
# Unassigned menu-mask key. VK_NONAME (0xFC) is reserved, rather than
# documented as an ordinary unassigned key, and can be ignored by the shell.
VK_MENU_MASK = 0xE8
MODIFIERS = (VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN)
# Cleared for typing. Super is deliberately excluded here: the hotkey
# listener takes it out of the key state once, at the press
# (strip_super below), and it is never pressed back. Releasing and
# re-pressing it per word is what arms the Start menu for the next release.
# KEYEVENTF_UNICODE does not need Super up anyway - once it is out of the
# state table, the characters are plain text to the shell.
CLEAR_FOR_TYPE = (VK_CONTROL, VK_MENU, VK_SHIFT)
WIN_KEYS = (VK_LWIN, VK_RWIN)

# Window messages used to put text in without synthesizing keystrokes.
EM_REPLACESEL = 0x00C2
# What a refused cross-integrity message leaves in GetLastError.
ERROR_ACCESS_DENIED = 5
WM_CHAR = 0x0102
WM_PASTE = 0x0302

# Native edit controls that honour EM_REPLACESEL. Matched case-insensitively;
# any class whose name starts with "richedit" is accepted too (Office, the
# Win11 Notepad host, etc.).
EDIT_CLASSES = frozenset({
    "edit",
    "richedit",
    "richedit20a",
    "richedit20w",
    "richedit50w",
    "richeditd2dpt",
})

# Browser engines: Chrome, Edge, every Electron app (Teams, Slack, VS Code,
# Discord), and Firefox. Text goes into these as a paste - see
# clipboard_win for why a burst of keystrokes loses letters in them.
BROWSER_CLASS_PREFIXES = ("chrome_widgetwin", "chrome_renderwidgethosthwnd",
                          "mozillawindowclass")

# The shell processes that own the Start menu and its search box. Matched by
# executable rather than by window class or title: every UWP app is a
# Windows.UI.Core.CoreWindow, and pressing Escape into one of those because it
# happened to be in front is exactly the sort of thing this must never do.
# Titles would be worse still - they are translated.
START_MENU_PROCESSES = frozenset({
    "startmenuexperiencehost.exe",      # Start, 1903 onwards
    "searchhost.exe",                   # its search box on Windows 11
    "searchapp.exe",                    # and on Windows 10
    "searchui.exe",                     # and before that
})
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

# Modifiers this process is holding down on the user's behalf, and which it
# therefore owes a key-up. See restore_modifiers.
_injected_lock = threading.Lock()
_injected_down: set[int] = set()


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        # ULONG_PTR is an integer wide enough to hold a pointer, not a
        # pointer. Declaring it as POINTER(ULONG) put the address of a tag
        # in the field instead of the tag, which is meaningless to anything
        # reading it back.
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class MOUSEINPUT(ctypes.Structure):
    """Never sent, but it is the largest member and therefore sets the size."""

    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTunion(ctypes.Union):
    # Spelled out rather than padded to a guessed width. It used to be
    # `c_ubyte * 24`, which is the size of this union on 32-bit Windows; on
    # x64 MOUSEINPUT is 32 bytes, so INPUT is 40 and not the 32 that padding
    # produced. SendInput is handed sizeof(INPUT) as cbSize and rejects a
    # value that is not exactly right, so every call failed with
    # ERROR_INVALID_PARAMETER and no dictated text was ever typed.
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUTunion)]


class GUITHREADINFO(ctypes.Structure):
    """What GetGUIThreadInfo fills in; hwndFocus is the control that types."""

    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


_user32.SendInput.restype = wintypes.UINT
_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]

# Declared for the same reason SendInput is: ctypes assumes every function
# returns a C int, and an HWND on 64-bit Windows does not fit in one. A
# truncated window handle compares equal to nothing and is refused by every
# call it is passed to, which would make restoring focus a silent no-op.
try:
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetForegroundWindow.argtypes = []
    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = [
        wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    _kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD)]
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _user32.GetWindowRect.argtypes = [wintypes.HWND,
                                      ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _user32.AttachThreadInput.restype = wintypes.BOOL
    _user32.AttachThreadInput.argtypes = [
        wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    _kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    _kernel32.GetCurrentThreadId.argtypes = []
    _user32.GetGUIThreadInfo.restype = wintypes.BOOL
    _user32.GetGUIThreadInfo.argtypes = [
        wintypes.DWORD, ctypes.POINTER(GUITHREADINFO)]
    _user32.GetFocus.restype = wintypes.HWND
    _user32.GetFocus.argtypes = []
    _user32.SetFocus.restype = wintypes.HWND
    _user32.SetFocus.argtypes = [wintypes.HWND]
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.BringWindowToTop.argtypes = [wintypes.HWND]
    _user32.GetClassNameW.restype = ctypes.c_int
    _user32.GetClassNameW.argtypes = [
        wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _user32.GetWindowTextW.argtypes = [
        wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    # LPARAM left as ssize so both integer codes and pointer-sized values
    # can be passed; string payloads are cast explicitly at the call site.
    _user32.SendMessageW.restype = ctypes.c_ssize_t
    _user32.SendMessageW.argtypes = [
        wintypes.HWND, wintypes.UINT, wintypes.WPARAM, ctypes.c_ssize_t]
except Exception:                       # a stubbed loader off Windows
    pass


_TAG = INJECTED_TAG


def _key_event(vk: int, scan: int, flags: int) -> INPUT:
    return INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUTunion(ki=KEYBDINPUT(
            wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=_TAG,
        )),
    )


def _send(events: list) -> bool:
    if not events:
        return True
    arr = (INPUT * len(events))(*events)
    sent = _user32.SendInput(len(events), arr, ctypes.sizeof(INPUT))
    return sent == len(events)


# The last thing this process put into the keyboard, and when. Only ever read
# to describe the moment the Start menu appeared: it has now survived three
# fixes aimed at the keystrokes around it, so the next report should say which
# of ours it followed rather than leaving it to be inferred.
_last_injection = (0.0, "sent nothing yet this session")


def _note(what: str) -> None:
    global _last_injection
    _last_injection = (time.monotonic(), what)


def last_injection() -> tuple[float, str]:
    """Seconds since this process last injected keys, and what it was."""
    when, what = _last_injection
    return (time.monotonic() - when if when else float("inf")), what


def allow_foreground() -> bool:
    """Let another process take the foreground, as a click here entitles us to.

    A tray click hands the foreground right to this process, the one that
    owns the icon - but the window it opens lives in another process, and
    Windows refuses that one SetForegroundWindow: the settings window came
    up behind everything, or only as a flashing taskbar button. Passing the
    right on (to any process, because the window may belong to one this
    daemon did not start) is the documented way. It lapses on the next
    input, so it lends nothing beyond this click.
    """
    try:
        ASFW_ANY = wintypes.DWORD(-1 & 0xFFFFFFFF)
        return bool(_user32.AllowSetForegroundWindow(ASFW_ANY))
    except Exception as e:
        log(f"[WIN] could not pass the foreground on: {e}")
        return False


def bring_to_front(hwnd: int) -> bool:
    """Restore `hwnd` if it is minimised, show it, and give it the focus."""
    if not hwnd:
        return False
    try:
        SW_SHOW, SW_RESTORE = 5, 9
        handle = wintypes.HWND(hwnd)
        _user32.ShowWindow(handle, SW_RESTORE if _user32.IsIconic(handle) else SW_SHOW)
        _user32.BringWindowToTop(handle)
        return focus_window(hwnd)
    except Exception as e:
        log(f"[WIN] could not bring {hwnd} to the front: {e}")
        return False


def foreground_window() -> int:
    """The window that had focus, to type back into later. 0 if there is none."""
    try:
        return int(_user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def describe_foreground() -> str:
    """What has the foreground, as class and title, for a log line.

    The class is the useful half: the Start menu and the search box are
    Windows.UI.Core.CoreWindow, the taskbar is Shell_TrayWnd, and our own
    overlay is a GTK window - three different problems that all read as
    "focus went somewhere" without it.
    """
    hwnd = foreground_window()
    if not hwnd:
        return "nothing"
    try:
        name = ctypes.create_unicode_buffer(256)
        _user32.GetClassNameW(wintypes.HWND(hwnd), name, 256)
        title = ctypes.create_unicode_buffer(256)
        _user32.GetWindowTextW(wintypes.HWND(hwnd), title, 256)
        return f"{name.value or '?'} {title.value!r} (hwnd {hwnd})"
    except Exception:
        return f"hwnd {hwnd}"


def window_process_name(hwnd: int) -> str:
    """Lowercased executable name of whoever owns a window, "" if unknown.

    The only reliable way to tell the Start menu from an ordinary window: it
    shares its class with every UWP application on the machine and its title
    is whatever language the user runs Windows in.
    """
    if not hwnd:
        return ""
    try:
        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(wintypes.HWND(hwnd),
                                         ctypes.byref(pid))
        return process_name(pid.value)
    except Exception:
        return ""


def process_name(pid: int) -> str:
    """Lowercased executable name of a process, "" if unknown."""
    if not pid:
        return ""
    try:
        handle = _kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ""
        try:
            path = ctypes.create_unicode_buffer(260)
            size = wintypes.DWORD(len(path))
            if not _kernel32.QueryFullProcessImageNameW(
                    handle, 0, path, ctypes.byref(size)):
                return ""
            return path.value.rsplit("\\", 1)[-1].lower()
        finally:
            _kernel32.CloseHandle(handle)
    except Exception:
        return ""


def start_menu_in_front() -> bool:
    """Whether the Start menu, or its search box, currently has the foreground."""
    return window_process_name(foreground_window()) in START_MENU_PROCESSES


def raise_overlay() -> None:
    """Put the recording pill back on the topmost band.

    The Start menu is itself topmost. The moment it appears - even if we
    close it immediately - it takes the band from whoever held it, and the
    overlay sits behind the taskbar for the rest of the dictation. WS_EX_TOPMOST
    is sticky in theory and not in practice: the band is ordered by whoever
    claimed it last. Reclaiming after any brush with the shell is the fix.

    Found by title rather than through the HUD command pipe so the typing
    path can call this without knowing whether a resident overlay is up.
    """
    try:
        user32 = _user32
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def each(hwnd, _lparam):
            length = user32.GetWindowTextLengthW(hwnd)
            if not length:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if buf.value == "whisper-flow-hud":
                found.append(int(hwnd))
            return True

        # Signatures: without them EnumWindows and friends truncate HWNDs
        # on 64-bit and the raise becomes a silent no-op.
        user32.EnumWindows.argtypes = [ctypes.c_void_p, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [
            wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.SetWindowPos.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        user32.SetWindowPos.restype = wintypes.BOOL
        user32.EnumWindows(each, 0)
        if not found:
            return
        HWND_TOPMOST = -1
        SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x1, 0x2, 0x10
        for hwnd in found:
            user32.SetWindowPos(
                ctypes.c_void_p(hwnd), ctypes.c_void_p(HWND_TOPMOST),
                0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)
    except Exception as e:
        log(f"[WIN] could not raise the overlay: {e}")


def dismiss_start_menu() -> bool:
    """Close the Start menu, so the window under it can have focus back.

    Everything else here tries to stop Start opening. This is what to do when
    it has opened anyway, and it is worth having on its own terms: the menu
    can be opened by a stray Windows-key release we never saw - a key that
    chatters, a hand shifting its grip mid-sentence - and once it is up it
    holds the foreground against SetForegroundWindow. The dictation then has
    nowhere to go for as long as the user keeps talking, which is the whole
    failure, and one Escape ends it.

    Escape rather than another Windows key: a second Super tap would toggle
    the menu shut, but it is also the key the recording is being held down
    with, and pressing it is how this started.

    The modifiers come off first for the same reason typing takes them off:
    the user is still holding Alt, and Alt+Escape cycles windows. Blinded
    throughout - the wait included, so the injected Escape has gone from the
    key state before anyone reads it again - or the listener takes our Escape
    for the user's and cancels the dictation this is trying to rescue.

    The log line names what this process did last and how long ago, because
    the menu opening at all is still unexplained. Which keystroke of ours it
    followed, and by how much, is the one thing a log has never said.
    """
    if not start_menu_in_front():
        return False
    ago, what = last_injection()
    log(f"[WIN] the Start menu has the foreground {ago:.2f}s after we "
        f"{what}; closing it")
    with _hotkeys_blinded():
        held = release_modifiers()
        try:
            _send([_key_event(VK_ESCAPE, 0, 0),
                   _key_event(VK_ESCAPE, 0, KEYEVENTF_KEYUP)])
        finally:
            restore_modifiers(held)
        # It closes on its own schedule, and focus moves back a moment later.
        for _ in range(30):
            if not start_menu_in_front():
                # Start took the topmost band; put the pill back on it.
                raise_overlay()
                return True
            time.sleep(0.01)
    log("[WIN] the Start menu did not close")
    return False


def window_center(hwnd: int) -> tuple[int, int] | None:
    """Centre of a window, in physical desktop pixels. None if there is none.

    This is what tells the overlay which screen to appear on. Without it the
    overlay had no answer on Windows at all - the only implementation was
    kdotool's, which does not exist here - so it fell back to the first
    monitor GDK listed and stayed there. On one screen that is invisibly
    correct; on two it put the pill on the other one, every time.

    Physical only because it is asked as a per-monitor aware thread. This
    process declares no awareness, and to such a process Windows reports
    every rectangle as if all screens were at 100%: with a 150% laptop
    beside a 100% monitor the answer named a spot on the wrong screen, or on
    none, and the pill went there.
    """
    if not hwnd:
        return None
    with _per_monitor_aware():
        return _window_center(hwnd)


@contextlib.contextmanager
def _per_monitor_aware():
    """Real pixels from every Win32 call this thread makes meanwhile."""
    previous = None
    try:
        switch = _user32.SetThreadDpiAwarenessContext
        switch.argtypes = [ctypes.c_void_p]
        switch.restype = ctypes.c_void_p
        PER_MONITOR_AWARE_V2 = -4
        previous = switch(ctypes.c_void_p(PER_MONITOR_AWARE_V2))
    except Exception:
        pass
    try:
        yield
    finally:
        if previous:
            try:
                switch(ctypes.c_void_p(previous))
            except Exception:
                pass


def _window_center(hwnd: int) -> tuple[int, int] | None:
    try:
        if not _user32.IsWindow(wintypes.HWND(hwnd)):
            return None
        rect = wintypes.RECT()
        if not _user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
            return None
        if rect.right <= rect.left or rect.bottom <= rect.top:
            return None
        return ((rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2)
    except Exception:
        return None


def _window_thread(hwnd: int) -> int:
    return int(_user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), None))


def focus_window(hwnd: int) -> bool:
    """Put focus back on the window the dictation was started in.

    Text is typed into whatever has focus at the moment it is typed, which is
    not necessarily where the user was when they spoke: the closing
    transcription takes as long as it takes, and a click during it sends the
    whole utterance into whichever field is focused when it lands. It arrived
    in the wrong window entirely, which is worse than arriving late - a
    transcript can end up in a chat box or a terminal.

    SetForegroundWindow refuses a caller that does not own the foreground
    window, which is exactly this case. Attaching to the foreground thread's
    input queue first makes Windows treat the call as coming from the
    foreground itself, which is the documented way round it.
    """
    if not hwnd:
        return False
    try:
        if not _user32.IsWindow(wintypes.HWND(hwnd)):
            return False
        if foreground_window() == hwnd:
            return True
        if _ask_for_foreground(hwnd, polls=10):
            return True
        # Refused. Windows hands the foreground only to the process that
        # sent the last input, and by the time a transcript is ready that is
        # the user, typing or clicking in another window - so locked on, the
        # words went to that window instead of back where they were
        # dictated. A keystroke of our own makes us that process: the no-op
        # key, which types nothing and which our own listener ignores (the
        # dummy keystroke Chromium and Signal use for the same refusal).
        _note("sent the no-op key to be let back to the front")
        _send(_spoil_events())
        handle = wintypes.HWND(hwnd)
        if _user32.IsIconic(handle):
            _user32.ShowWindow(handle, 9)       # SW_RESTORE
        _user32.BringWindowToTop(handle)
        if _ask_for_foreground(hwnd, polls=25):
            return True
        log(f"[WIN] Windows would not give {hwnd} the foreground back")
        return False
    except Exception as e:
        log(f"[WIN] could not restore focus to {hwnd}: {e}")
        return False


def _ask_for_foreground(hwnd: int, polls: int) -> bool:
    """SetForegroundWindow from the foreground's own input queue, then wait
    up to `polls` x 10ms for it to land."""
    current = foreground_window()
    ours = int(_kernel32.GetCurrentThreadId())
    theirs = _window_thread(current) if current else 0
    attached = bool(
        theirs and theirs != ours
        and _user32.AttachThreadInput(ours, theirs, True))
    try:
        _user32.SetForegroundWindow(wintypes.HWND(hwnd))
    finally:
        if attached:
            _user32.AttachThreadInput(ours, theirs, False)
    # Focus changes are asynchronous; typing into a window that has not
    # taken it yet loses the first characters.
    for _ in range(polls):
        if foreground_window() == hwnd:
            return True
        time.sleep(0.01)
    return False


def focus_control(window: int, control: int) -> bool:
    """Give the keyboard focus back to `control` inside `window`, which is
    in front. Raising a window restores the field *it* last had focused,
    and when the user clicked another field in that same window since, the
    words would go there. SetFocus works only from the window's own input
    queue, so join it for the call."""
    if not control or control == window:
        return True
    try:
        if not _user32.IsWindow(wintypes.HWND(control)):
            return False
        if focused_control() == control:
            return True
        ours = int(_kernel32.GetCurrentThreadId())
        theirs = _window_thread(window)
        attached = bool(
            theirs and theirs != ours
            and _user32.AttachThreadInput(ours, theirs, True))
        try:
            _user32.SetFocus(wintypes.HWND(control))
        finally:
            if attached:
                _user32.AttachThreadInput(ours, theirs, False)
        return focused_control() == control
    except Exception as e:
        log(f"[WIN] could not put the focus back on the field: {e}")
        return False


def _spoil_events() -> list:
    """The keystroke that marks a held modifier as already used.

    Returned rather than sent so callers can put it in the same batch as the
    presses or releases it guards. SendInput takes a batch atomically, and
    two calls are not: between them the user's own key-up can land, which is
    precisely the event being guarded against.

    Sent whatever is being held, not only Super. A lone Alt tap has the same
    shape and opens the focused window's menu bar, and our own press-and-
    release of the modifiers is exactly that shape.
    """
    return [
        _key_event(VK_MENU_MASK, 0, 0),
        _key_event(VK_MENU_MASK, 0, KEYEVENTF_KEYUP),
    ]


class Target(tuple):
    """Where a dictation started: (window, control), and the field itself.

    A tuple of the two HWNDs, as it always was, so it compares and unpacks
    as before. `field` is the UI Automation element that had the keyboard
    focus, read in the background (uia_win.FieldCapture): the only handle on
    a text box inside a browser or an Electron app, where window and control
    are one HWND for every tab and every box.
    """

    def __new__(cls, window: int, control: int, field=None):
        self = super().__new__(cls, (window, control))
        self.field = field
        return self


def capture_target() -> tuple[int, int] | None:
    """The window and the field a dictation starts in: (window, control).

    The control is what has the keyboard focus inside the window, which for a
    native edit box is its own HWND and is what a message can be sent to
    without bringing anything to the front. For a browser or Electron page it
    is the page's single HWND, and the field inside it is the UI Automation
    element read alongside (Target.field).
    """
    window = foreground_window()
    if not window:
        return None
    field = None
    try:
        from . import uia_win
        field = uia_win.FieldCapture(reject=_not_the_users_field)
    except Exception as e:
        log(f"[WIN] could not start reading the focused field: {e}")
    return Target(window, focused_control() or window, field)


def _not_the_users_field(pid: int) -> bool:
    """Whether a focused element read at the press belongs to us or the
    shell rather than to where the user was typing.

    The read runs in the background and the first one can take a while
    (UI Automation starting, a browser building its accessibility tree);
    our own pill, or the Start menu, can have the focus by the time it
    answers, and locking on to that would send the words there. Our own
    executable covers the pill, which runs as a child of the same
    interpreter.
    """
    import os
    import sys

    if not pid or pid == os.getpid():
        return True
    name = process_name(pid)
    own = os.path.basename(sys.executable or "").lower()
    return name in START_MENU_PROCESSES or bool(own and name == own)


def release_target(target) -> None:
    """Let go of the field a finished dictation held on to."""
    capture = getattr(target, "field", None)
    if capture is not None:
        try:
            capture.release()
        except Exception:
            pass


def target_alive(target) -> bool:
    try:
        return bool(target and _user32.IsWindow(wintypes.HWND(target[0])))
    except Exception:
        return False


def window_title(hwnd: int) -> str:
    if not hwnd:
        return ""
    try:
        title = ctypes.create_unicode_buffer(256)
        _user32.GetWindowTextW(wintypes.HWND(hwnd), title, 256)
        return title.value or ""
    except Exception:
        return ""


def _passing_foreground(hwnd: int) -> bool:
    """Whether what is in front is not somewhere the user went.

    The Start menu (a Windows-key release opened it, and with the chord
    on Ctrl+Win+Alt that happens) and our own recording pill both take the
    foreground without the user choosing another place to type. Read as the
    user having moved, a locked dictation held every live word and then
    left the closing transcript on the clipboard - the lock "not working"
    in exactly the case it was turned on for, while the same dictation
    unlocked closed the menu and typed.
    """
    if not hwnd:
        return False
    if window_process_name(hwnd) in START_MENU_PROCESSES:
        return True
    return window_title(hwnd) == "whisper-flow-hud"


def _field_of(target):
    """The UIA element of the starting field, or None when it is not known."""
    capture = getattr(target, "field", None)
    if capture is None:
        return None
    try:
        return capture.field()
    except Exception:
        return None


def _field_check(field):
    """True/False: the starting field has the focus; None: cannot tell."""
    if field is None:
        return None
    from . import uia_win
    return uia_win.is_focused(field)


def _focus_field(field) -> bool:
    from . import uia_win
    return uia_win.focus(field)


def _type_in_field_and_return(text: str, field) -> bool | None:
    """Same window, another field in it: put the focus on the starting field,
    type, and give the focus back to the field the user moved to.

    None when the field would not take the focus - typing anyway would put
    the words in the field the user moved to, which is the failure.
    """
    from . import uia_win
    theirs = uia_win.focused_field()
    try:
        if not _focus_field(field):
            log("[WIN] the locked field would not take the focus back")
            return None
        try:
            return type_text(text)
        finally:
            time.sleep(0.06)
            if theirs is not None:
                uia_win.focus(theirs)
    finally:
        uia_win.release(theirs)


def deliver_to_target(text: str, target, *, hop: bool = True) -> bool:
    """Put text into the field a dictation started in, wherever focus is now.

    In order of how little they disturb the user:

    - The window is still in front and its field still has the focus: type
      as normal.
    - Focus moved to another field of the same window: a native field gets
      its text as a message; any other (a browser tab, another box of an
      Electron app) is given the focus back for the moment the paste takes,
      when `hop` allows it, and held otherwise.
    - The field is a native edit control: send it the text directly. It does
      not need the foreground, so nothing moves.
    - Anything else needs its window raised for a moment. Only when `hop`
      allows it (the end of a dictation, one paste), and the window the user
      was in is put straight back afterwards.

    The Start menu and our own pill in front do not count as the user having
    gone elsewhere: the menu is closed and the window taken back, as an
    unlocked dictation does.

    Before anything is typed after a hop, the starting field must be the one
    with the focus (UI Automation, compared by runtime id). When it cannot be
    given the focus the words are not typed at all.

    False when there was nowhere to deliver it - the window is gone, a hop
    was needed and not allowed, or the field could not be reached - so the
    caller can hold the words, or keep them on the clipboard.
    """
    if not target_alive(target):
        return False
    window, control = target[0], target[1]
    field = _field_of(target)
    current = foreground_window()
    if current != window and _passing_foreground(current):
        if start_menu_in_front():
            dismiss_start_menu()
        if focus_window(window):
            _note("took the locked window back from the Start menu or the pill")
        current = foreground_window()
    native = bool(
        control and control != window
        and _user32.IsWindow(wintypes.HWND(control))
        and _is_edit_control(control))
    if current == window:
        if native and focused_control() != control:
            if _insert_via_replace_sel(control, text):
                _note(f"inserted {len(text)} character(s) into the locked field")
                return True
        if _field_check(field) is False:
            if not hop:
                return False
            typed = _type_in_field_and_return(text, field)
            return bool(typed)
        return type_text(text)
    if native and _insert_via_replace_sel(control, text):
        _note(f"inserted {len(text)} character(s) into the locked field "
              f"without taking focus")
        return True
    if not hop:
        return False
    if not focus_window(window):
        log("[WIN] the locked window would not come to the front; holding "
            "the text")
        return False
    try:
        if not focus_control(window, control):
            log("[WIN] the locked field would not take the focus back; typing "
                "where its window put it")
        if _field_check(field) is False and not _focus_field(field):
            log("[WIN] the locked field would not take the focus back; "
                "holding the text rather than typing it into another field")
            return False
        return type_text(text)
    finally:
        # Let the paste be taken before the foreground changes again, then hand
        # focus straight back to where the user was working.
        time.sleep(0.06)
        if current and _user32.IsWindow(wintypes.HWND(current)):
            focus_window(current)


def spoil_start_menu() -> None:
    """Stop the Start menu opening when the user lets go of the Windows key.

    Windows opens Start on a Windows-key release if no other key was pressed
    while it was held. Push-to-talk on Super+Alt ends with exactly that
    release, so letting go opened Start and the dictated text went into its
    search box.

    The unassigned vkE8 mask marks the Windows-key press as used, without
    typing a character or invoking a shortcut.
    """
    _note("sent the no-op key on its own")
    _send(_spoil_events())


def strip_super() -> tuple:
    """Take every held Windows key out of the OS's key state, and leave it out.

    Live dictation types while the push-to-talk keys are physically down, and
    a held Windows key turns every keystroke into a shell combination instead
    of text: Win+Down minimises the focused window, Win+D shows the desktop,
    Win+E opens Explorer. That is the "things happen while I talk" report,
    and no amount of spoiling the Start menu prevents it - the key is still
    down for every character.

    So it comes out here, once, at the press, and is never pressed back:
    a synthetic Windows-key press is a fresh press, and its release is what
    opens Start under the live words. The listener keeps the chord satisfied
    on its own while the rest of it is held (hotkey_win's virtual hold).

    The release is wrapped in the no-op key, because a Windows-key release
    with no key in between is a lone tap and opens Start by itself.

    Returns the Windows keys that were down, which is empty when there was
    nothing to do or SendInput refused the batch.
    """
    down = tuple(vk for vk in WIN_KEYS
                 if _user32.GetAsyncKeyState(vk) & HELD_MASK)
    if not down:
        return ()
    events = [_key_event(VK_MENU_MASK, 0, 0)]
    events += [_key_event(vk, 0, KEYEVENTF_KEYUP) for vk in down]
    events += [_key_event(VK_MENU_MASK, 0, KEYEVENTF_KEYUP)]
    if not _send(events):
        log("[WIN] SendInput refused the Windows-key release; it stays down "
            "for the hold")
        return ()
    _note("took the Windows key out of the hold")
    log(f"[WIN] released the Windows key for the hold "
        f"({len(down)} key(s)); it is not pressed back")
    return down


@contextlib.contextmanager
def _hotkeys_blinded():
    """Have the hotkey listener ignore the keyboard while we inject into it.

    Imported here rather than at module scope: this is the typing path and
    the listener is the keyboard path, and neither should need the other to
    exist. A build without it still types, it just races again.

    Bracketed around the injection rather than timed from a guess at how long
    it will take. The guess was 0.2s plus a millisecond per character, which
    is wrong in both directions: too short for a long commit, so the race it
    exists to close could reopen, and far too long for a short one - the
    listener went on ignoring the keyboard for up to half a second after the
    last word of a dictation was typed, which is precisely when the next
    hotkey is pressed. Pressing and holding then did nothing visible until
    the window lapsed.
    """
    try:
        from . import hotkey_win
    except Exception:
        yield
        return
    try:
        hotkey_win.begin_typing()
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            hotkey_win.end_typing()
        except Exception:
            pass


def release_modifiers() -> tuple:
    """Tell Windows no modifiers are held before injecting text.

    Live transcription types while the push-to-talk keys are physically down,
    and a held Alt or Ctrl would turn every character into a shortcut.

    Returns the modifiers that were actually down, for restore_modifiers to
    put back. They must go back: the hotkey listener reads the same state
    table this writes to, so releasing the keys the user is holding tells it
    the push-to-talk was let go. It ended the recording at the first
    committed word, every time, while the key was still down - the overlay
    vanishing mid-sentence was this, not a crash.

    The no-op key goes first, while Windows still believes its own key is
    down. Sent afterwards it would be too late: the release below is what
    arms the Start menu.
    """
    held = tuple(vk for vk in MODIFIERS
                 if _user32.GetAsyncKeyState(vk) & HELD_MASK)
    # Spoil first while Super is still considered down, then clear only the
    # modifiers that poison Unicode (Alt → SYSCHAR menus; Ctrl → shortcuts).
    # Super stays down for the whole hold so nothing here can arm Start.
    _note("released typing modifiers (not Super)")
    _send(_spoil_events()
          + [_key_event(vk, 0, KEYEVENTF_KEYUP) for vk in CLEAR_FOR_TYPE])
    return held


def _restorable(held) -> tuple:
    """Of the modifiers that were down, the ones we may press back.

    Only the keys of the push-to-talk combination the user is actually
    holding. The snapshot covers every modifier that happened to be down,
    and pressing all of them back is how an incidental Shift became one we
    were responsible for releasing.
    """
    try:
        from . import hotkey_win

        combination = hotkey_win.held_combination()
    except Exception:
        return tuple(held)
    if combination is None:
        candidates = tuple(held)    # no listener to protect; as before
    else:
        aliases = getattr(hotkey_win, "VK_ALIASES", {})
        candidates = tuple(
            vk for vk in held if aliases.get(vk, vk) in combination)
    # Never re-inject Super. A synthetic Windows-key press is a fresh press
    # as far as the shell is concerned; the next Super release - usually the
    # user's - then opens Start under the live words and buries the HUD.
    return tuple(vk for vk in candidates if vk not in WIN_KEYS)


def restore_modifiers(held) -> None:
    """Put back the modifiers the push-to-talk is holding down.

    Recorded as ours while they are down. This is the one thing in here that
    presses a key with no user behind it, and if the user lets go during the
    injection - after the snapshot, before this - their real key-up lands on
    a key already released, and the press below then has no release coming
    at all. Windows goes on believing the key is down: with Super that turns
    the next Shift into Win+Shift, and the desktop starts minimising itself.

    So the daemon clears these at the end of every dictation through
    release_injected_modifiers(), and the window in which a stuck key can
    exist is bounded by the dictation rather than by the session.

    Spoiled straight after the press, in the same batch. This press is a
    fresh, unused Windows-key press as far as Windows is concerned, and the
    next key-up completes it into a lone Super tap - whichever key-up that
    is. release_injected_modifiers() already guards the one we send, but the
    user's own release is the one that usually arrives first: they let go
    mid-dictation, while we are still holding the key back down on their
    behalf, and Start opened under the words still being typed. One batch
    rather than two because a second SendInput is a gap their release can
    land in, which is the very event this exists to disarm.
    """
    wanted = _restorable(held)
    if not wanted:
        return
    with _injected_lock:
        _injected_down.update(wanted)
    _note(f"pressed {len(wanted)} modifier(s) back down after typing")
    _send([_key_event(vk, 0, 0) for vk in wanted] + _spoil_events())


def release_injected_modifiers() -> tuple:
    """Let go of every modifier we pressed back down, and forget them.

    Called when a dictation ends. Sending a key-up for something the user is
    still physically holding is harmless - their own release just arrives at
    a key that is already up - while not sending it leaves the key down for
    every application on the desktop.

    Spoiled first, for the same reason release_modifiers() is and this was
    not. restore_modifiers() presses Super back down, and from Windows' point
    of view that is a fresh press with nothing after it; the release below
    then completes a lone Super tap and opens the Start menu. It only showed
    when the pass that restored the keys committed no words, because any
    character typed in between counts as the intervening press - which is
    what made it look random, and what put the rest of the dictation into the
    Start menu's search box once focus had gone there.
    """
    with _injected_lock:
        ours = tuple(sorted(_injected_down))
        _injected_down.clear()
    if ours:
        log(f"[WIN] releasing {len(ours)} modifier(s) we were holding down")
        _note(f"let go of the {len(ours)} modifier(s) we were holding")
        _send(_spoil_events()
              + [_key_event(vk, 0, KEYEVENTF_KEYUP) for vk in ours])
    return ours


def focused_control() -> int:
    """The HWND that will receive typed text, or 0 if there is none.

    The foreground window is not enough: focus usually sits on a child edit
    control inside it, and that is the window EM_REPLACESEL has to address.
    """
    try:
        fg = foreground_window()
        if not fg:
            return 0
        tid = _window_thread(fg)
        info = GUITHREADINFO()
        info.cbSize = ctypes.sizeof(GUITHREADINFO)
        if tid and _user32.GetGUIThreadInfo(tid, ctypes.byref(info)):
            focus = int(info.hwndFocus or 0)
            if focus:
                return focus
        # Older hosts and some elevated windows refuse GetGUIThreadInfo.
        # Attaching to their input queue is the documented way to read focus.
        ours = int(_kernel32.GetCurrentThreadId())
        attached = bool(
            tid and tid != ours
            and _user32.AttachThreadInput(ours, tid, True))
        try:
            focus = int(_user32.GetFocus() or 0)
            return focus or fg
        finally:
            if attached:
                _user32.AttachThreadInput(ours, tid, False)
    except Exception:
        return 0


def window_class_name(hwnd: int) -> str:
    """Lowercased Win32 class of a window, or "" if it cannot be read."""
    if not hwnd:
        return ""
    try:
        name = ctypes.create_unicode_buffer(256)
        if not _user32.GetClassNameW(wintypes.HWND(hwnd), name, 256):
            return ""
        return (name.value or "").lower()
    except Exception:
        return ""


def _is_edit_control(hwnd: int) -> bool:
    """Whether this HWND is a native edit control that accepts EM_REPLACESEL."""
    cls = window_class_name(hwnd)
    if not cls:
        return False
    return cls in EDIT_CLASSES or cls.startswith("richedit")


def _clear_last_error() -> None:
    """Zero this thread's Win32 last-error, so a later read is this call's."""
    setter = getattr(ctypes, "set_last_error", None)     # Windows-only
    if setter:
        setter(0)


def _last_error() -> int:
    getter = getattr(ctypes, "get_last_error", None)     # Windows-only
    return int(getter()) if getter else 0


def _send_message(hwnd: int, msg: int, wparam: int, lparam) -> int:
    """SendMessageW with an LPARAM that may be an int or a Unicode string."""
    if isinstance(lparam, str):
        # The edit control reads lParam as LPCWSTR, so it needs the address of
        # a buffer that is still alive while the message is handled.
        #
        # This used to take the address of a temporary - cast(c_wchar_p(text),
        # c_void_p).value - and keep only the integer. The c_wchar_p owned the
        # UTF-16 copy, and it was freed at the end of that statement, before
        # SendMessageW read it. For an ordinary chunk that block goes straight
        # back on the allocator's free list, whose first act is to write its
        # own pointer over the first few bytes: the first four or so
        # characters of every chunk arrived as pointer garbage and the rest
        # was fine. That is a dictation whose opening words are fragments.
        buffer = ctypes.create_unicode_buffer(lparam)
        return int(_user32.SendMessageW(
            wintypes.HWND(hwnd), msg, wparam, ctypes.addressof(buffer)))
    return int(_user32.SendMessageW(
        wintypes.HWND(hwnd), msg, wparam, int(lparam)))


def _insert_via_replace_sel(hwnd: int, text: str) -> bool:
    """Insert at the caret of a native edit control. No keystrokes."""
    try:
        if not _user32.IsWindow(wintypes.HWND(hwnd)):
            return False
        # wParam TRUE: the insertion can be undone by the target app.
        _clear_last_error()
        _send_message(hwnd, EM_REPLACESEL, 1, text)
        if _last_error() == ERROR_ACCESS_DENIED:
            # An elevated editor or terminal: UIPI refuses the message, and
            # EM_REPLACESEL returns nothing to say so. Reporting success here
            # lost the text without a trace.
            log("[WIN] EM_REPLACESEL refused (the target runs elevated)")
            return False
        return True
    except Exception as e:
        log(f"[WIN] EM_REPLACESEL failed: {e}")
        return False


def _insert_via_messages(text: str) -> bool:
    """Put text in without synthesizing key state. True when it landed.

    Only claims success for controls we know honour the message. WM_CHAR to
    an arbitrary HWND always "succeeds" at the SendMessage level even when
    the app ignores it (browsers, Electron), and a false success would skip
    the SendInput path that those apps actually need.
    """
    hwnd = focused_control()
    if not hwnd or not _is_edit_control(hwnd):
        return False
    if not _insert_via_replace_sel(hwnd, text):
        return False
    _note(f"inserted {len(text)} character(s) via EM_REPLACESEL")
    return True


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")


def _unicode_events(text: str) -> list:
    """KEYEVENTF_UNICODE down/up pairs for every code unit in text."""
    events = []
    for ch in text:
        for code in _utf16_units(ch):
            events.append(_key_event(0, code, KEYEVENTF_UNICODE))
            events.append(
                _key_event(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
    return events


def _paste_key_events(*, insert: bool = False) -> list:
    """Ctrl+V, or Shift+Insert when a held Windows key would make it Win+Ctrl+V.

    Win+Ctrl+V is not a paste: it opens the sound output page of Quick
    Settings, takes the paste, and leaves the words on the clipboard.
    """
    if insert:
        # The extended Insert, not the numpad one: see SCAN_INSERT.
        return [
            _key_event(VK_SHIFT, 0, 0),
            _key_event(VK_INSERT, SCAN_INSERT, KEYEVENTF_EXTENDEDKEY),
            _key_event(VK_INSERT, SCAN_INSERT,
                       KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP),
            _key_event(VK_SHIFT, 0, KEYEVENTF_KEYUP),
        ]
    return [
        _key_event(VK_CONTROL, 0, 0),
        _key_event(VK_V, 0, 0),
        _key_event(VK_V, 0, KEYEVENTF_KEYUP),
        _key_event(VK_CONTROL, 0, KEYEVENTF_KEYUP),
    ]


def _hook_owns_hold() -> bool:
    try:
        from . import hotkey_win
    except Exception:
        return False
    try:
        return bool(hotkey_win.hook_owns_hold())
    except Exception:
        return False


def _owned_hold_events(text: str, held: tuple, *, paste: bool,
                       around: tuple = ("", "")) -> list:
    """The batch for a hold the key helper owns: the words, and nothing else.

    The helper keeps the hotkey's keys out of Windows for the whole hold, so
    there is nothing to release first and nothing to press back after. Only
    a modifier Windows has down anyway - one the user is holding that is not
    part of the hotkey - is let go first, wrapped in the no-op key so the
    release is not a lone tap, and it is not pressed back: it is not ours.
    """
    stray = [vk for vk in CLEAR_FOR_TYPE + WIN_KEYS if vk in held]
    events = []
    if stray:
        events += [_key_event(VK_MENU_MASK, 0, 0)]
        events += [_key_event(vk, 0, KEYEVENTF_KEYUP) for vk in stray]
        events += [_key_event(VK_MENU_MASK, 0, KEYEVENTF_KEYUP)]
    if paste:
        events += _unicode_events(around[0])
        events += _paste_key_events(insert=any(vk in WIN_KEYS for vk in held))
        events += _unicode_events(around[1])
    else:
        events += _unicode_events(text)
    return events


def _may_take_super_out() -> bool:
    try:
        from . import hotkey_win
    except Exception:
        return False
    try:
        return bool(hotkey_win.adopt_super_release())
    except Exception:
        return False


def _atomic_type_events(text: str, held: tuple, *, paste: bool = False,
                        around: tuple = ("", "")) -> list:
    """One SendInput batch: clear typing modifiers, deliver text, restore them.

    A single batch is the whole point. Three separate SendInput calls - release,
    type, restore - leave gaps the physical keys and the hotkey poll can both
    fall into. SendInput serialises its array as a block, so the Unicode (or
    Ctrl+V) events in the middle see Alt/Ctrl as up.

    Super is never re-pressed here: a synthetic press is a fresh one, and its
    release is what armed the Start menu between live words. If it is down
    anyway - a key-repeat since the listener last took it out - it is taken
    out at the head of the batch, wrapped in the no-op key exactly as
    strip_super does, so none of the characters after it can be a Windows
    shortcut. Win+S opened Search under a live dictation that way.

    A paste is the exception: with the Windows key held, Ctrl+V is
    Win+Ctrl+V, the sound output page of Quick Settings. Releasing the key
    in this batch does not stop that - the shell reads the key the user is
    still holding - so while the chord is ours the paste goes out as
    Shift+Insert, which no Windows chord claims.

    All of that is for a hold the key helper does not own. When it does,
    Windows has none of the hotkey's keys down: see _owned_hold_events.

    `around` is typed either side of a paste, as keys: the spaces at the
    ends of a live chunk, which a paste loses (see _paste_via_clipboard).
    """
    if _hook_owns_hold():
        return _owned_hold_events(text, held, paste=paste, around=around)
    wanted = _restorable(held)
    win_down = tuple(vk for vk in WIN_KEYS if vk in held)
    # `super_held` is True while the listener says a Super chord of ours is
    # firing, whether or not the key is still in the state table we can read.
    super_held = (paste or bool(win_down)) and _may_take_super_out()
    win_keys = WIN_KEYS if (paste and super_held) else win_down
    if win_keys and super_held:
        events = [_key_event(VK_MENU_MASK, 0, 0)]
        events += [_key_event(vk, 0, KEYEVENTF_KEYUP) for vk in win_keys]
        events += [_key_event(VK_MENU_MASK, 0, KEYEVENTF_KEYUP)]
        if paste:
            log("[WIN] a Super chord of ours is firing; took the Windows "
                "key out ahead of the paste")
        else:
            log("[WIN] the Windows key was down again at typing time; "
                "took it out before the words")
    else:
        events = list(_spoil_events())
    events += [_key_event(vk, 0, KEYEVENTF_KEYUP) for vk in CLEAR_FOR_TYPE]
    if paste:
        events += _unicode_events(around[0])
        events += _paste_key_events(insert=super_held or bool(win_down))
        events += _unicode_events(around[1])
    else:
        events += _unicode_events(text)
    if wanted:
        with _injected_lock:
            _injected_down.update(wanted)
        events += [_key_event(vk, 0, 0) for vk in wanted]
        events += _spoil_events()
    return events


def _paste_via_message() -> bool:
    """Paste by sending WM_PASTE to the focused control.

    UIPI blocks SendInput from a lower integrity level but SendMessage
    WM_PASTE is not synthetic input - it is a direct window message and
    is not blocked the same way. When the typed text is already on the
    clipboard, this is the fallback that actually reaches an elevated
    editor or terminal where Ctrl+V via SendInput is refused.
    """
    try:
        hwnd = focused_control()
        if not hwnd or not _user32.IsWindow(wintypes.HWND(hwnd)):
            return False
        # Only a control known to honour it. WM_PASTE to a browser or Electron
        # window succeeds as a message and does nothing, and claiming the
        # paste happened skipped the Ctrl+V that would have worked.
        if not _is_edit_control(hwnd):
            return False
        _clear_last_error()
        _send_message(hwnd, WM_PASTE, 0, 0)
        if _last_error() == ERROR_ACCESS_DENIED:
            return False        # a higher integrity level; the message was refused
        return True
    except Exception as e:
        log(f"[WIN] WM_PASTE failed: {e}")
        return False


def _type_via_sendinput(text: str) -> bool:
    """Last-resort typing through the synthetic keyboard.

    Blind the hotkey listener for the whole of this. Even though the batch is
    atomic, GetAsyncKeyState can still lag the events we just queued, and a
    16ms poll landing on a stale "keys up" reading ends the recording.
    """
    with _hotkeys_blinded():
        held = tuple(vk for vk in MODIFIERS
                     if _user32.GetAsyncKeyState(vk) & HELD_MASK)
        events = _atomic_type_events(text, held)
        _note(f"typed {len(text)} character(s) via SendInput")
        if _send(events):
            return True

        error = ctypes.get_last_error()
        log(f"[WIN] SendInput refused {len(text)} chars (error {error}); "
            f"falling back to the clipboard")
        if not copy_to_clipboard(text):
            return False
        # Try WM_PASTE via message first: it is not blocked by UIPI the
        # same way synthetic keystrokes are, so an elevated window that
        # refused Unicode injection can still be pasted into.
        if _paste_via_message():
            _note(f"pasted {len(text)} character(s) via WM_PASTE")
            return True
        paste_events = _atomic_type_events(text, held, paste=True)
        _note(f"pasted {len(text)} character(s) via SendInput")
        if _send(paste_events):
            return True
        # Even a synthetic paste can be blocked by UIPI. The text is
        # already on the clipboard, so the user can paste manually; log
        # that and report failure so the caller can notify.
        log("[WIN] both WM_PASTE and the synthetic paste were blocked; "
            "text left on clipboard")
        return False


def type_text(text: str) -> bool:
    """Type text into whatever is focused right now.

    Prefers a message to the focused edit control so held push-to-talk keys
    never touch the input stream. Falls back to one atomic SendInput batch,
    and to the clipboard when UIPI refuses synthetic input from a lower
    integrity level (an elevated editor or terminal).
    """
    if not text:
        return True
    # A tab or carriage return typed as a Unicode character is Tab or Enter to
    # the application: it moves focus or submits a chat box. Dictation has no
    # business sending either.
    text = _CONTROL_CHARS.sub(" ", text)
    # The Start menu holds the foreground against ordinary typing; close it
    # before either path so the words land where the user was speaking.
    if start_menu_in_front():
        dismiss_start_menu()
    if _insert_via_messages(text):
        # Message path never touches Super, but something else may still
        # have opened Start between words; keep the pill on top either way.
        raise_overlay()
        return True
    if _pastes_better():
        pasted = _paste_via_clipboard(text)
        if pasted is not None:
            raise_overlay()
            return pasted
    ok = _type_via_sendinput(text)
    raise_overlay()
    return ok


def _pastes_better() -> bool:
    """Whether the window being typed into is a browser engine."""
    for hwnd in (focused_control(), foreground_window()):
        if window_class_name(hwnd).startswith(BROWSER_CLASS_PREFIXES):
            return True
    return False


def _paste_readers() -> frozenset[int]:
    """The processes a paste keystroke sent now would reach.

    The focused control's as well as the window's: a WebView2 app (the new
    Teams and Outlook) shows its page in a child window that belongs to the
    browser process hosting it, and that is the process that reads.
    """
    pids = set()
    for hwnd in (foreground_window(), focused_control()):
        if not hwnd:
            continue
        try:
            pid = wintypes.DWORD()
            _user32.GetWindowThreadProcessId(wintypes.HWND(hwnd),
                                             ctypes.byref(pid))
            if pid.value:
                pids.add(int(pid.value))
        except Exception:
            pass
    return frozenset(pids)


def _paste_via_clipboard(text: str):
    """Paste text as one insertion and put the clipboard back after.

    None when the clipboard could not be borrowed (nothing was sent), so the
    caller types instead.

    The spaces at either end are typed, not pasted. Every live chunk after
    the first begins with the space that separates it from the words before
    it, and a rich editor - Teams, Outlook - turns pasted text into HTML,
    where a space at the start of the paste collapses to nothing. Live
    typing into Teams came out as "seeor,get any notificationsfrom this":
    each chunk's words intact, the space in front of it gone. A space
    typed as a key is just a space, in every editor.
    """
    body = text.strip(" ")
    if not body:
        return None                 # nothing but spaces: type them
    lead = text[:len(text) - len(text.lstrip(" "))]
    trail = text[len(text.rstrip(" ")):]
    try:
        from . import clipboard_win
    except Exception:
        return None

    def send_keys() -> bool:
        # Built only when it is sent: building it records the hotkey's
        # modifiers as pressed back on the user's behalf. The batch ignores
        # the text - a paste reads the clipboard.
        #
        # The listener is blinded for the keystroke, not for the wait that
        # follows it. Blinding the whole paste kept it from seeing the user
        # let go for as long as the app took to read - up to two seconds,
        # every live chunk - so the recording ran on past the release.
        with _hotkeys_blinded():
            held = tuple(vk for vk in MODIFIERS
                         if _user32.GetAsyncKeyState(vk) & HELD_MASK)
            return _send(_atomic_type_events("", held, paste=True,
                                             around=(lead, trail)))

    try:
        pasted = clipboard_win.paste(body, send_keys,
                                     readers=_paste_readers())
    except Exception as e:
        log(f"[WIN] paste failed, typing instead: {e}")
        return None
    if pasted is not None:
        _note(f"pasted {len(text)} character(s) via the clipboard")
    return pasted


def _utf16_units(ch: str):
    """UTF-16 code units for a character; astral chars need a surrogate pair."""
    # replace, not raise: a lone surrogate from a mangled transcript is not
    # worth an exception in the middle of typing someone's dictation.
    encoded = ch.encode("utf-16-le", errors="replace")
    return [int.from_bytes(encoded[i:i + 2], "little")
            for i in range(0, len(encoded), 2)]


CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002


def copy_to_clipboard(text: str) -> bool:
    """Put text on the clipboard through the Win32 API.

    Not clip.exe. That meant spawning a process for every copy, and it was
    being fed UTF-16 with no byte-order mark, which clip.exe reads as the
    console code page - so anything outside ASCII arrived as mojibake. The
    failure reports this carries are exactly the text that must survive
    intact.
    """
    try:
        kernel32, user32 = ctypes.windll.kernel32, ctypes.windll.user32
        # Declare the signatures. Without these ctypes assumes every function
        # returns a C int, so on 64-bit Windows the HGLOBAL from GlobalAlloc
        # and the pointer from GlobalLock are truncated to 32 bits and every
        # subsequent call is handed a bad handle - which is exactly why this
        # returned False on the first real Windows run.
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalLock.restype = wintypes.LPVOID
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HGLOBAL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]

        buffer = ctypes.create_unicode_buffer(text)
        size = ctypes.sizeof(buffer)

        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, size)
        if not handle:
            log(f"[WIN] GlobalAlloc failed: {ctypes.get_last_error()}")
            return False
        locked = kernel32.GlobalLock(handle)
        if not locked:
            log(f"[WIN] GlobalLock failed: {ctypes.get_last_error()}")
            kernel32.GlobalFree(handle)
            return False
        try:
            ctypes.memmove(locked, buffer, size)
        finally:
            kernel32.GlobalUnlock(handle)

        # Another process can hold the clipboard open; it is worth a retry
        # rather than losing the report over a moment's contention.
        opened = False
        for _ in range(10):
            if user32.OpenClipboard(None):
                opened = True
                break
            time.sleep(0.02)
        if not opened:
            log(f"[WIN] OpenClipboard failed: {ctypes.get_last_error()}")
            kernel32.GlobalFree(handle)
            return False
        try:
            user32.EmptyClipboard()
            # Ownership passes to the clipboard on success; freeing it after
            # that would be a double free.
            if not user32.SetClipboardData(CF_UNICODETEXT, handle):
                log(f"[WIN] SetClipboardData failed: {ctypes.get_last_error()}")
                kernel32.GlobalFree(handle)
                return False
        finally:
            user32.CloseClipboard()
        return True
    except Exception as e:
        log(f"[WIN] clipboard failed: {e}")
        return _copy_via_clip_exe(text)


def _copy_via_clip_exe(text: str) -> bool:
    """Fallback for a locked clipboard. utf-16 here carries its own BOM."""
    try:
        # CREATE_NO_WINDOW: clip.exe is a console app; without this a
        # windowed parent flashes a prompt on every clipboard fallback.
        proc = subprocess.run(
            ["clip.exe"], input=text.encode("utf-16"),
            capture_output=True, timeout=5, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        return proc.returncode == 0
    except Exception:
        return False


def _ps_literal(text: str) -> str:
    """Quote text for a PowerShell single-quoted string.

    Doubling the quote is the only escape such a string has. Without this an
    apostrophe ended the literal and the remainder of the message was parsed
    as code - so an error like "can't open device" silently produced no
    notification at all, and any text reaching here decided what ran.
    """
    flattened = " ".join(str(text).split())     # newlines would break the line
    return flattened.replace("'", "''")


def notify(title: str, message: str) -> None:
    """Best-effort desktop notification via PowerShell toast."""
    script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications,"
        " ContentType=WindowsRuntime] > $null;"
        "$t=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(0);"
        f"$t.GetElementsByTagName('text').Item(0).AppendChild("
        f"$t.CreateTextNode('{_ps_literal(title)}')) > $null;"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
        "'whisper-flow').Show([Windows.UI.Notifications.ToastNotification]::new($t))"
    )
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
    except Exception:
        print(f"[whisper-flow] {title}: {message}")

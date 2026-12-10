"""Own the hotkey's keys while it is held (Windows).

Live dictation types while the push-to-talk keys are physically down, and the
listener in hotkey_win can only *read* key state. So everything Windows does
with a held key happened anyway, and the typing path spent every chunk
fighting it: release Alt and press it back, take the Windows key out of the
state table, take it out again when key-repeat put it back, wrap each release
in a no-op key so it did not open Start or a menu bar, paste with
Shift+Insert because Ctrl+V was Win+Ctrl+V, blind the listener so it did not
read its own injections as the user letting go. Each of those was a fix for a
report, and each left a gap for the next one: Start opening mid-sentence,
Win+S opening Search, the sound menu, overtype mode, a recording ending at
the first word.

This module removes the cause instead. A low-level keyboard hook sees every
key event before Windows acts on it, and once a hotkey's keys are all down
it *owns* them:

- The key event that completes the chord is swallowed. Keys of the chord
  that Windows already saw go down are released in Windows once, wrapped in
  the no-op key so that release opens nothing.
- From then on every event of those keys - key-repeat included - is
  swallowed, until the user physically lets go of each one.

Windows therefore sees no hotkey key held for the whole dictation. Typed
text is plain text and Ctrl+V is a plain paste, and the listener reads the
user's real hands from here rather than from a state table the typing path
writes to. Nothing at all changes while no hotkey is complete: Win+E, Alt+Tab,
a lone Windows-key tap and every game keep working exactly as they did.

Why a separate process. A low-level hook's callback runs on the thread that
installed it, and Windows holds the whole desktop's input until it returns.
A Python callback needs the GIL, which the daemon's other threads hold for
seconds at a time - so in the daemon a hook would freeze the mouse and
keyboard (see hotkey_win). This process does nothing else: one thread runs
the hook and its message loop, one writes the state out, one waits for the
daemon to go away. Nothing holds the GIL long enough to matter.

Our own injected input is recognised by the tag system_win stamps on it and
passed through untouched. Every other event counts as the user's, including
input injected by other software, so a key remapper (PowerToys, AutoHotkey)
keeps working as a hotkey source.

Protocol, one line each, hex virtual-key codes:
    R            the hook is installed
    S 12,5b      the hotkey keys physically held, after every change
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

# Stamped on every event this app injects (system_win.INJECTED_TAG); the
# hook ignores those. Duplicated rather than imported: this process must not
# load system_win, which pulls in half of user32's setup for nothing.
INJECTED_TAG = 0x5748464C

VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN = 0x10, 0x11, 0x12, 0x5B, 0x5C
# Unassigned. Pressed around a release so the release is not a lone
# modifier tap: a lone Windows-key tap opens Start, a lone Alt tap the
# menu bar.
VK_MENU_MASK = 0xE8

# Both sides of a modifier are one key to a hotkey, exactly as the config
# names them. The low-level hook reports the sided codes.
_SIDES = {
    0xA0: VK_SHIFT, 0xA1: VK_SHIFT,
    0xA2: VK_CONTROL, 0xA3: VK_CONTROL,
    0xA4: VK_MENU, 0xA5: VK_MENU,
    VK_RWIN: VK_LWIN,
}


def normalize(vk: int) -> int:
    return _SIDES.get(vk, vk)


def encode_chords(chords) -> str:
    """The command-line form of a set of hotkeys: '12,5b;11,12,5b'."""
    return ";".join(",".join(f"{vk:x}" for vk in sorted(chord))
                    for chord in chords if chord)


def decode_chords(spec: str) -> list[frozenset[int]]:
    chords = []
    for part in spec.split(";"):
        keys = frozenset(normalize(int(vk, 16))
                         for vk in part.split(",") if vk.strip())
        if keys:
            chords.append(keys)
    return chords


def encode_state(keys) -> str:
    return "S " + ",".join(f"{vk:x}" for vk in sorted(keys))


def decode_state(line: str) -> frozenset[int] | None:
    if not line.startswith("S"):
        return None
    body = line[1:].strip()
    return frozenset(int(vk, 16) for vk in body.split(",") if vk)


class ChordGate:
    """What to do with each key event. No Win32 here, so it tests anywhere.

    `on_key` answers (swallow, release): whether to keep this event from
    Windows, and which keys - physical codes, as Windows saw them go down -
    to release in Windows now that a chord owns them.

    The hook can miss events: nothing reaches it while the secure desktop
    is up (Ctrl+Alt+Del, Win+L, a UAC prompt), and it may not be called
    while an elevated window is in front. `windows_has_down` - Windows' own
    key state, by physical code - is checked where a missed event would
    otherwise do harm, and `reset` forgets everything when the secure
    desktop has been up.
    """

    def __init__(self, chords, windows_has_down=None):
        self.chords = [frozenset(normalize(vk) for vk in c) for c in chords]
        self.watched = frozenset().union(*self.chords) if self.chords else (
            frozenset())
        self.down: set[int] = set()         # held by the user, normalised
        self.owned: set[int] = set()        # ours until physically let go
        self._physical: dict[int, int] = {}  # normalised -> code that went down
        self._windows_has_down = windows_has_down

    def reset(self) -> None:
        """Forget every key: their releases may never have been seen."""
        self.down.clear()
        self.owned.clear()
        self._physical.clear()

    def _in_windows(self, key: int) -> bool | None:
        check = self._windows_has_down
        if check is None:
            return None
        try:
            return bool(check(self._physical.get(key, key)))
        except Exception:
            return None

    def on_key(self, vk: int, up: bool) -> tuple[bool, list[int]]:
        key = normalize(vk)
        if key not in self.watched:
            return False, []
        if up:
            self.down.discard(key)
            self._physical.pop(key, None)
            if key in self.owned:
                self.owned.discard(key)
                if self._in_windows(key):
                    # Windows has it down after all: key-repeat reached it
                    # while the hook was not being called. Swallowing this
                    # release would leave it down for every app - a stuck
                    # Windows key makes every keystroke a shortcut - so it
                    # is released, masked, instead.
                    return True, [vk]
                return True, []
            return False, []
        if key in self.owned:
            return True, []                 # key-repeat of a held hotkey key
        self.down.add(key)
        self._physical.setdefault(key, vk)
        complete = [c for c in self.chords if c <= self.down]
        if complete:
            # A key the hook saw go down but never saw come up - the user let
            # go behind the secure desktop - would complete the chord on its
            # own the next time the rest is pressed. Not owned yet, so
            # Windows' own state is the truth for it.
            stale = {k for k in self.down - self.owned - {key}
                     if self._in_windows(k) is False}
            if stale:
                self.down -= stale
                for k in stale:
                    self._physical.pop(k, None)
                complete = [c for c in self.chords if c <= self.down]
        if not complete:
            return False, []
        newly = frozenset().union(*complete) - self.owned
        self.owned |= newly
        # This event is swallowed, so Windows never saw this key go down;
        # the others of the chord it did see, and they are released now.
        release = sorted(self._physical[k] for k in newly
                         if k != key and k in self._physical)
        return True, release


# --------------------------------------------------------------- the helper
def _run_hook(chords) -> int:
    """The helper process: hook, message loop, state out on stdout."""
    import ctypes
    import queue
    from ctypes import wintypes as w

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    WH_KEYBOARD_LL = 13
    LLKHF_UP = 0x80
    WM_QUIT = 0x0012
    WM_APP_RELEASE = 0x8001
    WM_APP_RESET = 0x8002
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    LRESULT = ctypes.c_ssize_t

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [("vkCode", w.DWORD), ("scanCode", w.DWORD),
                    ("flags", w.DWORD), ("time", w.DWORD),
                    ("dwExtraInfo", ctypes.c_size_t)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", w.WORD), ("wScan", w.WORD), ("dwFlags", w.DWORD),
                    ("time", w.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", w.LONG), ("dy", w.LONG), ("mouseData", w.DWORD),
                    ("dwFlags", w.DWORD), ("time", w.DWORD),
                    ("dwExtraInfo", ctypes.c_size_t)]

    class _U(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", w.DWORD), ("u", _U)]

    HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, w.WPARAM, w.LPARAM)
    user32.SetWindowsHookExW.restype = w.HHOOK
    user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC,
                                         w.HINSTANCE, w.DWORD]
    user32.CallNextHookEx.restype = LRESULT
    user32.CallNextHookEx.argtypes = [w.HHOOK, ctypes.c_int, w.WPARAM,
                                      w.LPARAM]
    user32.UnhookWindowsHookEx.argtypes = [w.HHOOK]
    user32.GetMessageW.argtypes = [ctypes.POINTER(w.MSG), w.HWND, w.UINT,
                                   w.UINT]
    user32.PostThreadMessageW.argtypes = [w.DWORD, w.UINT, w.WPARAM,
                                          w.LPARAM]
    user32.SendInput.restype = w.UINT
    user32.SendInput.argtypes = [w.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    kernel32.GetModuleHandleW.restype = w.HMODULE
    kernel32.GetModuleHandleW.argtypes = [w.LPCWSTR]
    kernel32.GetStdHandle.restype = w.HANDLE
    kernel32.GetStdHandle.argtypes = [w.DWORD]
    kernel32.WriteFile.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD,
                                   ctypes.POINTER(w.DWORD), ctypes.c_void_p]
    kernel32.ReadFile.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD,
                                  ctypes.POINTER(w.DWORD), ctypes.c_void_p]

    # The pipes the daemon gave us, by their Win32 handles. A windowed
    # frozen build has no sys.stdout or sys.stdin to use (see hud.py), but
    # the handles the daemon passed are there all the same.
    STD_INPUT, STD_OUTPUT, STD_ERROR = -10 & 0xFFFFFFFF, -11 & 0xFFFFFFFF, (
        -12 & 0xFFFFFFFF)

    def write_handle(which, text: str) -> bool:
        handle = kernel32.GetStdHandle(which)
        data = text.encode("utf-8")
        done = w.DWORD()
        return bool(handle and kernel32.WriteFile(
            handle, data, len(data), ctypes.byref(done), None))

    def complain(text: str) -> None:
        write_handle(STD_ERROR, text + "\n")

    # High priority, so a busy machine never keeps the desktop's input
    # waiting on this callback. The process sleeps in GetMessage except for
    # the microseconds each key event takes, so this costs nothing else.
    try:
        kernel32.GetCurrentProcess.restype = w.HANDLE
        kernel32.SetPriorityClass.argtypes = [w.HANDLE, w.DWORD]
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x80)
    except Exception:
        pass

    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    gate = ChordGate(chords, windows_has_down=lambda vk: bool(
        user32.GetAsyncKeyState(vk) & 0x8000))
    out: queue.Queue = queue.Queue()
    releases: list[int] = []
    releases_lock = threading.Lock()
    thread_id = kernel32.GetCurrentThreadId()

    def writer():
        while True:
            line = out.get()
            if line is None:
                return
            if not write_handle(STD_OUTPUT, line + "\n"):
                # Nobody is listening: the daemon is gone.
                user32.PostThreadMessageW(thread_id, WM_QUIT, 0, 0)
                return

    def watch_parent():
        # The daemon holds our stdin; when it goes, so do we.
        handle = kernel32.GetStdHandle(STD_INPUT)
        buffer = ctypes.create_string_buffer(256)
        got = w.DWORD()
        while handle and kernel32.ReadFile(handle, buffer, 256,
                                           ctypes.byref(got), None):
            if not got.value:
                break
        user32.PostThreadMessageW(thread_id, WM_QUIT, 0, 0)

    def key(vk, up):
        return INPUT(type=INPUT_KEYBOARD, u=_U(ki=KEYBDINPUT(
            wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP if up else 0, time=0,
            dwExtraInfo=INJECTED_TAG)))

    def send_releases():
        with releases_lock:
            pending = releases[:]
            releases.clear()
        if not pending:
            return
        events = ([key(VK_MENU_MASK, False)]
                  + [key(vk, True) for vk in pending]
                  + [key(VK_MENU_MASK, True)])
        array = (INPUT * len(events))(*events)
        user32.SendInput(len(events), array, ctypes.sizeof(INPUT))

    def watch_desktop():
        """Reset the gate after the secure desktop has had the input.

        Ctrl+Alt+Del, Win+L and UAC prompts switch the input desktop, and
        no hook sees a key while they have it - including the user letting
        go of the hotkey. Without this the helper would go on reporting a
        hold that ended behind it, and the dictation with it.
        """
        DESKTOP_READOBJECTS = 0x0001
        user32.OpenInputDesktop.restype = w.HANDLE
        user32.OpenInputDesktop.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        user32.CloseDesktop.argtypes = [w.HANDLE]
        user32.GetUserObjectInformationW.argtypes = [
            w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD,
            ctypes.POINTER(w.DWORD)]
        name = ctypes.create_unicode_buffer(64)
        away = False
        while True:
            time.sleep(0.25)
            here = False
            desktop = user32.OpenInputDesktop(0, False, DESKTOP_READOBJECTS)
            if desktop:
                try:
                    needed = w.DWORD()
                    if user32.GetUserObjectInformationW(
                            desktop, 2, name, ctypes.sizeof(name),
                            ctypes.byref(needed)):      # UOI_NAME
                        here = name.value.lower() == "default"
                finally:
                    user32.CloseDesktop(desktop)
            if not here:
                away = True
            elif away:
                away = False
                user32.PostThreadMessageW(thread_id, WM_APP_RESET, 0, 0)

    def callback(code, wparam, lparam):
        if code == 0:
            try:
                info = ctypes.cast(
                    lparam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                if info.dwExtraInfo != INJECTED_TAG:
                    before = frozenset(gate.down)
                    swallow, release = gate.on_key(
                        info.vkCode, bool(info.flags & LLKHF_UP))
                    if release:
                        # Sent from the message loop, after this returns:
                        # input injected from inside the hook would arrive
                        # in the middle of the event being decided.
                        with releases_lock:
                            releases.extend(release)
                        user32.PostThreadMessageW(thread_id, WM_APP_RELEASE,
                                                  0, 0)
                    if gate.down != before:
                        out.put_nowait(encode_state(gate.down))
                    if swallow:
                        return 1
            except Exception:
                pass                        # never let input stall on us
        return user32.CallNextHookEx(None, code, wparam, lparam)

    proc = HOOKPROC(callback)               # kept referenced for the hook
    hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, proc,
                                    kernel32.GetModuleHandleW(None), 0)
    if not hook:
        complain(f"SetWindowsHookExW failed ({ctypes.get_last_error()})")
        return 1
    threading.Thread(target=writer, daemon=True).start()
    threading.Thread(target=watch_parent, daemon=True).start()
    threading.Thread(target=watch_desktop, daemon=True).start()
    out.put_nowait("R")
    msg = w.MSG()
    try:
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_APP_RELEASE:
                send_releases()
            elif msg.message == WM_APP_RESET:
                if gate.down:
                    gate.reset()
                    out.put_nowait(encode_state(gate.down))
                    complain("the secure desktop had the keyboard; "
                             "forgot the keys held before it")
    finally:
        user32.UnhookWindowsHookEx(hook)
        out.put_nowait(None)
    return 0


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--keyhook":
        args = args[1:]
    chords = decode_chords(args[0]) if args else []
    if not chords:
        if sys.stderr is not None:      # None in a windowed frozen build
            sys.stderr.write("no hotkeys to own\n")
        return 2
    return _run_hook(chords)


# ------------------------------------------------- the daemon's side of it
# How long the helper has to install its hook before the listener stops
# waiting for it (it keeps polling meanwhile, so nothing is lost).
READY_TIMEOUT_S = 10.0


def helper_command(spec: str) -> tuple[list[str], dict | None]:
    """How to start the helper: the frozen app told to be it, or this file."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--keyhook", spec], None
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (package_root, env.get("PYTHONPATH")) if p)
    return [sys.executable, "-m", "whisper_flow.keyhook_win", spec], env


class KeyHook:
    """The helper process, seen from the daemon: what the user is holding."""

    def __init__(self, chords, log=None):
        self._spec = encode_chords(chords)
        self._log = log or (lambda message: None)
        self._process = None
        self._ready = threading.Event()
        self._state: frozenset[int] = frozenset()
        self._changed_at = 0.0

    def start(self) -> bool:
        if not self._spec:
            return False
        command, env = helper_command(self._spec)
        try:
            self._process = subprocess.Popen(
                command, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            self._log(f"[KEYHOOK] could not start the key helper: {e}")
            return False
        threading.Thread(target=self._read, daemon=True,
                         name="whisper-flow-keyhook").start()
        threading.Thread(target=self._read_errors, daemon=True,
                         name="whisper-flow-keyhook-err").start()
        return True

    def _read(self) -> None:
        process = self._process
        for raw in process.stdout:
            line = raw.decode("ascii", "replace").strip()
            if line == "R":
                self._ready.set()
                self._log("[KEYHOOK] the hotkey's keys are owned while it "
                          "is held")
                continue
            state = decode_state(line)
            if state is not None:
                self._state = state
                self._changed_at = time.monotonic()
        self._ready.clear()
        self._state = frozenset()
        self._log(f"[KEYHOOK] the key helper exited "
                  f"(code {process.poll()}); reading key state instead")

    def _read_errors(self) -> None:
        for raw in self._process.stderr:
            line = raw.decode("utf-8", "replace").strip()
            if line:
                self._log(f"[KEYHOOK] {line}")

    def exited(self) -> bool:
        """True once a helper that was started has gone."""
        process = self._process
        return process is None or process.poll() is not None

    def usable(self) -> bool:
        process = self._process
        return bool(process and process.poll() is None
                    and self._ready.is_set())

    def wait_ready(self, timeout: float = READY_TIMEOUT_S) -> bool:
        return self._ready.wait(timeout)

    @property
    def state(self) -> frozenset[int]:
        return self._state

    @property
    def changed_at(self) -> float:
        return self._changed_at

    def stop(self) -> None:
        process, self._process = self._process, None
        self._ready.clear()
        if not process:
            return
        try:
            process.stdin.close()           # the helper exits on EOF
            process.wait(timeout=2)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=2)
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())

"""Tests that only mean anything on real Windows.

Everywhere else the Windows modules are exercised with ctypes.WinDLL stubbed,
which proves the Python logic and nothing about the Win32 calls underneath.
These run on a windows-latest runner and touch the real thing: the clipboard,
the key-state API, the version query, and the overlay process.

The clipboard in the failure reports shipped broken because the only tests
covering it were mocks of a method that did not exist. This file is the
answer to that.
"""

import os
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32",
                                reason="exercises real Win32 APIs")


# --------------------------------------------------------------- clipboard
def test_the_clipboard_really_round_trips():
    from whisper_flow import system_win

    text = "whisper-flow ❌ report → mic gave nothing (can't open device)"
    assert system_win.copy_to_clipboard(text) is True
    assert _read_clipboard() == text


def test_the_clipboard_handles_a_large_report():
    """Failure reports carry 120 log lines; nothing may be truncated."""
    from whisper_flow import system_win

    text = "\n".join(f"{i:04d} some log line with detail" for i in range(400))
    assert system_win.copy_to_clipboard(text) is True
    assert _read_clipboard() == text


def test_system_manager_reaches_the_windows_clipboard(tmp_path):
    """The exact call the daemon makes when reporting a failure."""
    from whisper_flow.config import Config
    from whisper_flow.system import SystemManager

    manager = SystemManager(Config(config_dir=tmp_path))
    text = "report from SystemManager ✅"
    assert manager.copy_to_clipboard(text) is True
    assert _read_clipboard() == text


# ------------------------------------------------- paste, then put it back
def _paste_and_read(text, timeout=2.0):
    """Paste through the real clipboard, read by another thread like an app."""
    import threading

    from whisper_flow import clipboard_win

    got = []

    def ctrl_v():
        reader = threading.Thread(target=lambda: got.append(_read_clipboard()))
        reader.start()
        return True

    result = clipboard_win.paste(text, ctrl_v, timeout=timeout)
    return result, got


def test_a_paste_hands_over_the_text_and_puts_the_clipboard_back():
    from whisper_flow import clipboard_win, system_win

    assert system_win.copy_to_clipboard("what the user had copied ✂")
    result, got = _paste_and_read(" that we are testing")
    assert result is True
    assert got == [" that we are testing"]
    time.sleep(clipboard_win.RESTORE_AFTER_S + 0.5)
    assert _read_clipboard() == "what the user had copied ✂"


def test_back_to_back_pastes_restore_the_users_copy_not_a_chunk():
    from whisper_flow import clipboard_win, system_win

    assert system_win.copy_to_clipboard("the user's own")
    for chunk in ("one", " two", " three"):
        result, got = _paste_and_read(chunk)
        assert (result, got) == (True, [chunk])
    time.sleep(clipboard_win.RESTORE_AFTER_S + 0.5)
    assert _read_clipboard() == "the user's own"


def test_something_copied_meanwhile_is_not_overwritten():
    from whisper_flow import clipboard_win, system_win

    assert system_win.copy_to_clipboard("before")
    assert _paste_and_read("chunk")[0] is True
    assert system_win.copy_to_clipboard("copied during the dictation")
    time.sleep(clipboard_win.RESTORE_AFTER_S + 0.5)
    assert _read_clipboard() == "copied during the dictation"


def test_a_paste_nothing_reads_is_reported():
    from whisper_flow import clipboard_win, system_win

    assert system_win.copy_to_clipboard("before")
    assert clipboard_win.paste("unread", lambda: True, timeout=0.3) is False
    clipboard_win.paster().flush()


def _read_clipboard(hwnd=None) -> str:
    """Read CF_UNICODETEXT back.

    The signatures matter as much here as in the code under test: without
    them ctypes truncates the 64-bit handle from GetClipboardData to an int
    and this reads nothing back - which is exactly how this helper first
    reported an empty clipboard for text that had been copied correctly.
    """
    import ctypes
    import ctypes.wintypes as wintypes

    CF_UNICODETEXT = 13
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]

    if not user32.OpenClipboard(hwnd):
        return ""
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        locked = kernel32.GlobalLock(handle)
        if not locked:
            return ""
        try:
            return ctypes.c_wchar_p(locked).value or ""
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def test_a_refused_reader_leaves_the_text_for_the_app():
    """What the reader check relies on: an owner that does not render for one
    reader is asked again by the next. A clipboard monitor is given nothing,
    and the app reading after it still gets the text."""
    import ctypes
    import ctypes.wintypes as wintypes
    import threading

    from whisper_flow import clipboard_win, system_win

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    user32.DestroyWindow.argtypes = [wintypes.HWND]

    assert system_win.copy_to_clipboard("before")
    paster = clipboard_win.paster()
    got = []

    def keystroke():
        def reader():
            window = user32.CreateWindowExW(
                0, "STATIC", None, 0, 0, 0, 0, 0,
                wintypes.HWND(-3), None, None, None)      # message-only
            try:
                got.append(_read_clipboard(window))       # not the app
                paster._readers = None                    # now the app reads
                got.append(_read_clipboard(window))
            finally:
                user32.DestroyWindow(window)

        thread = threading.Thread(target=reader)
        thread.start()
        thread.join(5)
        return True

    # A process id nobody has: this test's own reads are the monitor's.
    result = clipboard_win.paste("hello", keystroke, timeout=1.0,
                                 readers={0x7FFFFFF0})
    paster.flush()
    assert got == ["", "hello"]
    assert result is True


# ------------------------------------------------- the key helper owns it
VK_LWIN, VK_LMENU, VK_MENU = 0x5B, 0xA4, 0x12


def _hand(vk, up=False):
    """A key event as the user's hand makes it: no tag of ours on it."""
    from whisper_flow import system_win

    return system_win.INPUT(
        type=system_win.INPUT_KEYBOARD,
        union=system_win._INPUTunion(ki=system_win.KEYBDINPUT(
            wVk=vk, wScan=0,
            dwFlags=system_win.KEYEVENTF_KEYUP if up else 0,
            time=0, dwExtraInfo=0)))


def _press(*events):
    import ctypes

    from whisper_flow import system_win

    array = (system_win.INPUT * len(events))(*events)
    sent = system_win._user32.SendInput(len(events), array,
                                        ctypes.sizeof(system_win.INPUT))
    assert sent == len(events)


def _windows_has_down(vk) -> bool:
    import ctypes

    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def _until(predicate, timeout=3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _let_go():
    """Leave the runner's keyboard as we found it, whatever happened."""
    from whisper_flow import system_win

    system_win._send([system_win._key_event(system_win.VK_MENU_MASK, 0, 0),
                      system_win._key_event(VK_LMENU, 0,
                                            system_win.KEYEVENTF_KEYUP),
                      system_win._key_event(VK_LWIN, 0,
                                            system_win.KEYEVENTF_KEYUP),
                      system_win._key_event(system_win.VK_MENU_MASK, 0,
                                            system_win.KEYEVENTF_KEYUP)])
    if system_win.start_menu_in_front():
        system_win.dismiss_start_menu()


def test_the_key_helper_owns_a_held_hotkey():
    """Win+Alt held: Windows sees neither key down, key-repeat included,
    while the helper still reports the user's hands exactly."""
    from whisper_flow import system_win
    from whisper_flow.keyhook_win import KeyHook

    hook = KeyHook([frozenset({VK_LWIN, VK_MENU})], log=print)
    assert hook.start()
    try:
        assert hook.wait_ready(30), "the key helper never installed its hook"
        _press(_hand(VK_LWIN))
        assert _until(lambda: hook.state == {VK_LWIN})
        # Not a hotkey yet: Windows sees the Windows key, as it always would.
        assert _windows_has_down(VK_LWIN)

        _press(_hand(VK_LMENU))
        assert _until(lambda: hook.state == {VK_LWIN, VK_MENU})
        assert _until(lambda: not _windows_has_down(VK_LWIN)
                      and not _windows_has_down(VK_MENU)), (
            "Windows still has the hotkey's keys down")

        for _ in range(3):                  # key-repeat
            _press(_hand(VK_LWIN), _hand(VK_LMENU))
        time.sleep(0.1)
        assert not _windows_has_down(VK_LWIN)
        assert not _windows_has_down(VK_MENU)

        _press(_hand(VK_LMENU, up=True))
        assert _until(lambda: hook.state == {VK_LWIN})
        _press(_hand(VK_LWIN, up=True))
        assert _until(lambda: hook.state == frozenset())
        time.sleep(0.3)
        assert not system_win.start_menu_in_front(), (
            "letting go of the hotkey opened Start")
    finally:
        hook.stop()
        _let_go()


def test_the_key_helper_goes_when_the_daemon_does():
    from whisper_flow.keyhook_win import KeyHook

    hook = KeyHook([frozenset({VK_LWIN, VK_MENU})])
    assert hook.start()
    process = hook._process
    assert hook.wait_ready(30)
    hook.stop()
    assert process.poll() is not None


def test_live_words_land_whole_while_the_hotkey_is_held(monkeypatch):
    """End to end on a real window: the listener and its helper, Win+Alt
    held, three live chunks typed through SendInput into an edit box. Every
    character arrives, in order, and Windows never sees the hotkey."""
    import ctypes
    import ctypes.wintypes as wintypes
    import threading

    from whisper_flow import hotkey_win, system_win

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG),
                                   wintypes.HWND, wintypes.UINT, wintypes.UINT]
    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.SendMessageW.restype = ctypes.c_ssize_t
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                    wintypes.WPARAM, ctypes.c_ssize_t]
    user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT,
                                          wintypes.WPARAM, wintypes.LPARAM]

    made, ready = {}, threading.Event()

    def window_thread():
        made["hwnd"] = user32.CreateWindowExW(
            0, "EDIT", "", 0x10CF0000 | 0x0080,   # overlapped, visible
            100, 100, 600, 120, None, None, None, None)
        made["thread"] = kernel32.GetCurrentThreadId()
        ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        user32.DestroyWindow(made["hwnd"])

    threading.Thread(target=window_thread, daemon=True).start()
    assert ready.wait(5) and made["hwnd"]

    def text_in_box() -> str:
        buffer = ctypes.create_unicode_buffer(512)
        user32.SendMessageW(made["hwnd"], 0x000D, 512,
                            ctypes.addressof(buffer))      # WM_GETTEXT
        return buffer.value

    listener = hotkey_win.WinHotkeyListener()
    pressed = threading.Event()
    listener.register_hotkey("transcribe", "super+alt", pressed.set,
                             lambda: None)
    listener.start()
    try:
        assert listener._hook is not None, "no key helper was started"
        assert listener._hook.wait_ready(30), "the key helper never came up"
        assert system_win.focus_window(made["hwnd"])

        _press(_hand(VK_LWIN))
        _press(_hand(VK_LMENU))
        assert pressed.wait(3), "the hotkey did not fire"
        assert _until(hotkey_win.hook_owns_hold)

        # Through the synthetic keyboard, which is what every app that is
        # not a native edit box gets.
        monkeypatch.setattr(system_win, "_insert_via_messages",
                            lambda text: False)
        monkeypatch.setattr(system_win, "_pastes_better", lambda: False)
        for chunk in ("hello", " there", " world"):
            assert system_win.type_text(chunk)
            _press(_hand(VK_LWIN), _hand(VK_LMENU))      # key-repeat
        assert _until(lambda: text_in_box() == "hello there world"), (
            f"the box holds {text_in_box()!r}")
        assert not _windows_has_down(VK_LWIN)
        assert not _windows_has_down(VK_MENU)
        assert not system_win.start_menu_in_front()

        _press(_hand(VK_LMENU, up=True), _hand(VK_LWIN, up=True))
        assert _until(lambda: not hotkey_win.hook_owns_hold())
        time.sleep(0.3)
        assert not system_win.start_menu_in_front(), (
            "letting go of the hotkey opened Start")
    finally:
        listener.stop()
        _let_go()
        user32.PostThreadMessageW(made["thread"], 0x0012, 0, 0)   # WM_QUIT


# ------------------------------------------------------------- key state
def test_key_state_can_be_read_without_a_hook():
    """The listener polls rather than hooking; prove the call works."""
    from whisper_flow.hotkey_win import WinHotkeyListener

    listener = WinHotkeyListener()
    state = listener._user32.GetAsyncKeyState(0x11)     # ctrl
    assert isinstance(state, int)
    # Nothing is held on a runner, so nothing should read as down.
    assert listener._held() == set()


def test_every_configured_hotkey_maps_to_real_virtual_keys():
    from whisper_flow.config import default_hotkeys
    from whisper_flow.hotkey_win import WinHotkeyListener

    for combination in default_hotkeys().values():
        codes = WinHotkeyListener.parse_keys(combination)
        assert codes, f"{combination} parsed to nothing on Windows"
        assert len(codes) == len(combination.split("+"))


# --------------------------------------------------------------- platform
def test_the_build_number_is_real():
    """windows_build() returns 0 on failure, which would disable the blur."""
    from whisper_flow import blur_win

    assert blur_win.windows_build() > 0


def test_the_windows_modules_import_without_the_linux_ones():
    import whisper_flow.blur_win          # noqa: F401
    import whisper_flow.hotkey_win        # noqa: F401
    import whisper_flow.system_win        # noqa: F401

    for absent in ("evdev", "pynput"):
        assert absent not in sys.modules


# ---------------------------------------------------------------- overlay
def test_the_overlay_starts_and_stops():
    """It is spawned on the path that begins a recording, so it must run."""
    env = dict(os.environ, WHISPER_FLOW_HUD_LEVEL_FILE="")
    process = subprocess.Popen(
        [sys.executable, "-m", "whisper_flow.hud_app"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        time.sleep(4)
        assert process.poll() is None, (
            f"overlay exited early:\n{process.communicate()[0]}")
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


# The resident overlay, driven by the daemon's own supervisor: the pill has to
# be on screen - visible, uncloaked, on a monitor, drawn - on every press, and
# come back from whatever left the process running and the window unseen.
@pytest.fixture
def overlay(monkeypatch):
    from whisper_flow import hud as hud_module
    messages = []
    monkeypatch.setattr(hud_module, "log", messages.append)
    monkeypatch.setattr(hud_module, "HEARTBEAT_S", 3600.0)
    supervisor = hud_module.HUD()
    supervisor.messages = messages
    supervisor.start_health_checks()
    supervisor.prewarm()
    assert supervisor.wait_ready(90) or _until(
        lambda: supervisor.wait_ready(0), 30), (
        f"the overlay never got ready: {messages}")
    yield supervisor
    supervisor.shutdown()


def _process_tree(pid):
    """`pid` and every process descended from it.

    A venv's python.exe is a launcher that runs the real interpreter as its
    child, so in a source run the overlay's window belongs to a process the
    supervisor never started directly. The frozen app has no launcher.
    """
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260)]

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)    # PROCESS
    parents = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            parents[entry.th32ProcessID] = entry.th32ParentProcessID
            ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    tree = {pid}
    grew = True
    while grew:
        grew = False
        for child, parent in parents.items():
            if parent in tree and child not in tree and child != parent:
                tree.add(child)
                grew = True
    return tree


def _overlay_window(pid):
    """The overlay's HWND, found the way any other program would."""
    import ctypes
    user32 = ctypes.windll.user32
    found = []
    tree = _process_tree(pid)

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def each(hwnd, _):
        owner = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd),
                                        ctypes.byref(owner))
        if owner.value in tree:
            buf = ctypes.create_unicode_buffer(64)
            user32.GetWindowTextW(ctypes.c_void_p(hwnd), buf, 64)
            if buf.value == "whisper-flow-hud":
                found.append(hwnd)
        return True

    user32.EnumWindows(each, None)
    return found[0] if found else None


def _on_screen(hwnd):
    import ctypes
    user32 = ctypes.windll.user32
    user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
    user32.MonitorFromRect.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    user32.MonitorFromRect.restype = ctypes.c_void_p
    rect = (ctypes.c_long * 4)()
    user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect))
    return bool(user32.IsWindowVisible(ctypes.c_void_p(hwnd))
                and user32.MonitorFromRect(ctypes.byref(rect), 0))


def _recording(tmp_path, n):
    level = tmp_path / f"rec{n}.levels"
    level.write_bytes(b"")
    return str(level)


def test_the_pill_is_really_on_screen_on_every_press(overlay, tmp_path):
    first = overlay._process
    for n in range(5):
        level = _recording(tmp_path, n)
        overlay.prepare(level_file=level)
        overlay.show(level_file=level)
        assert overlay._ping(overlay._process, 10) == "ok", (
            f"press {n}: {overlay.messages}")
        hwnd = _overlay_window(overlay._process.pid)
        assert hwnd and _on_screen(hwnd), f"press {n}: the pill is not up"
        overlay.processing(level)
        overlay.hide()
        os.unlink(level)
        assert _until(lambda: not _on_screen(hwnd), 5), (
            f"press {n}: the pill stayed up")
    # Asked of this supervisor, not of the log: the log function is the
    # module's, shared by every supervisor in the process, and one left
    # behind by an earlier test logs its own "replacing it" into this list.
    assert overlay._process is first and not overlay._replaced, (
        overlay.messages)


def test_a_pill_hidden_behind_the_overlays_back_comes_back(overlay, tmp_path):
    import ctypes
    user32 = ctypes.windll.user32
    user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
    level = _recording(tmp_path, 0)
    overlay.show(level_file=level)
    assert overlay._ping(overlay._process, 10) == "ok", overlay.messages
    hwnd = _overlay_window(overlay._process.pid)
    user32.ShowWindow(ctypes.c_void_p(hwnd), 0)         # SW_HIDE, from outside
    assert _until(lambda: _on_screen(hwnd), 3), "gone for the recording"
    overlay.hide()
    level = _recording(tmp_path, 1)
    overlay.show(level_file=level)
    assert overlay._ping(overlay._process, 10) == "ok", overlay.messages
    assert _on_screen(_overlay_window(overlay._process.pid))


@pytest.mark.parametrize("how", [2, 6, 7, 11])
def test_nothing_can_minimise_the_pill(overlay, tmp_path, how):
    """Windows 11 minimises the windows of a monitor that is unplugged, and
    GDK paints nothing in a minimised window."""
    import ctypes
    user32 = ctypes.windll.user32
    user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
    overlay.show(level_file=_recording(tmp_path, 0))
    assert overlay._ping(overlay._process, 10) == "ok", overlay.messages
    hwnd = _overlay_window(overlay._process.pid)
    pill = _size(hwnd)
    user32.ShowWindow(ctypes.c_void_p(hwnd), how)
    assert _until(lambda: not user32.IsIconic(ctypes.c_void_p(hwnd))
                  and _size(hwnd) == pill, 3)
    assert overlay._ping(overlay._process, 10) == "ok", overlay.messages


def test_a_pill_window_can_go_and_leave_the_process_well():
    """The hook that refuses a minimise belongs to the thread. Collected with
    the window that asked for it, it crashed the next window to open."""
    code = (
        "import gc;"
        "from whisper_flow import hud_app as h;"
        "from gi.repository import GLib;"
        "h.Gtk.init();"
        "turn = lambda: [GLib.MainContext.default().iteration(False)"
        " for _ in range(200)];"
        "win = h.HudWindow('', None, resident=True); win.realize();"
        "turn(); win.destroy(); del win; gc.collect(); turn();"
        "win = h.Gtk.Window(); win.present(); turn(); win.minimize(); turn();"
        "win.destroy(); turn(); print('LIVED', len(h._CBT), flush=True)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=60, check=False)
    assert "LIVED 1" in done.stdout and done.returncode == 0, (
        f"{done.returncode:#x}\n{done.stdout}{done.stderr}")


def test_a_frozen_overlay_is_replaced_and_the_pill_shown(overlay, tmp_path,
                                                        monkeypatch):
    """Suspended outright - main loop, pipe reader, everything - the way a
    hung overlay looks from outside. It used to take orders into a pipe for
    the rest of the session."""
    import ctypes
    from whisper_flow import hud as hud_module
    monkeypatch.setattr(hud_module, "SHOW_CONFIRM_S", 1.5)
    frozen = overlay._process
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    ctypes.windll.ntdll.NtSuspendProcess.argtypes = [ctypes.c_void_p]
    suspended = []
    for pid in _process_tree(frozen.pid):  # the launcher and the interpreter
        handle = kernel32.OpenProcess(0x0800, False, pid)  # SUSPEND_RESUME
        if handle:
            try:
                ctypes.windll.ntdll.NtSuspendProcess(handle)
                suspended.append(pid)
            finally:
                kernel32.CloseHandle(handle)
    assert suspended, "could not open the overlay to suspend it"
    level = _recording(tmp_path, 0)
    began = time.monotonic()
    overlay.show(level_file=level)
    assert time.monotonic() - began < 2, "the show waited on a frozen overlay"
    assert _until(lambda: overlay._process is not None
                  and overlay._process is not frozen, 30), overlay.messages
    assert _until(lambda: overlay.wait_ready(0), 90), overlay.messages
    assert _until(lambda: (hwnd := _overlay_window(overlay._process.pid))
                  and _on_screen(hwnd), 30), (
        f"the replacement never showed the pill: {overlay.messages}")
    assert any("did not answer" in m for m in overlay.messages)
    assert _until(lambda: frozen.poll() is not None, 10), (
        "the frozen overlay was left running")


def _size(hwnd):
    import ctypes
    rect = (ctypes.c_long * 4)()
    ctypes.windll.user32.GetWindowRect(ctypes.c_void_p(hwnd),
                                       ctypes.byref(rect))
    return rect[2] - rect[0], rect[3] - rect[1]


def test_the_pill_is_its_own_width_again_after_a_wide_label(overlay, tmp_path):
    """Unplug a monitor and the microphone changes with it: a wide "Mic: ..."
    label, then a dictation. GDK's layout never shrinks a window below the
    size it finds it at, so the recording could keep the label's width.

    Pressed while the label is up, while it fades, and once it is gone.
    """
    level = _recording(tmp_path, 0)
    overlay.show(level_file=level)
    assert overlay._ping(overlay._process, 10) == "ok", overlay.messages
    hwnd = _overlay_window(overlay._process.pid)
    time.sleep(0.5)
    pill = _size(hwnd)
    overlay.hide()
    assert _until(lambda: not _on_screen(hwnd), 5)
    seen = {}
    for n, wait in enumerate((0.05, 0.6, 3.05, 4.5), start=1):
        overlay.toast("Mic: Microphone Array (Realtek(R) Audio) on the dock")
        assert _until(lambda: _size(hwnd)[0] > pill[0], 3), (
            f"the label never widened the pill: {_size(hwnd)}")
        time.sleep(wait)
        level = _recording(tmp_path, n)
        overlay.show(level_file=level)
        time.sleep(0.8)
        seen[wait] = _size(hwnd)
        overlay.hide()
        assert _until(lambda: not _on_screen(hwnd), 5)
    assert set(seen.values()) == {pill}, f"pill {pill}, after a label {seen}"


def test_the_pill_loses_the_stop_tabs_height(overlay, tmp_path):
    """The same shrink, the other way: the tab goes when processing starts."""
    level = _recording(tmp_path, 0)
    overlay.show(level_file=level)
    assert overlay._ping(overlay._process, 10) == "ok", overlay.messages
    hwnd = _overlay_window(overlay._process.pid)
    time.sleep(0.5)
    pill = _size(hwnd)
    overlay.hide()
    assert _until(lambda: not _on_screen(hwnd), 5)
    level = _recording(tmp_path, 1)
    overlay.show(level_file=level, stop_button=True)
    assert _until(lambda: _size(hwnd)[1] > pill[1], 3), _size(hwnd)
    overlay.processing(level)
    assert _until(lambda: _size(hwnd) == pill, 3), (
        f"pill {pill}, processing {_size(hwnd)}")


def test_a_size_forced_from_outside_does_not_stick(overlay, tmp_path):
    """What a display change does: the window is resized behind the pill."""
    import ctypes
    user32 = ctypes.windll.user32
    level = _recording(tmp_path, 0)
    overlay.show(level_file=level)
    assert overlay._ping(overlay._process, 10) == "ok", overlay.messages
    hwnd = _overlay_window(overlay._process.pid)
    time.sleep(0.5)
    pill = _size(hwnd)
    NOMOVE_NOZORDER_NOACTIVATE = 0x2 | 0x4 | 0x10
    user32.SetWindowPos(ctypes.c_void_p(hwnd), None, 0, 0,
                        pill[0] * 2, pill[1], NOMOVE_NOZORDER_NOACTIVATE)
    time.sleep(0.5)
    assert _size(hwnd) == pill


def test_the_overlay_starts_on_a_scaled_screen():
    """The main screen of most laptops. The first position is worked out in
    the constructor, before there is anything to resize to the scale, and
    trying to took the overlay down before it was ever ready."""
    code = (
        "import sys;"
        "from whisper_flow import hud_app as h;"
        "h._screens.Screen.get_scale = lambda self: 1.5;"
        "h.Gtk.init();"
        "win = h.HudWindow('', None, resident=True);"
        "win.realize();"
        "print('PHYSICAL', win._physical_size(), 'ZOOM', win._zoom);"
        "sys.stdout.flush();"
        "import os; os._exit(0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=60, check=False)
    assert "PHYSICAL (283, 57) ZOOM 1.5" in done.stdout, (
        done.stdout + done.stderr)


def test_a_restarted_daemon_gets_a_working_pill(overlay, tmp_path):
    """Restarting the app is what the user reported the pill going missing
    around: the old overlay must leave with the old daemon, and the new one
    must show."""
    from whisper_flow import hud as hud_module
    old = overlay._process
    overlay.shutdown()
    assert _until(lambda: old.poll() is not None, 10), "the old overlay stayed"
    fresh = hud_module.HUD()
    fresh.start_health_checks()
    fresh.prewarm()
    try:
        assert _until(lambda: fresh.wait_ready(0), 90)
        level = _recording(tmp_path, 0)
        fresh.show(level_file=level)
        assert fresh._ping(fresh._process, 10) == "ok"
        assert _on_screen(_overlay_window(fresh._process.pid))
    finally:
        fresh.shutdown()


def test_importing_the_overlay_stays_cheap():
    """The overlay is what the user waits for; it must not pull in the app.

    A budget rather than a fixed number: a runner is slower and noisier than
    a desktop, but importing pyaudio and the tray stack would blow past this
    by an order of magnitude.
    """
    code = (
        "import time; t=time.perf_counter();"
        "import whisper_flow.hud_app;"
        "print((time.perf_counter()-t)*1000)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True)
    elapsed_ms = float(out.stdout.strip().splitlines()[-1])
    assert elapsed_ms < 1500, f"overlay import took {elapsed_ms:.0f}ms"


def test_the_package_does_not_import_the_world():
    code = "import whisper_flow, sys; print(','.join(sorted(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True)
    loaded = set(out.stdout.strip().split(","))
    assert not {"pyaudio", "pystray", "PIL"} & loaded


# ----------------------------------------------------------- struct layout
def test_the_input_struct_matches_what_sendinput_expects():
    """40 bytes on x64. Passing 32 made every SendInput fail with error 87,
    so no dictated text was typed and the only symptom was silence.
    """
    import ctypes

    from whisper_flow import system_win

    expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(system_win.INPUT) == expected


def test_sendinput_accepts_our_events():
    """Send a character no one will notice, and check Windows took it.

    A rejected batch returns fewer than it was given and sets the error, so
    this fails loudly rather than typing nothing in silence.
    """
    import ctypes

    from whisper_flow import system_win

    events = [system_win._key_event(0, ord("a"), system_win.KEYEVENTF_UNICODE),
              system_win._key_event(0, ord("a"),
                                    system_win.KEYEVENTF_UNICODE
                                    | system_win.KEYEVENTF_KEYUP)]
    array = (system_win.INPUT * len(events))(*events)
    sent = system_win._user32.SendInput(len(events), array,
                                        ctypes.sizeof(system_win.INPUT))
    assert sent == len(events), (
        f"SendInput accepted {sent}/{len(events)}; "
        f"error {ctypes.get_last_error()}")


def test_dragging_the_pill_follows_the_mouse_without_snapping_back(
        tmp_path, monkeypatch):
    """A real drag, with the real mouse, on the real overlay.

    The pill used to place itself from the gesture's offsets, which are
    measured inside the pill while the pill moves - so each step was short
    by the distance just travelled and it flickered between its old place
    and the cursor. Here the cursor is walked up and to the left in steps
    while the button is held, and the window must follow every step and
    never move back.
    """
    import ctypes
    from whisper_flow import hud as hud_module

    # The dragged position is saved under the profile; keep it out of the
    # runner's own.
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    messages = []
    monkeypatch.setattr(hud_module, "log", messages.append)
    monkeypatch.setattr(hud_module, "HEARTBEAT_S", 3600.0)
    supervisor = hud_module.HUD()
    user32 = ctypes.windll.user32
    user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    try:
        supervisor.prewarm()
        assert supervisor.wait_ready(90), messages
        level = _recording(tmp_path, 0)
        supervisor.prepare(level_file=level)
        supervisor.show(level_file=level)
        assert supervisor._ping(supervisor._process, 10) == "ok", messages
        hwnd = _overlay_window(supervisor._process.pid)
        assert hwnd and _on_screen(hwnd)
        time.sleep(0.6)                 # placed and faded in

        def rect():
            r = (ctypes.c_long * 4)()
            user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(r))
            return tuple(r)

        left, top, right, bottom = rect()
        # The left third of the pill's top half: clear of the close X at
        # its right end and of anything hanging below it.
        grab_x, grab_y = left + (right - left) // 3, top + (bottom - top) // 4
        MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x2, 0x4
        user32.SetCursorPos(grab_x, grab_y)
        time.sleep(0.1)
        user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.1)
        trail = []
        try:
            for step in range(1, 21):
                user32.SetCursorPos(grab_x - 8 * step, grab_y - 6 * step)
                time.sleep(0.04)
                trail.append(rect()[:2])
        finally:
            user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        assert _until(lambda: rect()[:2] == (left - 160, top - 120), 2), (
            f"the pill ended at {rect()[:2]}, not {(left - 160, top - 120)}; "
            f"trail {trail}")
        # Never back towards where it started.
        xs, ys = [p[0] for p in trail], [p[1] for p in trail]
        assert all(b <= a for a, b in zip(xs, xs[1:])), trail
        assert all(b <= a for a, b in zip(ys, ys[1:])), trail
        supervisor.hide()
        os.unlink(level)
    finally:
        supervisor.shutdown()

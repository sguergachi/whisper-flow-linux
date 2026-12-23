"""Plug, unplug, rescale and rearrange real monitors under the real pill.

Run by .github/workflows/displays.yml on a Windows runner with the usbmmidd
virtual display driver installed (USBMMIDD names its deviceinstaller64.exe).
Not collected by pytest: it rearranges the desktop it runs on. Takes the
name of one group of changes (see GROUPS); each is about a minute, and CI
gives each a machine of its own.

The pill counts as shown only when its own colour is read back off the
screen, where it should be. A window Windows calls visible is not enough.
"""

import ctypes
import os
import struct
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

user32 = ctypes.WinDLL("user32")
user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

SHOTS = Path(os.environ.get("SHOTS", tempfile.mkdtemp()))
STEPS = [100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500]
EXE = os.environ.get("USBMMIDD", "")


# ------------------------------------------------------------- the monitors
def adapters():
    out, i = [], 0
    while True:
        b = ctypes.create_string_buffer(840)
        struct.pack_into("<I", b, 0, 840)
        if not user32.EnumDisplayDevicesW(None, i, b, 0):
            return out

        def text(at, chars, raw=b):
            return raw.raw[at:at + chars * 2].decode("utf-16-le").split("\0")[0]
        out.append((text(4, 32), text(68, 128),
                    struct.unpack_from("<I", b, 324)[0]))
        i += 1


def attached():
    return [a for a in adapters() if a[2] & 1]


def virtual():
    return [a for a in attached() if "USB Mobile Monitor" in a[1]]


def real():
    return next(a[0] for a in attached() if "USB Mobile Monitor" not in a[1])


def plug(on):
    want = len(virtual()) + (1 if on else -1)
    for _ in range(3):
        subprocess.run([EXE, "enableidd", "1" if on else "0"],
                       cwd=os.path.dirname(EXE), stdout=subprocess.DEVNULL,
                       check=False)
        end = time.time() + 10
        while time.time() < end:
            if len(virtual()) == want:
                return
            time.sleep(0.02)
    raise RuntimeError(f"{len(virtual())} virtual monitors, wanted {want}")


def stage(device, x, y, w=0, h=0, primary=False):
    mode = ctypes.create_string_buffer(220)
    struct.pack_into("<H", mode, 68, 220)
    user32.EnumDisplaySettingsW(ctypes.c_wchar_p(device), -1, mode)
    fields = 0x20
    struct.pack_into("<ii", mode, 76, x, y)
    if w:
        struct.pack_into("<II", mode, 172, w, h)
        fields |= 0x180000
    struct.pack_into("<I", mode, 72, fields)
    result = user32.ChangeDisplaySettingsExW(
        ctypes.c_wchar_p(device), mode, None,
        0x10000001 | (0x10 if primary else 0), None)
    if result != 0:
        raise RuntimeError(f"staging {device}: {result}")


def detach(device):
    """Off the desktop, as a laptop's screen is when its lid is shut."""
    mode = ctypes.create_string_buffer(220)
    struct.pack_into("<H", mode, 68, 220)
    struct.pack_into("<I", mode, 72, 0x180020)     # position, width, height: 0
    result = user32.ChangeDisplaySettingsExW(
        ctypes.c_wchar_p(device), mode, None, 0x10000001, None)
    if result != 0:
        raise RuntimeError(f"detaching {device}: {result}")


def commit():
    result = user32.ChangeDisplaySettingsExW(None, None, None, 0, None)
    if result != 0:
        raise RuntimeError(f"arranging the monitors: {result}")


def set_scale(device, percent):
    n, k = ctypes.c_uint(), ctypes.c_uint()
    user32.GetDisplayConfigBufferSizes(2, ctypes.byref(n), ctypes.byref(k))
    paths = ctypes.create_string_buffer(72 * n.value)
    modes = ctypes.create_string_buffer(64 * k.value)
    user32.QueryDisplayConfig(2, ctypes.byref(n), paths, ctypes.byref(k),
                              modes, None)
    for i in range(n.value):
        source = paths.raw[72 * i:72 * i + 12]
        name = ctypes.create_string_buffer(
            struct.pack("<iI", 1, 84) + source, 84)
        user32.DisplayConfigGetDeviceInfo(name)
        if name.raw[20:].decode("utf-16-le").split("\0")[0] != device:
            continue
        get = ctypes.create_string_buffer(
            struct.pack("<iI", -3, 32) + source, 32)
        user32.DisplayConfigGetDeviceInfo(get)
        low, _now, high = struct.unpack_from("<iii", get, 20)
        step = STEPS.index(percent) + low
        if not low <= step <= high:
            raise RuntimeError(f"{device} cannot do {percent}%")
        put = ctypes.create_string_buffer(
            struct.pack("<iI", -4, 24) + source + struct.pack("<i", step), 24)
        if user32.DisplayConfigSetDeviceInfo(put) != 0:
            raise RuntimeError(f"{device} refused {percent}%")
        return
    raise LookupError(device)


class MONITORINFOEX(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
                ("szDevice", ctypes.c_wchar * 32)]


def screens():
    """[(device, monitor rect, work rect, scale, primary)], from Windows."""
    out = []
    shcore = ctypes.WinDLL("shcore")

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p)
    def each(handle, _dc, _rect, _data):
        info = MONITORINFOEX()
        info.cbSize = ctypes.sizeof(info)
        user32.GetMonitorInfoW(ctypes.c_void_p(handle), ctypes.byref(info))
        x, y = ctypes.c_uint(), ctypes.c_uint()
        shcore.GetDpiForMonitor(ctypes.c_void_p(handle), 0, ctypes.byref(x),
                                ctypes.byref(y))

        def rect(r):
            return (r.left, r.top, r.right, r.bottom)
        out.append((info.szDevice, rect(info.rcMonitor), rect(info.rcWork),
                    x.value / 96, bool(info.dwFlags & 1)))
        return 1
    user32.EnumDisplayMonitors(None, None, each, None)
    return out


def centre_of(device):
    m = next(s for s in screens() if s[0] == device)[1]
    return ((m[0] + m[2]) // 2, (m[1] + m[3]) // 2)


# ------------------------------------------------------------------ the pill
def window_rect(hwnd):
    r = wintypes.RECT()
    user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(r))
    return (r.left, r.top, r.right, r.bottom)


PILL = (94, 19)                     # its size at 100%


def painted(rect):
    """Why the pill is not really drawn across `rect`, or None.

    Two strips, above and below the waveform, from cap to cap: all of them
    must be the pill's own #18181b, so one drawn small, clipped, or in a
    corner of its window fails too.
    """
    import numpy as np
    from PIL import ImageGrab
    l, t, r, b = rect
    image = ImageGrab.grab(bbox=(l - 40, t - 40, r + 40, b + 40),
                           all_screens=True).convert("RGB")
    pixels = np.asarray(image).astype(int)
    near = (abs(pixels - np.array([24, 24, 27])) <= 8).all(axis=2)
    white = (pixels >= 250).all(axis=2)
    w, h = r - l, b - t
    left, right = 40 + int(w * .14), 40 + int(w * .86)
    for name, y in (("top", .12), ("bottom", .86)):
        row = 40 + int(h * y)
        share = float(near[row:row + max(1, int(h * .03)), left:right].mean())
        if share < 0.9:
            # Whether the desktop itself was there to be photographed.
            image.save(SHOTS / "last-unpainted.png")
            return (f"only {share:.0%} of its {name} edge at {rect} is "
                    f"painted; the backdrop round it is "
                    f"{float(white[:30].mean()):.0%} white")
    return None


class Backdrop:
    """White over every screen, so nothing but the pill is near-black."""

    def __init__(self):
        self.process = subprocess.Popen([sys.executable, __file__, "backdrop"],
                                        stdout=subprocess.DEVNULL)

    def close(self):
        self.process.kill()


class Control:
    """A plain window, made anew on demand: dark, then white, then dark.

    For a second or more after a monitor comes or goes Windows itself draws
    nothing new. No pill can be seen before this can, so the pill's time
    runs from when this has.
    """

    def __init__(self):
        import threading
        self.turn = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        made, hwnd = None, None
        message = wintypes.MSG()
        user32.DestroyWindow.argtypes = [ctypes.c_void_p]
        while True:
            if made != self.turn:
                made, old = self.turn, hwnd
                hwnd = plain_window("control", 8, 8, 24, 24,
                                    0x4 if made % 2 else 0x6, topmost=True)
                if old:
                    user32.DestroyWindow(old)
            while user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 1):
                user32.DispatchMessageW(ctypes.byref(message))
            time.sleep(0.01)

    def change(self):
        self.turn += 1

    def seen(self):
        """Whether the latest one is what is on the screen."""
        from PIL import ImageGrab
        got = ImageGrab.grab(bbox=(20, 20, 21, 21), all_screens=True).convert(
            "L").getpixel((0, 0))
        return got < 150 if self.turn % 2 else got > 240


def plain_window(title, x, y, w, h, look, topmost=False):
    user32.CreateWindowExW.restype = ctypes.c_void_p
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    # A STATIC control, SS_WHITERECT or SS_BLACKRECT: no class needed.
    return user32.CreateWindowExW(0x08000080 | (8 if topmost else 0),
                                  "STATIC", title, 0x90000000 | look,
                                  x, y, w, h, None, None, None, None)


def static_window(title, x, y, w, h):
    hwnd = plain_window(title, x, y, w, h, 0x6)
    print(hwnd, flush=True)
    message = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
        user32.DispatchMessageW(ctypes.byref(message))


def point_as_the_app_finds_it(hwnd):
    """The daemon's own lookup, in a process as unaware of scaling as the
    shipped whisper-flow.exe, whose manifest declares nothing."""
    out = subprocess.run([sys.executable, __file__, "lookup", str(hwnd)],
                         capture_output=True, text=True, check=True).stdout
    x, y = out.split()[-2:]
    return int(x), int(y)


class Check:
    def __init__(self):
        from test_windows_native import _overlay_window
        from whisper_flow import hud as hud_module
        self.find = _overlay_window
        self.log = []
        hud_module.log = self.log.append
        self.hud = hud_module.HUD()
        self.hud.start_health_checks()
        self.hud.prewarm()
        end = time.time() + 120
        while not self.hud.wait_ready(5):
            if time.time() > end:
                raise RuntimeError(f"overlay never ready: {self.log}")
        self.folder = Path(tempfile.mkdtemp())
        self.n = 0
        self.level = None
        self.results = []
        self.lost = 0
        self.control = Control()

    def press(self, point=None):
        self.n += 1
        self.point = point
        self.level = self.folder / f"rec{self.n}.levels"
        self.level.write_bytes(b"")
        self.hud.prepare(level_file=str(self.level), point=point)
        self.hud.show(level_file=str(self.level), point=point)
        self.control.change()

    def release(self):
        self.hud.hide()
        try:
            os.unlink(self.level)
        except OSError:
            pass
        time.sleep(0.4)

    def wrong(self):
        """Why the pill is not properly on screen now, or None."""
        process = self.hud._process
        if process is None or process.poll() is not None:
            return "LOST: the overlay process is gone"
        hwnd = self.find(process.pid)
        if not hwnd:
            return "LOST: there is no window"
        if not user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
            return "LOST: the window is hidden"
        if user32.IsIconic(ctypes.c_void_p(hwnd)):
            return "LOST: the window is minimised"
        l, t, r, b = rect = window_rect(hwnd)
        home = [s for s in screens()
                if s[1][0] <= l and r <= s[1][2]
                and s[1][1] <= t and b <= s[1][3]]
        if not home:
            return f"LOST: {rect} is not inside any screen"
        _device, monitor, work, scale, _primary = home[0]
        if self.point and not (monitor[0] <= self.point[0] < monitor[2]
                               and monitor[1] <= self.point[1] < monitor[3]):
            on_a_screen = any(
                s[1][0] <= self.point[0] < s[1][2]
                and s[1][1] <= self.point[1] < s[1][3] for s in screens())
            if on_a_screen:
                return f"LOST: {rect} is on another screen than {self.point}"
        missing = painted(rect)
        if missing:
            return f"LOST: {missing}"
        size = (r - l, b - t)
        want = (PILL[0] * scale, PILL[1] * scale)
        if abs(size[0] - want[0]) > 3 or abs(size[1] - want[1]) > 3:
            return f"size {size}, wanted {want} at {scale:.0%}"
        if abs((l + r) - (work[0] + work[2])) > 8:
            return f"{rect} is not centred on {work}"
        if b > work[3] or work[3] - b > 60 * scale:
            return f"{rect} is not at the bottom of {work}"
        return None

    def expect(self, name, within=2.5, hold=0.6):
        """The pill must be right within `within` s and stay so for `hold`.
        The time starts once Windows is drawing again: see Control."""
        asked = time.time()
        while time.time() - asked < 20:
            try:
                if self.control.seen():
                    break
            except OSError:
                pass                # no desktop to photograph yet
            time.sleep(0.02)
        else:
            print("       Windows drew nothing for 20s", flush=True)
        began = time.time()
        if began - asked > 0.5:
            print(f"       Windows itself drew nothing for "
                  f"{began - asked:.2f}s", flush=True)
        good = None
        last = "?"
        seen = []
        while time.time() - began < within + hold:
            try:
                last = self.wrong()
            except Exception as e:
                last = f"check failed: {e!r}"
            if not seen or seen[-1][1] != last:
                seen.append((round(time.time() - began, 2), last))
            if last is None:
                good = good or time.time()
                if time.time() - good >= hold:
                    break
            else:
                if time.time() - began > within:
                    good = None
                    break
                good = None
            time.sleep(0.05)
        ok = last is None and good is not None
        took = f"{good - began:.2f}s" if ok else ""
        print(f"{'ok  ' if ok else 'FAIL'} {name} {took}"
              f"{'' if ok else f'  <- {last}'}", flush=True)
        self.lost += not ok and "LOST" in str(last)
        if ok and good - began > 0.6:
            print(f"       slow: {seen[:6]}", flush=True)
        if not ok:
            for s in screens():
                print(f"       screen {s}", flush=True)
            try:
                from PIL import ImageGrab
                ImageGrab.grab(all_screens=True).save(
                    SHOTS / f"{len(self.results) + 1:03d}-screens.png")
            except Exception as e:
                print(f"       no screenshot: {e}", flush=True)
        self.results.append((name, ok))
        self.shoot(ok)
        return ok

    def shoot(self, ok):
        """The pill as it was, for a person to look at."""
        try:
            from PIL import ImageGrab
            l, t, r, b = window_rect(self.find(self.hud._process.pid))
            ImageGrab.grab(bbox=(l - 30, t - 20, r + 30, b + 20),
                           all_screens=True).save(
                SHOTS / f"{len(self.results):03d}-{'ok' if ok else 'fail'}.png")
        except Exception:
            pass

    def typing(self, name):
        """Dictating into a window on each screen, found as the app does."""
        for device in [s[0] for s in screens()]:
            x, y = centre_of(device)
            target = subprocess.Popen(
                [sys.executable, __file__, "target", str(x - 200),
                 str(y - 150)], stdout=subprocess.PIPE, text=True)
            try:
                hwnd = int(target.stdout.readline())
                found = point_as_the_app_finds_it(hwnd)
                self.press(found)
                self.point = (x, y)      # judged by where it really is
                self.expect(f"{name}: typing on {device} at {(x, y)}, "
                            f"app says {found}")
                self.release()
            finally:
                target.kill()

    def presses(self, name, delays=(0.0, 0.3, 1.5)):
        """A press right after a change, and on every screen there is."""
        for delay in delays:
            time.sleep(delay)
            self.press()
            self.expect(f"{name}: press +{delay}s, no window")
            self.release()
        for device in [s[0] for s in screens()]:
            self.press(centre_of(device))
            self.expect(f"{name}: press on {device}")
            self.release()

    def during(self, name, change, point=None):
        """The change arrives while a recording's pill is up."""
        self.press(point)
        time.sleep(0.6)
        change()
        self.control.change()
        self.expect(f"{name}, recording", within=4.0)
        self.release()
        self.presses(f"{name}, after")

    def toasted(self, name, change):
        """The microphone label a docking brings, then a press on top."""
        change()
        self.hud.toast("Mic: Microphone Array (Realtek(R) Audio) on the dock")
        time.sleep(0.5)
        self.press()
        self.expect(f"{name}: press over the label")
        self.release()


GROUPS = ("sides", "typing", "unplug", "docking", "scales",
          "laptop_side", "laptop_above", "laptop_undock", "laptop_lid",
          "large")


def main(group):
    print("screens at start:", screens(), flush=True)
    home = real()
    if group.startswith("laptop"):
        # A laptop's own screen, scaled, before the app is started: Windows
        # gives a program one "system" scale, from the main screen, for life.
        stage(home, 0, 0, 1920, 1080)
        commit()
        time.sleep(1)
        set_scale(home, 150)
        time.sleep(2)
        print("laptop:", screens(), flush=True)
    backdrop = Backdrop()
    time.sleep(1)
    check = Check()
    hwnd = check.find(check.hud._process.pid)
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid.value)
    user32.GetWindowDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user32.GetWindowDpiAwarenessContext.restype = ctypes.c_void_p
    user32.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    awareness = user32.GetAwarenessFromDpiAwarenessContext(
        user32.GetWindowDpiAwarenessContext(hwnd))
    print("screens: the overlay is",
          {0: "unaware", 1: "SYSTEM aware", 2: "per-monitor aware"}.get(
              awareness, awareness),
          "with a system dpi of", user32.GetSystemDpiForProcess(handle),
          flush=True)

    def arrange(where, w=1920, h=1080, primary=False):
        v = virtual()[0][0]
        hw = next(s for s in screens() if s[0] == home)[1]
        width = hw[2] - hw[0]
        x, y = {"right": (width, 0), "left": (-w, 0),
                "above": (0, -h)}[where]
        if primary:
            stage(v, 0, 0, w, h, primary=True)
            stage(home, -x if where != "right" else -width, -y)
        else:
            stage(v, x, y, w, h)
        commit()

    def scale(which, percent):
        set_scale(virtual()[0][0] if which == "v" else home, percent)

    def sides():
        plug(True)
        check.presses("plugged in while idle")
        for where in ("right", "left", "above"):
            arrange(where)
            check.presses(f"{where} of the first", (0.0, 1.0))
            for percent in (150, 100):
                scale("v", percent)
                check.presses(f"{where} at {percent}%", (0.0, 1.0))

    def typing():
        check.typing("one screen")
        plug(True)
        check.typing("plugged in")
        for where in ("right", "left", "above"):
            arrange(where)
            scale("v", 150)
            time.sleep(1)
            check.typing(f"{where} at 150%")
        arrange("right", primary=True)
        time.sleep(1)
        check.typing("beside a 150% primary")
        plug(False)
        check.typing("unplugged")

    def unplug():
        plug(True)
        arrange("right")
        scale("v", 150)
        time.sleep(1)
        arrange("right", primary=True)
        check.presses("the 150% screen made primary")
        check.during("unplugged the 150% primary", lambda: plug(False))
        check.during("plugged in again", lambda: plug(True))
        point = centre_of(virtual()[0][0])
        check.during("unplugged the screen it is on", lambda: plug(False),
                     point)

    def docking():
        check.toasted("plugged in with a new microphone", lambda: plug(True))
        check.toasted("unplugged with a new microphone", lambda: plug(False))
        for n in range(8):
            plug(n % 2 == 0)
            check.press()
            check.expect(f"cycle {n}", within=3)
            check.release()

    def scales():
        check.during("first screen to 125%", lambda: scale("r", 125))
        check.during("plugged in beside a 125% screen", lambda: plug(True))
        check.during("first screen to 100%", lambda: scale("r", 100))
        check.during("resolution up", lambda: arrange("right"))
        check.during("resolution down", lambda: arrange("right", 1024, 768))

    def beside(*places):
        plug(True)
        time.sleep(1)
        check.presses("laptop, monitor plugged in", (0.0, 1.0))
        for where in places:
            arrange(where)
            time.sleep(1)
            print("screens:", screens(), flush=True)
            check.presses(f"laptop, monitor {where}", (0.0,))
            check.typing(f"laptop, monitor {where}")
            check.hud.toast("Mic: Microphone Array (Realtek(R) Audio)")
            time.sleep(0.5)
            check.press(centre_of(virtual()[0][0]))
            check.expect(f"laptop, monitor {where}: over the label")
            check.release()

    def laptop_side():
        beside("right", "left")

    def laptop_above():
        beside("above")
        arrange("right", primary=True)
        time.sleep(1)
        check.presses("laptop, monitor made primary", (0.0,))
        check.typing("laptop, monitor made primary")

    def laptop_undock():
        for n in range(3):
            check.during(f"laptop docked {n}", lambda: plug(True))
            point = centre_of(virtual()[0][0])
            check.during(f"laptop undocked {n}", lambda: plug(False), point)

    def laptop_lid():
        def shut():
            stage(virtual()[0][0], 0, 0, 1920, 1080, primary=True)
            detach(home)
            commit()

        def opened():
            stage(virtual()[0][0], 0, 0, 1920, 1080, primary=True)
            stage(home, -1920, 0, 1920, 1080)
            commit()
        plug(True)
        time.sleep(1)
        for n in range(2):
            on_the_laptop = centre_of(home)
            check.during(f"lid shut {n}", shut, on_the_laptop)
            print("screens:", screens(), flush=True)
            if len(screens()) != 1:
                raise RuntimeError("the laptop's screen is still on")
            check.typing(f"lid shut {n}")
            check.during(f"lid opened {n}", opened)
        shut()
        check.presses("lid shut while idle", (0.0,))
        opened()
        check.during("undocked with the lid open", lambda: plug(False))

    def large():
        plug(True)
        arrange("right", 3840, 2160)
        for percent in (200, 225, 300, 150):
            scale("v", percent)
            time.sleep(1)
            check.typing(f"4K at {percent}%")
        scale("v", 225)
        arrange("right", 3840, 2160, primary=True)
        check.presses("4K at 225% as the main screen", (0.0,))
        check.during("unplugged the 4K screen", lambda: plug(False))

    groups = {f.__name__: f for f in (
        sides, typing, unplug, docking, scales,
        laptop_side, laptop_above, laptop_undock, laptop_lid, large)}
    try:
        check.press()
        check.expect("one screen")
        check.release()
        groups[group]()
    finally:
        for line in check.log:
            print("daemon:", line, flush=True)
        log = Path.home() / ".config" / "whisper-flow" / "hud.log"
        if log.exists():
            (SHOTS / "hud.log").write_bytes(log.read_bytes())
        backdrop.close()
        check.hud.shutdown()
    failed = [name for name, ok in check.results if not ok]
    print(f"{len(check.results) - len(failed)} ok, {len(failed)} failed, "
          f"{check.lost} of them with no pill to be seen",
          flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "backdrop":
        static_window("backdrop", -8000, -8000, 20000, 20000)
    elif what == "target":
        static_window("target", int(rest[0]), int(rest[1]), 400, 300)
    elif what == "lookup":
        # Unaware, said again for this thread: Python's own manifest or the
        # call at the top of this file must not make it better than the exe.
        user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-1))
        from whisper_flow import system_win
        print(*(system_win.window_center(int(rest[0])) or (0, 0)))
    else:
        sys.exit(main(what))

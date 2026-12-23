"""The recording HUD: a glass pill on the compositor's overlay layer.

Run as its own process (``python -m whisper_flow.hud_app``) so a stall in GTK
can never reach the audio path.

Three Wayland pieces do the work a normal toplevel cannot:
  * layer-shell puts it on the overlay layer, anchored to the bottom of a
    chosen output - a plain xdg_toplevel cannot position itself at all, and
    would be given a server-side titlebar by the compositor.
  * ext-background-effect-v1 asks for the backdrop blur.
  * the audio level file drives the waveform.
"""

import atexit
import ctypes
import math
import os
import signal
import struct
import sys
import threading
import time
from collections import deque

_T0 = time.monotonic()
_TIMING = bool(os.environ.get("WHISPER_FLOW_HUD_TIMING"))

IS_WINDOWS = sys.platform == "win32"


def _mark(label):
    """Log milliseconds since process start; this window is on the hot path."""
    if _TIMING:
        print(f"[HUD] +{(time.monotonic() - _T0) * 1000:6.1f}ms {label}", flush=True)


def _see_real_pixels():
    """Have Windows report every screen as it is. Before GTK loads: it asks
    for less, and the first to ask decides for the life of the process.

    GTK 4.24 asks to be "system" aware: one scale for every screen, the main
    one's from when the program started, with the others translated into it.
    With a 150% laptop beside a 100% monitor that translation puts the
    monitor's rectangle over part of the laptop's, so one pair of numbers
    names two places, and a pill sent to one could land on the other, or
    where nobody sees it. It is invisible on any set of screens that share a
    scale, which is how it outlived every earlier fix.
    """
    os.environ["GDK_WIN32_PER_MONITOR_HIDPI"] = "1"
    try:
        declare = ctypes.WinDLL("user32").SetProcessDpiAwarenessContext
        declare.argtypes = [ctypes.c_void_p]
        PER_MONITOR_AWARE_V2 = -4
        declare(ctypes.c_void_p(PER_MONITOR_AWARE_V2))
    except Exception as e:
        print(f"[HUD] could not ask for real pixels: {e}", flush=True)


if IS_WINDOWS:
    _see_real_pixels()

import cairo
import gi

gi.require_version("Gtk", "4.0")
# Named too, not left to Gtk to pull in: without it every overlay start
# printed a PyGIWarning about Gdk's version being unspecified, on the one
# stream anyone reads when the overlay has not appeared.
gi.require_version("Gdk", "4.0")
if sys.platform != "win32":
    # Before Gdk, so it can intercept surface creation: after it the window
    # silently becomes an ordinary toplevel with decorations.
    gi.require_version("Gtk4LayerShell", "1.0")

from gi.repository import Gdk, GLib, Gtk  # noqa: E402

if IS_WINDOWS:
    # No layer-shell on Windows: the pill is an ordinary undecorated window,
    # kept on top and given its acrylic and rounded corners by DWM instead.
    LayerShell = None
else:
    from gi.repository import Gtk4LayerShell as LayerShell  # noqa: E402

# Loaded by explicit path rather than imported. Going through the package would
# pull in the daemon, and with it pystray's GTK 3, which cannot coexist with
# GTK 4 in one process; putting this directory on sys.path instead would shadow
# the standard library's logging module with the package's own.
def _load_sibling(name):
    import importlib.util
    # A frozen build unpacks bundled files to _MEIPASS, not beside __file__.
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_hud_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if IS_WINDOWS:
    _win_blur = _load_sibling("blur_win")
    _screens = _load_sibling("screens_win")
    _wayland_blur = None

    class _WINDOWPOS(ctypes.Structure):
        """What a window is about to be moved to, while it is still a proposal.

        WM_WINDOWPOSCHANGING carries one of these and the message may rewrite
        it, which is how the overlay refuses a move it did not ask for. See
        HudWindow._pin_position_win32.
        """

        _fields_ = [
            ("hwnd", ctypes.c_void_p),
            ("hwndInsertAfter", ctypes.c_void_p),
            ("x", ctypes.c_int),
            ("y", ctypes.c_int),
            ("cx", ctypes.c_int),
            ("cy", ctypes.c_int),
            ("flags", ctypes.c_uint),
        ]

    # LRESULT is pointer-sized; ctypes would otherwise assume a C int and
    # truncate every answer this window gives.
    _WNDPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint,
        ctypes.c_void_p, ctypes.c_void_p)
    _HOOKPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    # The pill windows, and the callback that refuses to minimise them. See
    # HudWindow._refuse_minimise_win32.
    _UNMINIMISABLE: set = set()
    _CBT: list = []
else:
    # Both names are used off the drawing path and on it: the blur is enabled
    # at realize and reshaped when the stop button appears or goes.
    _wayland_blur = _load_sibling("wayland_blur")
    enable_blur = _wayland_blur.enable_blur
    enable_blur_rows = _wayland_blur.enable_blur_rows
    pill_rects = _wayland_blur.pill_rects
    rounded_rect_rows = _wayland_blur.rounded_rect_rows
    rows_translated = _wayland_blur.rows_translated
# The processing sweep's arithmetic. Out here so it can be tested without a
# desktop; see hud_anim.
_anim = _load_sibling("hud_anim")
_mark("imports done")

# The pill was drawn at 268x54, and every measurement below is in terms of
# that. A different height scales all of them together rather than squashing
# the same contents into a shorter box - bars, dot and margins keep their
# proportions and the silhouette stays the shape it was designed as.
#
# 38 on both platforms now. Windows arrived at it out of necessity: there the
# pill's outline is whatever DWM rounds the window to, because a region will
# not clip the acrylic behind it, and DWM offers one radius - 8 logical
# pixels, take it or leave it. On a 54-tall pill that reads as a
# barely-softened rectangle, and the only way to make it look round was to
# make the pill smaller against that fixed 8.
#
# Linux was never under that constraint and kept the full 54; it came down to
# meet Windows. It keeps its squircle either way - the cap shape is its own
# knob and not a function of the height.
#
# Windows is two thirds of that. The 38 was judged while GTK drew the pill at 1x
# on a 150% screen, two thirds of the size it asked for; drawn at the screen's
# real scale it turned out big. "It's a little bit too big. Can we reduce the
# size down by 0.5x." Half, 19, was then "a little bit too small": up 30%.
BASE_WIDTH, BASE_HEIGHT = 268, 54
DEFAULT_HEIGHT = 25 if IS_WINDOWS else 38
HEIGHT = int(os.environ.get("WHISPER_FLOW_HUD_HEIGHT", str(DEFAULT_HEIGHT)))
SIZE_SCALE = HEIGHT / BASE_HEIGHT
WIDTH = round(BASE_WIDTH * SIZE_SCALE)
RADIUS = HEIGHT / 2
BOTTOM_MARGIN = int(os.environ.get("WHISPER_FLOW_HUD_BOTTOM_MARGIN", "28"))

# Three slots across the pill, and nothing crosses from one to the next:
# the dot on the left, the waveform in the middle, and on the right the close
# X, which is mirrored from the dot and only drawn on hover. The X used to sit
# on top of the last bars; an action gets a slot of its own (DESIGN.md, rule
# 2), so the waveform ends where the right slot starts and the two margins
# match.
DOT_X = 27 * SIZE_SCALE
DOT_R = 4.5 * SIZE_SCALE
WAVE_L = 48 * SIZE_SCALE
WAVE_R = WIDTH - WAVE_L
CLOSE_X = WIDTH - DOT_X
# Half the X's arm, corner to centre. It and what is clicked do not shrink
# with the rest past the point where they can be seen and hit.
CLOSE_R = max(2.4, 4.0 * SIZE_SCALE)
CLOSE_W = min(1.5, 0.5 * CLOSE_R)
CLOSE_HIT_W = max(20.0, 34 * SIZE_SCALE)
BARS = 26                       # a count, not a measurement
BAR_W = 2.6 * SIZE_SCALE
BAR_MAX = 15.0 * SIZE_SCALE

# The processing state: after the key is let go and while the transcript is
# still being worked out. The pill stays up rather than vanishing into a gap
# where nothing says whether anything is happening.
#
# The marker the daemon drops beside the level file. It is how an overlay
# with no command pipe - every non-Windows one, which is spawned per
# recording - learns the recording has ended and the waiting has begun.
PROCESSING_SUFFIX = ".processing"
# The marker the daemon leaves beside the level file when Boost voice is on
# for this recording. Kept in step with hud.BOOST_SUFFIX.
BOOST_SUFFIX = ".boost"
# The levels before echo cancelling, one per frame beside the level file.
# Kept in step with hud.ECHO_SUFFIX.
ECHO_SUFFIX = ".echo"
PROCESS_RING_R = 1.55       # spinner radius, in dot radii
# Processing is the normal second half of every dictation, not an exception,
# so it is not given a colour of its own (DESIGN.md, rule 1). What tells it
# apart from listening is that the dot has become a spinner and the bars
# have stopped following the voice: they sweep, and in the secondary ink.
PROCESS_RGB = (0.631, 0.631, 0.667)   # #a1a1aa, the settings' secondary text
INK_RGB = (0.980, 0.980, 0.980)       # #fafafa, the settings' primary text
# What echo cancelling took out: a dark bar behind each live one, as tall as
# the microphone was before cancelling, so the part that stands above the
# bar in front is what was cancelled. Dark grey, a step down from #71717a:
# it is there to be seen behind the voice, not read over it.
CANCELLED_RGB = (0.322, 0.322, 0.357)  # #52525b
CANCELLED_GAP = 1.0 * SIZE_SCALE       # clear space between it and the bar
# The timings live in hud_anim, which is where they can be tested.

# The stop control. The single-press modes (auto-transcribe) end on silence,
# so they need a mouse-visible way out. The pill stays a pill; a compact
# stop tab extrudes from its bottom centre. Only while recording: once the
# pill is processing there is nothing left to stop, and it shrinks back.
STOP_SUFFIX = ".stop"
# Dropped by the close X: the daemon cancels the dictation outright.
CANCEL_SUFFIX = ".cancel"
# A compact round-rect tab, not a square and not a second capsule. The top
# tucks under the pill; only the bottom corners are rounded, so the visible
# bit is a curved lip grown out of the glass.
_SMALL = HEIGHT < 30        # a tab for the full pill would be half as wide as it
STOP_BTN_W = 44 if _SMALL else 52
STOP_BTN_H = 21 if _SMALL else 24
STOP_OVERLAP = 4 if _SMALL else 5
STOP_BTN_R = 6.5 if _SMALL else 8.0
STOP_BTN_X = int((WIDTH - STOP_BTN_W) / 2)
STOP_GLYPH = 6 if _SMALL else 7

STROKE_W = 1.0              # outline width in surface-local units
# The hairline every floating surface wears: white at 12% over #18181b,
# flattened to the solid colour it makes. Solid, because a translucent
# stroke picks up whatever is behind the glass and reads as a ragged edge.
STROKE_RGB = (0.203, 0.203, 0.214)
# The blur region is built from rectangles and cannot be antialiased, so its
# rounded ends are a staircase. Keeping it inside the outline hides that edge
# under the stroke instead of leaving a ragged rim of blur outside the pill.
# The margin also has to absorb fractional scaling: at 1.25x this surface is
# 67.5 physical pixels tall and the compositor rounds the region outward.
# Two pixels covers that; it was briefly wider while chasing the corner
# artifact, which turned out to be GTK's window shadow instead.
BLUR_INSET = 2
# Cap shape. n = 2 is a circle; just above 2 keeps the capsule silhouette while
# giving zero curvature where the cap meets the straight edge. Going much
# higher squares the ends off into a rounded rectangle.
SQUIRCLE_N = 2.3
SQUIRCLE_STEPS = 96
CAP_EXT = 1.12   # cap reaches this many half-heights along the edge
# #18181b, the one colour everything that floats is drawn in - toasts,
# dialogs, the save bar and this. Laid over the compositor's blur on
# Wayland, nearly opaque: the frost is a hint under it, not the surface
# itself, and it keeps the pill one colour from one wallpaper to the next.
MATERIAL_RGB = (0.094, 0.094, 0.106)
MATERIAL_ALPHA = 0.93
if IS_WINDOWS:
    # Opaque: Windows has no blur under a GTK surface, and translucency over
    # a raw desktop is not glass, it just looks like a bug.
    MATERIAL_ALPHA = 1.0
# Over acrylic instead, which only WHISPER_FLOW_HUD_ACRYLIC asks for. Barely
# a tint: the material is already blurred and tinted.
ACRYLIC_TINT_ALPHA = 0.12
# What DWM rounds a window to, in logical pixels. With acrylic behind the
# pill this is its silhouette - a region cannot clip a material, so DWM's
# rounding is the only shape on offer.
DWM_CORNER_RADIUS = 8
# Rim masking the blur region's edge. Only just wider than the inset: it is
# darker than the glass, so every extra pixel reads as a heavy border.
EDGE_COVER = BLUR_INSET + 0.5
# Within a hair of the fill: any darker and the rim reads as a dark border
# inside the hairline wherever the wallpaper behind is light.
EDGE_COVER_ALPHA = 0.96
# No sheen, no inner shadow, no glow: the pill is one flat material and a
# hairline, like every other surface that floats. They were a gloss on top
# of the glass that made it read as a button.

# How the pill moves. Opacity and size are separate motions:
#
# Opacity is a fade on a clock. In, it decelerates (ease-out): the pill
# answers a key press, so it is moving the moment the press lands. Out, it
# accelerates away (ease-in): it starts leaving gently and is gone, quicker
# than it came, because nobody waits to watch it go. The clock starts on the
# first frame actually drawn - a quartic curve timed from the order was
# measured on Windows at 62% opacity by its second frame, a pop. And a fade
# starts from the opacity the pill has: caught halfway out by the next
# press, it comes back from halfway rather than blinking to nothing.
#
# Size is a spring (hud_anim.spring_step), which keeps its velocity when its
# target changes, so the same interruption bends the motion instead of
# restarting it. It grows from 92%, and leaving only shrinks to 96%: an
# exit is quieter than an entrance.
FADE_IN_MS = 200.0
FADE_OUT_MS = 160.0
FADE_SCALE = 0.08    # 0 on the spring is 92%: seen to arrive, not to zoom
EXIT_GROW = 0.5      # where the spring heads on the way out: 96%
# When what the pill says changes while it is on screen - a label giving way
# to a recording - the new content fades up inside the pill that stays.
CONTENT_FADE_MS = 180.0
# Listening to processing: the dot turns into the spinner and the bars take
# the processing ink, as one crossfade of about 200ms rather than one frame.
PROCESS_EASE = 0.16
LEVEL_EASE = 0.30    # how fast a bar chases its target height
RISK_EASE = 0.12     # how fast the wave colour chases noise risk (slower = less flicker)
# While the daemon is still opening the microphone the pill is already up, but
# only just: this is how much of its full brightness the dot and bars have.
# Dim enough to read as "not yet", bright enough to read as "heard the key".
WAITING_LIT = 0.38
READY_EASE = 0.22    # how fast it lights once the microphone is capturing
# The bars' scale lives in hud_anim, where it is tested without GTK.
PEAK_DECAY = _anim.PEAK_DECAY
PEAK_FLOOR = _anim.PEAK_FLOOR
BOOST_PEAK_DECAY = _anim.BOOST_PEAK_DECAY
# The levels are the RMS of 16-bit audio, so nothing above this is a level at
# all - it is a misread of the file. Skipping those rather than letting them
# set the gain matters because the gain is sticky: one impossible value used
# to pin the peak in the millions and flatten the waveform for several seconds
# while it decayed back. Whatever produced the bad byte, the bars should not
# stop moving over it.
LEVEL_CEILING = 32767.0
LEVEL_GAMMA = _anim.LEVEL_GAMMA
# Longer than the daemon's max recording; purely a stuck-overlay backstop.
MAX_LIFETIME_S = 600
# A display frame this long after the last, while the pill is up, is logged
# (hud.log), a few times a recording.
LATE_FRAME_S = 0.15
LATE_FRAMES_LOGGED = 3
# Levels arriving this long after the last are logged (hud.log), a few times
# a recording. The waveform carries on through the gap either way, so this
# is how "it stopped" is told apart: here, the levels stopped coming - the
# recorder was held up (its own log line says so) or this reader was.
LEVEL_GAP_S = 0.25
LEVEL_GAPS_LOGGED = 3
# How often the level thread looks for new samples. Its own thread, so this
# costs nothing the render loop can feel.
LEVEL_POLL_S = 0.02


def _per_frame(ease: float, dt: float) -> float:
    """An ease written for one 60Hz frame, for a frame `dt` seconds long."""
    return 1.0 - (1.0 - ease) ** (dt * 60.0)

DRAG_SLOP = 4  # movement under this is a tap, not a drag
# A drag that ends this close to bottom-centre goes home: the pill docks
# there again and the dragged spot is forgotten. Without it, once the pill
# had been moved there was no way back to the default short of deleting a
# file.
SNAP_HOME = 32
# Bottom-centre is the pill's place. The file is named afresh so that a spot
# dragged to under an older version - kept forever, on every recording, and
# so in effect the default - is let go once and the pill starts at
# bottom-centre again. hud-position.json is left alone and no longer read.
POSITION_FILE = os.path.join(
    os.path.expanduser("~"), ".config", "whisper-flow", "hud-spot.json",
)


def _load_positions() -> dict:
    """Saved pill positions, keyed by monitor connector."""
    try:
        import json
        with open(POSITION_FILE) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_position(connector: str, x: int, y: int):
    """Remember where the user dragged the pill on this output."""
    _write_position(connector, [int(x), int(y)])


def _forget_position(connector: str):
    """The pill went home on this output: bottom-centre, nothing saved."""
    _write_position(connector, None)


def _write_position(connector: str, spot):
    try:
        import json
        positions = _load_positions()
        if spot is None:
            if (connector or "default") not in positions:
                return
            positions.pop(connector or "default")
        else:
            positions[connector or "default"] = spot
        os.makedirs(os.path.dirname(POSITION_FILE), exist_ok=True)
        tmp = POSITION_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(positions, f)
        os.replace(tmp, POSITION_FILE)
    except Exception as e:
        print(f"[HUD] could not save position: {e}", flush=True)


def _work_area_win32(x: int, y: int):
    """The monitor at a physical point, and the part the taskbar leaves.

    (monitor, work), each (left, top, right, bottom) in physical pixels,
    or None where it cannot be asked.
    """
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

    user32 = ctypes.windll.user32
    user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    user32.MonitorFromPoint.restype = ctypes.c_void_p
    user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p,
                                       ctypes.POINTER(MONITORINFO)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    MONITOR_DEFAULTTONEAREST = 2
    handle = user32.MonitorFromPoint(wintypes.POINT(int(x), int(y)),
                                     MONITOR_DEFAULTTONEAREST)
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if not handle or not user32.GetMonitorInfoW(handle, ctypes.byref(info)):
        return None
    m, w = info.rcMonitor, info.rcWork
    return ((m.left, m.top, m.right, m.bottom),
            (w.left, w.top, w.right, w.bottom))

# GTK paints more than the background: the "decoration" node carries a drop
# shadow and a border, which land outside the pill at the surface bounds and
# read as a faint straight-edged smudge past the rounded ends. Everything the
# toolkit might draw has to be cleared, not just the background colour.
CSS = b"""
window, window.background, window.csd, window.solid-csd,
decoration, decoration:backdrop {
    background-color: transparent;
    background-image: none;
    border: none;
    border-radius: 0;
    box-shadow: none;
    outline: none;
    margin: 0;
    padding: 0;
}
drawingarea { background-color: transparent; background-image: none; }
"""


def _load_css(provider, css: bytes):
    """Feed CSS to a provider, whichever call this GTK offers.

    load_from_data() has always taken the length as a second argument. Older
    introspection data annotated it as the array's own length, so PyGObject
    filled it in and the one-argument call worked; newer data does not, and
    the same call raises TypeError instead. That is what left every window on
    Windows unbuilt: the overlay died inside GTK before the first frame, and
    the settings window threw inside an activate handler, where GObject prints
    the traceback and carries on with no window to show.

    load_from_string() has no length to get wrong and has been there since GTK
    4.12, so it is the call everywhere it exists. The fallback is for GTK
    before that, where the one-argument form is the correct one.
    """
    if hasattr(provider, "load_from_string"):
        provider.load_from_string(css.decode())
    else:
        provider.load_from_data(css)


def _unix_signal_add(sig, callback):
    """Route a POSIX signal through the main loop, across GLib versions."""
    try:
        gi.require_version("GLibUnix", "2.0")
        from gi.repository import GLibUnix
        return GLibUnix.signal_add(GLib.PRIORITY_HIGH, sig, callback)
    except (ValueError, ImportError, AttributeError):
        return GLib.unix_signal_add(GLib.PRIORITY_HIGH, sig, callback)


def _ease(t: float) -> float:
    """Ease-out (quadratic): moving at once, settling into rest."""
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 2


def _squircle_points(x, y, w, h, n=SQUIRCLE_N, cap=CAP_EXT, steps=SQUIRCLE_STEPS):
    """The capsule outline as a point list. See _squircle for the shape.

    Separate from the drawing so the window region can be cut from the very
    same geometry: a region that only approximated the pill would clip its
    caps or leave a rim of window outside them, and the two would drift
    apart the moment either was tuned.
    """
    b = h / 2.0
    rx = min(b * cap, w / 2.0)
    cy = y + b
    left_j, right_j = x + rx, x + w - rx
    e = 2.0 / n
    pts = []
    for base, lo in ((right_j, -math.pi / 2), (left_j, math.pi / 2)):
        for i in range(steps + 1):
            t = lo + math.pi * i / steps
            ct, st = math.cos(t), math.sin(t)
            pts.append((
                base + rx * math.copysign(abs(ct) ** e, ct),
                cy + b * math.copysign(abs(st) ** e, st),
            ))
    return pts


def _squircle(cr, x, y, w, h, n=SQUIRCLE_N, cap=CAP_EXT, steps=SQUIRCLE_STEPS):
    """Append a capsule whose end caps have continuous curvature.

    A circular cap meets the straight edge with matching tangents but a sudden
    jump in curvature, from zero to 1/r, and that discontinuity is what reads
    as a seam. A superellipse with n > 2 has zero curvature at its axis
    extremes, so the cap leaves the straight edge flat and rounds up smoothly -
    the same idea as Apple's continuous corners.

    The superellipse is applied per cap, not to the whole outline: stretching
    one across the full width would flatten the ends into a rounded rectangle
    instead of a capsule. Each cap reaches `cap` times the half-height along
    the edge, which is what gives the curvature room to ramp.
    """
    pts = _squircle_points(x, y, w, h, n, cap, steps)
    cr.move_to(*pts[0])
    for px, py in pts[1:]:
        cr.line_to(px, py)
    cr.close_path()


def _round_rect(cr, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    cr.close_path()


def _bottom_round_rect_points(x, y, w, h, r, steps=16):
    """Round-rect with a flat top and curved bottom corners.

    The stop tab's top sits under the pill, so those corners must not
    bulge out as a second cap. The bottom is the only edge that shows.
    """
    r = min(r, w / 2, h / 2)
    pts = [(x, y), (x + w, y)]
    cx, cy = x + w - r, y + h - r
    for i in range(steps + 1):
        t = (math.pi / 2) * i / steps
        pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    cx, cy = x + r, y + h - r
    for i in range(1, steps + 1):
        t = math.pi / 2 + (math.pi / 2) * i / steps
        pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return pts


def _bottom_round_rect(cr, x, y, w, h, r):
    """Append a tab: square top, rounded bottom. See _bottom_round_rect_points."""
    pts = _bottom_round_rect_points(x, y, w, h, r)
    cr.move_to(*pts[0])
    for px, py in pts[1:]:
        cr.line_to(px, py)
    cr.close_path()


def _gobject_pointer(obj) -> int:
    """Address of the underlying GObject, via PyGObject's capsule."""
    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return ctypes.pythonapi.PyCapsule_GetPointer(obj.__gpointer__, None)


class HudWindow(Gtk.Window):
    """The pill itself."""

    def __init__(self, level_file: str, monitor_hint: str | None, on_quit=None,
                 resident: bool = False):
        super().__init__()
        self._level_wake = threading.Event()
        self.level_file = level_file
        # Resident: stay alive between recordings and wait for orders on
        # stdin, instead of being spawned and killed for each one. Starting
        # a frozen process is the single largest cost between pressing the
        # hotkey and seeing anything.
        self._resident = resident
        self._hwnd = None
        # Where this window is allowed to be, in physical pixels, and the
        # machinery that holds it there. See _pin_position_win32.
        self._pin = None
        self._pin_proc = None
        self._pin_previous = None
        self._pin_hwnd = None
        # What Windows composition gave us; decides whether the window still
        # has to be cut to shape. See blur_win.apply_window_style.
        self._style = None
        # The pill's chrome, drawn once and blitted after that.
        self._chrome = None
        self._chrome_size = None
        # Guards targets and peak, which the level thread writes and the
        # render loop reads. Held only to hand over values, never across a
        # read of the file.
        self._levels_lock = threading.Lock()
        self._levels_done = None
        # The blurred picture of whatever is behind the pill, and its size.
        # Windows only: on Wayland the compositor supplies the real thing.
        # Gtk.Window.close() only emits close-request; on a layer-shell surface
        # that does not end the main loop, so the process would linger with the
        # pill still on screen. Always tear down through this instead.
        self._on_quit = on_quit
        self._quitting = False
        # Recording is over, the transcript is not back yet. The pill stays
        # up and says so, instead of disappearing into a silence the user
        # cannot tell from a failure.
        self.processing = False
        self._processing_t0 = 0.0
        # The pill is up because the key was pressed, but the microphone is
        # not capturing yet. Opening it cold takes long enough to notice, and
        # waiting for it before showing anything left the first press of a
        # session looking dead. `ready_mix` is how lit the dot and bars are:
        # WAITING_LIT while waiting, easing to 1 the moment the daemon says
        # the microphone is live - so "speak now" is still told truthfully.
        self.waiting = False
        self.ready_mix = 1.0
        # A short text label (mic switched, etc.): the capsule shows words
        # instead of the waveform until it expires. Cleared by begin_show,
        # so a recording always takes the pill back.
        self.toast_text: str | None = None
        self._toast_token = 0
        # How wide the capsule is while a label is up: as wide as the label
        # needs, so a device name is read whole. See _toast_width.
        self._toast_w = WIDTH
        # Which layer-shell anchoring is currently applied.
        self._layer_top_left = False
        # Which mode this overlay is showing for. A resident overlay learns
        # it per recording, from the show command; one spawned per recording
        # gets it here, from the environment the daemon built for it.
        self.stop_button = os.environ.get("WHISPER_FLOW_HUD_STOP_BUTTON") == "1"
        self.stop_hover = 0.0
        self.stop_hover_target = 0.0
        self.set_decorated(False)
        self.set_default_size(WIDTH, self._window_height())
        self.set_resizable(False)
        # What a health check compares: when the pill was last put up, and
        # how many frames had been drawn by then. See answer_ping.
        self._shown_at = None
        self._draws = 0
        self._draws_at_show = 0
        self._show_failed = None

        provider = Gtk.CssProvider()
        _load_css(provider, CSS)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        )

        if LayerShell is not None:
            LayerShell.init_for_window(self)
            LayerShell.set_layer(self, LayerShell.Layer.OVERLAY)
            LayerShell.set_namespace(self, "whisper-flow-hud")
            LayerShell.set_keyboard_mode(self, LayerShell.KeyboardMode.NONE)
            # Negative: never reserve space, so windows do not get resized.
            LayerShell.set_exclusive_zone(self, -1)
        else:
            # Must not steal keyboard focus: typing is in progress and the
            # pill is just an indicator. Without this, present() makes the
            # HUD the foreground window and SendInput types into it instead
            # of the window the user was dictating into.
            try:
                self.set_focus_on_map(False)
            except Exception:
                pass
            try:
                self.set_hide_on_close(False)
            except Exception:
                pass
            # Invisible, but EnumWindows finds the window by it.
            self.set_title("whisper-flow-hud")

        monitor = self._pick_monitor(monitor_hint)
        if monitor is not None and LayerShell is not None:
            LayerShell.set_monitor(self, monitor)
        self._monitor = monitor
        # `or`: GDK on Windows may answer None, and a saved position is keyed
        # "default" in that case - looking it up under None never found it.
        self._connector = (
            (monitor.get_connector() or "default")
            if monitor is not None and hasattr(monitor, "get_connector")
            else "default")
        # Watch the output itself as well as the display's list of outputs:
        # unplugging another monitor can change this one's geometry or scale
        # without replacing it, and both decide how wide the capsule may be.
        self._monitor_watch = None
        self._surface_watch = None
        self._watch_monitor(monitor)

        # A Wayland client cannot place its own window, but a layer surface's
        # margins are under our control: anchoring top-left turns them into
        # absolute coordinates, which is what makes dragging possible.
        saved = _load_positions().get(self._connector)
        self._pos = tuple(saved[:2]) if isinstance(saved, list) and len(saved) >= 2 else None
        self._drag_origin = None
        # A drag in progress. While set, motion events only retarget _pos
        # (applied once per loop turn); anything else that would move the
        # pill stands down so the two never fight over it.
        self._dragging = False
        self._pos_flush_queued = False
        self._relative_pointer = None
        self._drag_relative = False
        self._drag_delta = (0.0, 0.0)
        self._apply_position()
        print(f"[HUD] output={self._connector} position="
              f"{self._pos if self._pos else 'bottom-centre (default)'}", flush=True)

        self.alpha = 0.0
        self.grow = 0.0             # the size spring: 0 is 92%, 1 full size
        self.grow_v = 0.0
        self.process_mix = 0.0      # 0 listening, 1 processing, between: both
        self._content_t0 = None     # when the pill's content last changed
        self._fade_in_from = 0.0
        self._fade_in_t0 = time.monotonic()
        self._fade_anchor = True   # restarted on the first frame drawn
        self._fade_out_t0 = None
        self._fade_out_from = 1.0
        # Windows places the window itself on map and we move it afterwards;
        # nothing is drawn in between. Everywhere else the surface is placed
        # by the compositor before it is ever shown.
        self._placed = not IS_WINDOWS
        self.hover = 0.0
        self.want_hover = False
        self.peak = PEAK_FLOOR
        # The live waveform: levels in, a steady glide out (hud_anim.Scroll).
        self.scroll = _anim.Scroll(BARS)
        self.bars_now = None        # what _draw places, while recording
        self.bars_shift = 0.0       # off their slots, as processing begins
        self.shown = [0.0] * BARS
        # Recent int16 RMS values → live noise / transcription-risk tint.
        self._rms_history = deque(maxlen=_anim.RMS_HISTORY)
        self.noise_risk = 0.0       # target, written by the level thread
        self.shown_risk = 0.0       # eased, used when drawing
        # How far Boost voice is lifting a quiet voice: green, not a warning.
        self.boost_lift = 0.0       # target, written by the level thread
        self.shown_lift = 0.0       # eased, used when drawing
        self._boost_for = None      # (level file, whether it is boosted)
        self.level_pos = 0
        self.echo_pos = 0
        self._levels_at = None
        self._level_gaps = 0
        self.echo_shown = [0.0] * BARS
        self.start = time.monotonic()
        self._blur = None

        area = Gtk.DrawingArea()
        area.set_content_width(WIDTH)
        area.set_content_height(self._window_height())
        area.set_draw_func(self._draw)
        self.area = area
        self.set_child(area)

        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._on_drag_begin)
        drag.connect("drag-update", self._on_drag_update)
        drag.connect("drag-end", self._on_drag_end)
        area.add_controller(drag)

        motion = Gtk.EventControllerMotion()
        motion.connect("enter", self._on_enter)
        motion.connect("motion", self._on_motion)
        motion.connect("leave", self._on_leave)
        area.add_controller(motion)

        # On the frame clock, not a 16ms timer. The clock ticks in step with
        # the display (60, 120, 144Hz alike) and only while the pill is
        # mapped: a parked overlay used to wake sixty times a second all day
        # to find it had nothing to draw.
        self._last_tick = None
        self._tick_failed = False
        area.add_tick_callback(self._on_tick)
        # The lifetime cap is all that is left on the main loop; the levels
        # are followed on their own thread so disk never lands in a frame.
        GLib.timeout_add(500, self._watchdog)
        self._levels_done = threading.Event()
        self._levels_thread = threading.Thread(
            target=self._levels_loop, daemon=True,
            name="whisper-flow-hud-levels")
        self._levels_thread.start()
        # The daemon takes this overlay down with SIGTERM. Handle it through
        # the main loop so the pill can fade out instead of blinking away;
        # the manager waits a couple of seconds, which is ample.
        if not IS_WINDOWS:
            for sig in (signal.SIGTERM, signal.SIGINT):
                _unix_signal_add(sig, self._on_signal)
        self.connect("realize", self._on_realize)
        if not IS_WINDOWS:
            self.connect("unrealize", self._on_unrealize)
        try:
            Gdk.Display.get_default().get_monitors().connect(
                "items-changed", self._on_monitors_changed)
        except Exception as e:
            print(f"[HUD] cannot follow screen changes: {e}", flush=True)
        if IS_WINDOWS:
            # Position again once the window is on screen. Placing it at
            # realize is too early: GTK sets the surface's own position as
            # part of the map that follows, which overwrote ours - so the
            # pill appeared at Windows' default cascade spot in the top-left
            # corner rather than bottom-centre, on every recording. It was
            # never invisible, only never where anyone was looking.
            self.connect("map", self._on_map)
        _mark("window constructed")

    def _on_map(self, *_):
        """Re-apply the position after GTK has placed the window itself."""
        GLib.idle_add(self._reposition)

    def _reposition(self):
        self._apply_position()
        # Only now may anything be drawn, and the fade starts from here.
        #
        # GTK maps the window where it likes and this correction arrives on
        # an idle callback, a frame or more later - so the pill faded up at
        # GTK's spot and then jumped to ours. Holding the fade until the
        # move has happened means the frames at the wrong place are the ones
        # nobody can see.
        if not self._placed:
            self._placed = True
            self.alpha = 0.0
            self._fade_in_from = 0.0
            self.grow, self.grow_v = 0.0, 0.0
            self._fade_in_t0 = time.monotonic()
            self._fade_anchor = True   # restarted on the first frame drawn
        # Re-cut here too: at realize the surface has not been sized yet, so
        # the region built there is against a provisional rectangle.
        self._apply_shape_win32()
        # And re-claim the topmost band, which another window may have taken
        # since this overlay was last on screen.
        self._raise_win32()
        return GLib.SOURCE_REMOVE

    def _pick_monitor(self, hint: str | None, point: str | None = None):
        """Choose the output to show on.

        A Wayland client cannot ask where the pointer is or which window has
        focus, so the daemon passes what it knows: either a connector name, or
        a point (the centre of the window being dictated into). Falling back to
        the first monitor is a guess and will be wrong on multi-head setups,
        which is why the daemon works to supply one of these.

        On Windows the answer is a screens_win.Screen, not GDK's monitor: a
        name whose numbers are read from Windows whenever they are used.

        `point` is passed per recording by a resident overlay, which outlives
        any one of them; the environment is the answer for an overlay spawned
        for a single recording, whose environment was built for it.
        """
        if IS_WINDOWS:
            screen = self._pick_screen(
                point or os.environ.get("WHISPER_FLOW_HUD_POINT", ""))
            if screen is not None:
                return screen
        display = Gdk.Display.get_default()
        monitors = display.get_monitors()
        candidates = [monitors.get_item(i) for i in range(monitors.get_n_items())]
        if not candidates:
            return None

        if hint:
            for mon in candidates:
                if mon.get_connector() == hint:
                    return mon

        point = point or os.environ.get("WHISPER_FLOW_HUD_POINT", "")
        if point:
            try:
                px, py = (int(v) for v in point.split(",", 1))
            except ValueError:
                return candidates[0]
            for mon in candidates:
                x, y, w, h = self._monitor_bounds(mon)
                if x <= px < x + w and y <= py < y + h:
                    return mon

        return candidates[0]

    def _pick_screen(self, point: str):
        """The Windows screen at `point`, the nearest to it, or the primary."""
        at = None
        try:
            at = tuple(int(v) for v in point.split(",", 1)) if point else None
        except ValueError:
            pass
        info = _screens.choose(_screens.snapshot(), at)
        if info is None:
            return None
        current = getattr(self, "_monitor", None)
        if getattr(current, "name", None) == info.name:
            return current
        return _screens.Screen(info)

    def _monitor_bounds(self, monitor):
        """A monitor's rectangle in the same units the point arrives in.

        The compositor's own on Wayland, where the daemon reads the window
        geometry from the same compositor. Physical pixels on Windows, where
        it comes from GetWindowRect and GDK's geometry is logical - compared
        untranslated, a point on a second screen fell inside the first one's
        logical rectangle and the pill went to the wrong monitor, which is
        the failure the point exists to prevent.
        """
        g = monitor.get_geometry()
        if not IS_WINDOWS:
            return (g.x, g.y, g.width, g.height)
        scale = self._monitor_scale(monitor)
        return (g.x * scale, g.y * scale, g.width * scale, g.height * scale)

    def _move_to_monitor(self, point: str) -> None:
        """Follow the window being dictated into, before showing again.

        A resident overlay picks its output once, at startup - and at startup
        the daemon has no recording and so no window to point at, which left
        the pill pinned to whichever monitor happened to be first for the rest
        of the session. It has to choose again per recording, because between
        two recordings the user has moved to another screen.

        The saved position is re-read with it. Positions are stored per
        connector, so the pill returns to where it was dragged on *this*
        screen rather than carrying the other screen's offset across.
        """
        if point:
            monitor = self._pick_monitor(None, point)
        elif self._monitor_still_there():
            return
        else:
            # No window to follow, and the screen the pill was on has gone -
            # unplugged, or re-enumerated by a dock, a resume or a remote
            # session. Its geometry is a memory of a screen that is not
            # there, and the pill was being put up on it.
            monitor = self._pick_monitor(None, None)
        if monitor is None or monitor is self._monitor:
            return
        self._adopt_monitor(monitor)
        print(f"[HUD] following the active window to {self._connector}",
              flush=True)

    def _monitor_still_there(self) -> bool:
        """Whether the output the pill is on is still one of the display's."""
        if self._monitor is None:
            return False
        if hasattr(self._monitor, "is_there"):
            return self._monitor.is_there()
        try:
            monitors = Gdk.Display.get_default().get_monitors()
            return any(monitors.get_item(i) is self._monitor
                       for i in range(monitors.get_n_items()))
        except Exception:
            return True

    def _watch_monitor(self, monitor) -> None:
        """Follow `monitor`'s own geometry and scale-factor changes."""
        old = getattr(self, "_monitor_watch", None)
        if old is not None:
            watched, handlers = old
            for handler in handlers:
                try:
                    watched.disconnect(handler)
                except Exception:
                    pass
        self._monitor_watch = None
        if monitor is None:
            return
        handlers = []
        for prop in ("geometry", "scale-factor", "connector"):
            connect = getattr(monitor, "connect", None)
            if connect is None:
                break
            try:
                handlers.append(
                    connect(f"notify::{prop}", self._on_monitor_changed))
            except Exception:
                continue
        if handlers:
            self._monitor_watch = (monitor, handlers)

    def _watch_surface_scale(self) -> None:
        """Follow the window's own logical-to-physical factor.

        On Windows the surface lives on one output and its scale changes as
        the window crosses outputs, which changes the physical size GTK
        gives the pill even when the logical width is unchanged.
        """
        old = getattr(self, "_surface_watch", None)
        if old is not None:
            surface, handler = old
            try:
                surface.disconnect(handler)
            except Exception:
                pass
        self._surface_watch = None
        try:
            surface = self.get_surface()
            if surface is None:
                return
            handler = surface.connect(
                "notify::scale-factor", self._on_monitor_changed)
            self._surface_watch = (surface, handler)
        except Exception:
            pass

    def _on_monitor_changed(self, *_):
        """An output or its scale changed: re-fit the capsule to it."""
        self._reflow_for_monitor()

    def _reflow_for_monitor(self) -> None:
        """Make the capsule's size and place match the current output.

        A label's width is capped by the screen it was shown on, and the
        window's physical size follows the output's scale factor. Neither
        used to be revisited when displays changed: after unplugging a
        second monitor the capsule kept the old width on the remaining one.
        Re-measure the label now, force the window back to the width it
        should have, and place it afresh on the new geometry.
        """
        text = getattr(self, "toast_text", None)
        if text is not None:
            self._toast_w = self._toast_width(text)
        try:
            self._window_resize(force=True)
        except Exception as e:
            print(f"[HUD] could not refit the pill: {e}", flush=True)
        try:
            self._apply_position()
        except Exception as e:
            print(f"[HUD] could not reposition the pill: {e}", flush=True)

    def _on_monitors_changed(self, *_):
        """Screens came, went or changed: re-fit to the output we are on."""
        if self._monitor_still_there():
            self._reflow_for_monitor()
            return
        monitor = self._pick_monitor(None, None)
        if monitor is None:
            return
        self._adopt_monitor(monitor)
        print(f"[HUD] screens changed; now on {self._connector}", flush=True)
        self._reflow_for_monitor()

    def _adopt_monitor(self, monitor) -> None:
        self._monitor = monitor
        # "default" when GDK has no name for it, as the constructor does:
        # positions are saved under that, and looking one up under None
        # never found it.
        self._connector = ((monitor.get_connector() or "default")
                           if hasattr(monitor, "get_connector") else "default")
        saved = _load_positions().get(self._connector)
        self._pos = (tuple(saved[:2])
                     if isinstance(saved, list) and len(saved) >= 2 else None)
        self._watch_monitor(monitor)
        if LayerShell is not None:
            LayerShell.set_monitor(self, monitor)

    def _on_realize(self, *_):
        """Attach platform window effects once there is a surface for them."""
        self._watch_surface_scale()
        if IS_WINDOWS:
            self._realize_win32()
            return
        self._setup_relative_pointer()
        if os.environ.get("WHISPER_FLOW_HUD_NO_BLUR"):
            print("[HUD] blur disabled by env", flush=True)
            return
        if _wayland_blur.gtk_claims_background_effects():
            # GTK >= 4.23.3 holds the one effect object every surface may
            # have; asking for a second has the compositor kill the
            # connection and the pill dies before it is ever seen. The
            # handle staying None turns every later set_active and
            # set_region into a no-op, which is exactly how the pill
            # behaves with the blur env off too.
            print("[HUD] blur: GTK owns this surface's background effect; "
                  "blur request skipped", flush=True)
            return
        try:
            display = Gdk.Display.get_default()
            surface = self.get_surface()
            lib = ctypes.CDLL("libgtk-4.so.1")
            lib.gdk_wayland_display_get_wl_display.restype = ctypes.c_void_p
            lib.gdk_wayland_display_get_wl_display.argtypes = [ctypes.c_void_p]
            lib.gdk_wayland_surface_get_wl_surface.restype = ctypes.c_void_p
            lib.gdk_wayland_surface_get_wl_surface.argtypes = [ctypes.c_void_p]

            wl_display = lib.gdk_wayland_display_get_wl_display(
                ctypes.c_void_p(_gobject_pointer(display)))
            wl_surface = lib.gdk_wayland_surface_get_wl_surface(
                ctypes.c_void_p(_gobject_pointer(surface)))
            _mark("realize: blur start")
            self._blur = enable_blur_rows(
                wl_display, wl_surface, self._blur_rows(), active=False)
            _mark("realize: blur done")
            print(f"[HUD] blur {'enabled' if self._blur else 'unavailable'}", flush=True)
        except Exception as e:
            print(f"[HUD] blur setup failed: {e}", flush=True)

    def _setup_relative_pointer(self):
        if self._relative_pointer is not None:
            return
        try:
            display = Gdk.Display.get_default()
            device = display.get_default_seat().get_pointer()
            lib = ctypes.CDLL("libgtk-4.so.1")
            get_display = lib.gdk_wayland_display_get_wl_display
            get_pointer = lib.gdk_wayland_device_get_wl_pointer
            for get in (get_display, get_pointer):
                get.restype = ctypes.c_void_p
                get.argtypes = [ctypes.c_void_p]
            self._relative_pointer = _load_sibling("wayland_pointer").RelativePointer(
                get_display(_gobject_pointer(display)),
                get_pointer(_gobject_pointer(device)), self._on_relative_motion)
        except Exception as e:
            print(f"[HUD] relative pointer unavailable: {e}", flush=True)

    def _on_unrealize(self, *_):
        old = getattr(self, "_surface_watch", None)
        if old is not None:
            surface, handler = old
            self._surface_watch = None
            try:
                surface.disconnect(handler)
            except Exception:
                pass
        if getattr(self, "_relative_pointer", None) is not None:
            self._relative_pointer.close()
            self._relative_pointer = None

    def _on_relative_motion(self, dx, dy):
        if not self._dragging or not self._drag_relative:
            return
        x, y = self._drag_delta
        self._drag_delta = (x + dx, y + dy)
        ox, oy = self._drag_origin
        self._pos = self._clamp(ox + x + dx, oy + y + dy)
        self._request_pos_flush()

    # ------------------------------------------------------------- Windows
    def _win32_hwnd(self):
        """The window's HWND, via GDK first and EnumWindows as a fallback."""
        for dll in ("libgtk-4-1.dll", "libgtk-4.so.1"):
            try:
                lib = ctypes.CDLL(dll)
                get = lib.gdk_win32_surface_get_handle
                get.restype = ctypes.c_void_p
                get.argtypes = [ctypes.c_void_p]
                hwnd = get(ctypes.c_void_p(
                    _gobject_pointer(self.get_surface())))
                if hwnd:
                    return hwnd
            except (OSError, AttributeError):
                continue

        # The GDK name varies; find the window by title and owner instead.
        user32 = ctypes.windll.user32
        found = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def each(hwnd, _):
            pid = ctypes.c_ulong()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value != os.getpid():
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value == "whisper-flow-hud":
                    found.append(hwnd)
            return True

        user32.EnumWindows(each, None)
        return found[0] if found else None

    def _raise_win32(self):
        """Put the pill above everything, including the taskbar.

        Re-asserted on every show, not just at realize. WS_EX_TOPMOST is
        supposed to be sticky, but the band is ordered by whoever claimed it
        last: a shell surface or another topmost window that appears after
        us ends up in front, and the overlay spends the recording behind the
        taskbar. Claiming it again each time the pill is shown costs one
        call and settles it.

        argtypes are declared because HWND_TOPMOST is the sentinel -1 and
        this is a 64-bit process. Left untyped, ctypes marshals it as a
        32-bit int and what the callee reads for a pointer-sized handle is
        not -1 at all.
        """
        if not self._hwnd:
            return
        try:
            user32 = ctypes.windll.user32
            user32.SetWindowPos.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_uint,
            ]
            user32.SetWindowPos.restype = ctypes.c_bool
            HWND_TOPMOST = -1
            SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x1, 0x2, 0x10
            user32.SetWindowPos(
                ctypes.c_void_p(self._hwnd), ctypes.c_void_p(HWND_TOPMOST),
                0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)
        except Exception as e:
            print(f"[HUD] could not raise the overlay: {e}", flush=True)

    def _realize_win32(self):
        """Topmost, positioned, acrylic and rounded - DWM does the styling."""
        try:
            self._hwnd = self._win32_hwnd()
            if not self._hwnd:
                print("[HUD] no HWND yet", flush=True)
                return
            # WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW: never become the foreground
            # window. Without this, present() steals focus and SendInput types
            # into the HUD instead of the app the user was dictating into.
            try:
                user32 = ctypes.windll.user32
                GWL_EXSTYLE = -20
                WS_EX_NOACTIVATE = 0x08000000
                WS_EX_TOOLWINDOW = 0x00000080
                user32.GetWindowLongPtrW.restype = ctypes.c_void_p
                user32.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
                user32.SetWindowLongPtrW.restype = ctypes.c_void_p
                user32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
                ex = int(user32.GetWindowLongPtrW(ctypes.c_void_p(self._hwnd), GWL_EXSTYLE) or 0)
                user32.SetWindowLongPtrW(ctypes.c_void_p(self._hwnd), GWL_EXSTYLE,
                                         ctypes.c_void_p(ex | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW))
            except Exception as e:
                print(f"[HUD] could not set NOACTIVATE: {e}", flush=True)
            self._raise_win32()
            # Before the first position, and so before the map that follows:
            # the map is the move this exists to overrule.
            self._pin_position_win32()
            self._apply_position()
            if not os.environ.get("WHISPER_FLOW_HUD_NO_BLUR"):
                self._style = _win_blur.apply_window_style(self._hwnd)
                print(f"[HUD] window style: {self._style or 'not applied'}",
                      flush=True)
                # The style decides the pill's shape and how much tint goes
                # over it, so anything cached before now is of another pill.
                self._chrome = None
            self._apply_shape_win32()
        except Exception as e:
            print(f"[HUD] Windows window setup failed: {e}", flush=True)

    # How far the region is pushed past the drawn outline. The cut has no
    # antialiasing, so landing it exactly on the outline would replace the
    # pill's soft rim with a staircase. One physical pixel out, the ragged
    # edge falls on fully transparent pixels and the drawn rim survives
    # intact - the same reasoning as BLUR_INSET on the Wayland side, in the
    # opposite direction, because there the region sits under the glass and
    # here it decides what exists at all.
    SHAPE_BLEED = 1

    def _apply_shape_win32(self):
        """Cut the window down to the pill, when nothing honours the alpha.

        A last resort, not the normal path. The region's edge has no
        antialiasing, so it replaces the pill's soft rim with a staircase;
        with per-pixel alpha working, the transparent corners cost nothing
        and the rim survives. This is what is left when the alpha channel is
        being thrown away and every transparent pixel comes out opaque.

        Measured from the window rather than computed from WIDTH and HEIGHT:
        GTK owns the surface size and applies the display scale itself, and a
        region built from what we assumed the size was would be wrong on
        every display that is not at 100%.

        The stop button is cut with it: the pill is the top HEIGHT of the
        window, the tab hangs below it, and a window that covered the whole
        rectangle would put an opaque slab under both.
        """
        # Not with a material: a region does not clip one, so cutting the
        # window would leave the acrylic rectangular and the content capsule
        # shaped - the two disagreeing is worse than either alone.
        if not self._hwnd or self._style in ("per-pixel-alpha", "accent-acrylic"):
            return
        try:
            rect = (ctypes.c_long * 4)()
            if not ctypes.windll.user32.GetWindowRect(
                    ctypes.c_void_p(self._hwnd), ctypes.byref(rect)):
                return
            w, h = rect[2] - rect[0], rect[3] - rect[1]
            if w <= 0 or h <= 0:
                return
            bleed = self.SHAPE_BLEED
            if self.stop_button and not self.processing:
                # The pill is the top HEIGHT of the window and the tab hangs
                # below it. The drawn geometry is logical and this cut is
                # physical, so scale it like GDK does.
                scale = self._monitor_scale()
                shapes = [
                    _squircle_points(-bleed, -bleed,
                                     w + 2 * bleed, HEIGHT * scale + 2 * bleed),
                    _bottom_round_rect_points(
                        STOP_BTN_X * scale - bleed,
                        (HEIGHT - STOP_OVERLAP) * scale - bleed,
                        STOP_BTN_W * scale + 2 * bleed,
                        STOP_BTN_H * scale + 2 * bleed,
                        STOP_BTN_R * scale),
                ]
            else:
                shapes = [_squircle_points(-bleed, -bleed,
                                           w + 2 * bleed, h + 2 * bleed)]
            applied = _win_blur.set_shape(self._hwnd, shapes)
            print(f"[HUD] window shape: {w}x{h} "
                  f"{'clipped to the pill' if applied else 'not applied'}",
                  flush=True)
        except Exception as e:
            print(f"[HUD] could not shape the window: {e}", flush=True)

    def _monitor_scale(self, monitor=None) -> float:
        """Logical-to-physical factor for the output the pill is on.

        GDK measures in logical units and SetWindowPos takes physical pixels,
        so every coordinate has to cross that boundary. Nothing converted, so
        on a 2x display the pill went to half its intended offset - the
        upper-left quadrant instead of bottom-centre, which read as the
        overlay simply not appearing.

        get_scale() before get_scale_factor(): the latter is an integer and
        reports 1 at 125% and 150%, where the real factor is fractional and
        the error is smaller but just as wrong.

        Takes a monitor because choosing one needs this too, and the choice
        happens before there is a monitor to have chosen. Defaults to the
        one the pill is on.
        """
        monitor = self._monitor if monitor is None else monitor
        if monitor is None:
            return 1.0
        for name in ("get_scale", "get_scale_factor"):
            getter = getattr(monitor, name, None)
            if getter is None:
                continue
            try:
                scale = float(getter())
            except Exception:
                continue
            if scale > 0:
                return scale
        return 1.0

    def _apply_position_win32(self, x: int, y: int):
        # The pin first: it is the hook's whole world, and a target recorded
        # here survives even when there is not yet a window to move. The old
        # order returned early without recording it, so a move attempted
        # before realize left a stale pin that snapped the window back on
        # the next unrelated move.
        self._pin = (int(x), int(y))
        if not self._hwnd:
            return
        SWP_NOACTIVATE = 0x10
        SWP_NOZORDER = 0x4
        ctypes.windll.user32.SetWindowPos(
            ctypes.c_void_p(self._hwnd), None, int(x), int(y), 0, 0,
            0x1 | SWP_NOZORDER | SWP_NOACTIVATE)          # NOSIZE

    # How much larger than GTK's units the pill is drawn. GTK 4.24 has only
    # whole scales on Windows, 1x for everything up to 199%, so on a 150%
    # screen the pill itself makes up the half. 1 with a GTK that has
    # fractions, and everywhere but Windows.
    _zoom = 1.0

    def _zoom_win32(self) -> float:
        return self._monitor_scale() / (self._surface_scale() or 1.0)

    def _surface_scale(self) -> float:
        """The scale GDK draws the window at; 0 when it cannot say."""
        try:
            return max(0.0, float(self.get_surface().get_scale()))
        except Exception:
            return 0.0

    def _physical_size(self) -> tuple[int, int]:
        """The size the window should have now, in physical pixels: by the
        true scale of the screen it is on, not the one GDK draws at."""
        scale = self._monitor_scale()
        return (int(self._window_width() * scale + 1e-6),
                int(self._window_height() * scale + 1e-6))

    def _gtk_size(self) -> tuple[int, int]:
        """The same size in GTK's units, which is what GTK is asked for.

        On Windows never more than GDK will read back from the window's
        rectangle, or it would grow the window at every layout, for ever.
        """
        if not IS_WINDOWS or not hasattr(self._monitor, "now"):
            return self._window_width(), self._window_height()
        drawn = self._surface_scale() or 1.0
        width, height = self._physical_size()
        return int(width / drawn), int(height / drawn)

    def _fit_win32(self):
        """Give the window its size through Windows, not only through GTK.

        GTK can grow this window and cannot be relied on to shrink it. When
        a window has been moved or shown, GDK's next layout takes the size
        Windows reports as the one wanted and only ever raises it to the
        minimum (gdk_win32_toplevel_compute_size) - and every show here
        resizes and moves in the same breath. So the width of a "Mic: ..."
        label, which is what unplugging a monitor brings up, was read back
        as the pill's own and the next recording was drawn that wide.

        Set directly, the size GDK reads back is already the right one. The
        window procedure holds it there: see _pin_position_win32.
        """
        if not IS_WINDOWS or not getattr(self, "_hwnd", None):
            return
        try:
            user32 = ctypes.windll.user32
            rect = (ctypes.c_long * 4)()
            user32.GetWindowRect(ctypes.c_void_p(self._hwnd),
                                 ctypes.byref(rect))
            had = (rect[2] - rect[0], rect[3] - rect[1])
            want = self._physical_size()
            if had == want:
                return
            SWP_NOMOVE, SWP_NOZORDER, SWP_NOACTIVATE = 0x2, 0x4, 0x10
            user32.SetWindowPos(
                ctypes.c_void_p(self._hwnd), None, 0, 0, *want,
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE)
            print(f"[HUD] window size {had[0]}x{had[1]} -> "
                  f"{want[0]}x{want[1]}", flush=True)
        except Exception as e:
            print(f"[HUD] could not size the window: {e}", flush=True)

    def _pin_position_win32(self):
        """Refuse every move of this window that is not ours.

        GTK places a toplevel itself when it maps it, and GDK keeps its own
        record of where the surface is - a record SetWindowPos behind its
        back does not update. So each show put the pill at GDK's remembered
        spot first and our correction arrived afterwards, on an idle
        callback a frame or more later.

        Fading in only once the correction has landed was supposed to hide
        that, and cannot: with acrylic the pill's whole silhouette is drawn
        by DWM across the window's rectangle, not by us, so it is on screen
        the instant the window is mapped no matter what our alpha says. The
        pill appeared in the top-left corner and slid to the bottom of the
        screen, every recording.

        WM_WINDOWPOSCHANGING arrives before Windows commits a move and the
        message is free to rewrite it, so nothing else can put this window
        anywhere: GDK's placement is overwritten while it is still a
        proposal, and there is no frame at the wrong position to hide.
        """
        # Against this window, not just any: a realize after an unrealize is
        # a new HWND, and a pin recorded against the old one would leave the
        # new window unguarded while looking installed.
        if not self._hwnd or self._pin_hwnd == self._hwnd:
            return
        self._pin_proc = self._pin_previous = None
        try:
            user32 = ctypes.windll.user32
            WM_WINDOWPOSCHANGING = 0x0046
            SWP_NOSIZE, SWP_NOMOVE, SWP_STATECHANGED = 0x1, 0x2, 0x8000
            GWLP_WNDPROC = -4
            WM_SIZE, SIZE_MINIMIZED = 0x0005, 1

            # WM_DISPLAYCHANGE, WM_SETTINGCHANGE (the taskbar), WM_DPICHANGED.
            SCREEN_MESSAGES = (0x007E, 0x001A, 0x02E0)

            def hook(hwnd, msg, wparam, lparam):
                # Never let this raise: the return value is the window's
                # answer to every message it gets, and a broken one is a
                # broken window rather than a mispositioned one.
                try:
                    if msg in SCREEN_MESSAGES:
                        # After GDK has had the message, not during it.
                        self._screens_moved_win32()
                    if msg == WM_SIZE and wparam == SIZE_MINIMIZED:
                        GLib.idle_add(self._recover_win32)
                    if (msg == WM_WINDOWPOSCHANGING and self._pin is not None
                            and lparam):
                        # from_address, not cast: lparam arrives as a plain
                        # integer and cast takes ctypes objects. This is a
                        # view over the caller's own struct, so writing to
                        # it is what changes the move.
                        pos = _WINDOWPOS.from_address(lparam)
                        if not pos.flags & SWP_NOMOVE:
                            pos.x, pos.y = self._pin
                except Exception:
                    pass
                previous = self._pin_previous
                if not previous:
                    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)
                answer = user32.CallWindowProcW(
                    previous, hwnd, msg, wparam, lparam)
                # The size after GDK and Windows have had their say, not
                # before: both clamp it to limits GDK took from the size the
                # window used to have. See _fit_win32. A minimise or restore
                # (SWP_STATECHANGED) is not a size to correct.
                try:
                    if msg == WM_WINDOWPOSCHANGING and lparam:
                        pos = _WINDOWPOS.from_address(lparam)
                        if not pos.flags & (SWP_NOSIZE | SWP_STATECHANGED):
                            pos.cx, pos.cy = self._physical_size()
                except Exception:
                    pass
                return answer

            for name in ("CallWindowProcW", "DefWindowProcW"):
                # Handles and message parameters are pointer-sized, and the
                # answer to a message is too; left untyped, ctypes marshals
                # all of them as 32-bit ints.
                function = getattr(user32, name)
                function.argtypes = (
                    [ctypes.c_void_p] if name == "CallWindowProcW" else []) + [
                    ctypes.c_void_p, ctypes.c_uint,
                    ctypes.c_void_p, ctypes.c_void_p,
                ]
                function.restype = ctypes.c_ssize_t
            # SetWindowLongPtrW is the 64-bit name and the only correct one
            # here: a window procedure is a pointer, and the 32-bit call
            # would hand back a truncated one to chain to.
            setter = getattr(user32, "SetWindowLongPtrW", None) or \
                user32.SetWindowLongW
            setter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            setter.restype = ctypes.c_void_p

            # Held on the instance, not a local: ctypes keeps no reference to
            # a callback, and a collected trampoline is a window whose
            # procedure address points at freed memory.
            self._pin_proc = _WNDPROC(hook)
            previous = setter(
                ctypes.c_void_p(self._hwnd), GWLP_WNDPROC,
                ctypes.cast(self._pin_proc, ctypes.c_void_p))
            if not previous:
                self._pin_proc = None
                print("[HUD] could not pin the window's position", flush=True)
                return
            self._pin_previous = previous
            self._pin_hwnd = self._hwnd
            print("[HUD] window position pinned", flush=True)
            self._refuse_minimise_win32()
        except Exception as e:
            self._pin_proc = None
            print(f"[HUD] could not pin the window's position: {e}", flush=True)

    def _refuse_minimise_win32(self):
        """Have Windows ask before minimising the pill, and say no.

        Windows 11 minimises the windows of a monitor that is disconnected
        (Settings, System, Display, Multiple displays), and the pill has no
        button to come back by. GDK stops painting a minimised window
        altogether, while Windows goes on calling it visible: the pill was
        simply gone.

        ShowWindow from another process does not pass through WM_SYSCOMMAND,
        so the one place to refuse is this thread's own CBT hook, whose
        HCBT_MINMAX comes before the change. _recover_win32 is for whatever
        gets past it.
        """
        _UNMINIMISABLE.add(self._hwnd)
        if len(_CBT) > 0:
            return              # the thread's, so good for a new window too
        try:
            user32 = ctypes.windll.user32
            WH_CBT, HCBT_MINMAX = 5, 1
            # SHOWMINIMIZED, MINIMIZE, SHOWMINNOACTIVE, FORCEMINIMIZE
            MINIMISING = (2, 6, 7, 11)
            user32.CallNextHookEx.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                ctypes.c_void_p]
            user32.CallNextHookEx.restype = ctypes.c_ssize_t
            user32.SetWindowsHookExW.argtypes = [
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
            user32.SetWindowsHookExW.restype = ctypes.c_void_p

            def asked(code, wparam, lparam):
                if (code == HCBT_MINMAX and wparam in _UNMINIMISABLE
                        and (lparam or 0) & 0xFFFF in MINIMISING):
                    return 1
                return user32.CallNextHookEx(None, code, wparam, lparam)

            # The hook is the thread's, not this window's: Windows goes on
            # calling it for every other window after this one is gone, and
            # a callback collected with its window is a crash in the next.
            # So it is the module's, and is taken off before Python goes.
            proc = _HOOKPROC(asked)
            _CBT.append(proc)
            hook = user32.SetWindowsHookExW(
                WH_CBT, ctypes.cast(proc, ctypes.c_void_p), None,
                ctypes.windll.kernel32.GetCurrentThreadId())
            if not hook:
                _CBT.clear()
                print("[HUD] could not refuse to be minimised", flush=True)
                return
            user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
            atexit.register(user32.UnhookWindowsHookEx, hook)
        except Exception as e:
            print(f"[HUD] could not refuse to be minimised: {e}", flush=True)

    def _recover_win32(self) -> bool:
        """Undo a minimise or a hide that was not ours."""
        self._keep_placed_win32()
        return False

    def _bring_back_win32(self) -> None:
        """Show the pill if it is meant to be up and Windows has it
        minimised or hidden."""
        if not self._hwnd or not self._is_up():
            return
        user32 = ctypes.windll.user32
        hwnd = ctypes.c_void_p(self._hwnd)
        minimised = user32.IsIconic(hwnd)
        if user32.IsWindowVisible(hwnd) and not minimised:
            return
        print(f"[HUD] brought back: Windows had the pill "
              f"{'minimised' if minimised else 'hidden'}", flush=True)
        SW_SHOWNOACTIVATE = 4
        user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)

    def quit(self):
        """Take the overlay down and end the process.

        Fades out first, then exits outright. Neither Gtk.Window.close() nor
        MainLoop.quit() ends this process once a layer-shell surface is mapped
        - the loop returns but the process lives on - and dropping the Wayland
        connection is what actually removes the surface.
        """
        if self._quitting:
            return
        self._quitting = True
        if self._blur is not None:
            # Drop the blur while the pill is still opaque enough to hide the
            # change; otherwise it lingers as a blurred patch as alpha falls.
            self._blur.set_active(False)
        self._fade_out_from = self.alpha
        self._fade_out_t0 = time.monotonic()
        # Backstop in case the frame timer stops before the fade completes.
        # Tagged, so that a recording started before it fires can cancel it:
        # the timer used to hide the window unconditionally, and one set by a
        # hide a moment before the next press took the new pill down with it
        # - hidden for the whole recording, with nothing left to show it.
        self._quit_gen += 1
        GLib.timeout_add(int(FADE_OUT_MS) + 150, self._after_fade_out,
                         self._quit_gen)

    def _after_fade_out(self, gen=None):
        if gen is not None and (gen != self._quit_gen or not self._quitting):
            return False        # superseded by a newer show, or already done
        if self._resident:
            self._fade_out_t0 = None
            self.alpha = 0.0
            self._shown_at = None
            self.toast_text = None
            self.hide()
            self._quitting = False
            return False
        os._exit(0)

    # ------------------------------------------------------- resident mode
    def _window_width(self):
        """How wide the overlay is: the pill, or wider for a label.

        A recording's pill is always WIDTH - its three slots are laid out
        on it. A label has no slots: the capsule grows to carry the whole
        of it, so a microphone switch says which microphone, in full.
        """
        if getattr(self, "toast_text", None) is not None:
            return getattr(self, "_toast_w", WIDTH)
        return WIDTH

    def _window_height(self):
        """How tall the whole overlay is: the pill, plus the hanging stop
        button when this recording has one. The button is only there while
        there is a recording to stop."""
        if self.stop_button and not self.processing:
            return HEIGHT + STOP_BTN_H - STOP_OVERLAP
        return HEIGHT

    def _stop_rect(self):
        """The button's rectangle, in the area's own coordinates."""
        y0 = HEIGHT - STOP_OVERLAP
        return (STOP_BTN_X, y0, STOP_BTN_X + STOP_BTN_W, y0 + STOP_BTN_H)

    def _blur_rows(self):
        """Rows tracing everything the glass covers: the pill, and the stop
        button hanging off it. One region, because both are drawn as glass."""
        rows = pill_rects(self._window_width(), HEIGHT, SQUIRCLE_N, BLUR_INSET)
        if self.stop_button and not self.processing:
            rows += rows_translated(
                rounded_rect_rows(STOP_BTN_W, STOP_BTN_H, STOP_BTN_R,
                                  BLUR_INSET),
                STOP_BTN_X, HEIGHT - STOP_OVERLAP)
        return rows

    def _window_resize(self, force: bool = False):
        """Fit the window to what this recording needs: pill only, or pill
        plus the stop button. Also moves the blur and the Win32 cut with it,
        so the shape on screen and the shape the compositor blurs never
        disagree.

        `force` re-issues the size even when GTK still reports the same
        logical width and height: after an output or scale-factor change the
        physical window can keep the old size while the widget says it is
        already WIDTH, and the pill then stays at the wrong size.
        """
        width, height = self._gtk_size()
        if (not force and height == self.get_height()
                and width == self.get_width()):
            return
        if IS_WINDOWS:
            self._zoom = self._zoom_win32()
        self.set_default_size(width, height)
        # Pin the min and max too. set_default_size alone does not reliably
        # shrink an already-mapped, non-resizable window on Windows, so after
        # an auto-transcribe session the window stayed tall and the pill with
        # it. With min == max there is nowhere else for it to go. Clearing
        # the request first makes a forced refit re-run GTK's sizing against
        # the surface's current scale instead of hitting its cached size.
        if force:
            self.set_size_request(-1, -1)
        self.set_size_request(width, height)
        self.area.set_content_width(width)
        self.area.set_content_height(height)
        self._chrome = None
        self._chrome_size = None
        self._fit_win32()
        if self._blur is not None:
            self._blur.set_region(self._blur_rows())
        if IS_WINDOWS:
            if self.get_mapped():
                self._apply_shape_win32()
            # The resize lands a layout pass later, when the window rect is
            # what the cut is measured from; re-cut then too.
            GLib.idle_add(self._apply_shape_win32)

    def _request_stop(self):
        """The button was pressed: ask the daemon to end this recording.

        The overlay cannot call back into the daemon - it is a separate
        process with no pipe in that direction - so it drops a marker file
        beside the level file, the mirror of the processing marker the
        daemon uses the other way, and the daemon polls for it.
        """
        if not self.level_file:
            print("[HUD] stop requested but there is no level file",
                  flush=True)
            return
        try:
            with open(self.level_file + STOP_SUFFIX, "w") as handle:
                handle.write("1")
            print(f"[HUD] stop requested {time.time():.6f}", flush=True)
        except OSError as e:
            print(f"[HUD] could not request stop: {e}", flush=True)

    def _request_cancel(self):
        """The close X: ask the daemon to cancel this dictation."""
        if not self.level_file:
            return
        try:
            with open(self.level_file + CANCEL_SUFFIX, "w") as handle:
                handle.write("1")
            print(f"[HUD] cancel requested {time.time():.6f}", flush=True)
        except OSError as e:
            print(f"[HUD] could not request cancel: {e}", flush=True)

    def _start_fade_in(self):
        """Bring the pill up from wherever it is.

        Off screen, that is nothing: transparent, at 92%, still. On screen -
        fading out after the last recording, or showing a label - it is
        where it is: the fade starts from its opacity and the size spring
        keeps its momentum, so a press in the middle of a fade-out turns the
        pill round instead of blinking it away and back. Only what it says
        changes, and that fades up inside it.
        """
        now = time.monotonic()
        on_screen = (self.get_visible() and self._placed
                     and getattr(self, "alpha", 0.0) > 0.01)
        if on_screen:
            self._fade_in_from = self.alpha
            self._content_t0 = now
        else:
            self.alpha = 0.0
            self._fade_in_from = 0.0
            self.grow, self.grow_v = 0.0, 0.0
            self._content_t0 = None
            self.process_mix = 1.0 if self.processing else 0.0
        self._fade_in_t0 = now
        # A pill already on screen is already drawing: its fade runs from
        # now. One coming up waits for the first frame anyone can see.
        self._fade_anchor = not on_screen
        self._fade_out_t0 = None

    def _content_mix(self, now: float) -> float:
        """How far the pill's current content has faded up, 0 to 1."""
        if self._content_t0 is None:
            return 1.0
        t = (now - self._content_t0) * 1000.0 / CONTENT_FADE_MS
        if t >= 1.0:
            self._content_t0 = None
            return 1.0
        return _ease(t)

    def begin_processing(self):
        """Recording is over; keep the pill up while the words are worked out.

        Deliberately not a fresh fade-in: the pill is already on screen and
        stays there, changing what it says rather than blinking to say it.
        """
        if self.processing or self._quitting:
            return False
        self.processing = True
        self._processing_t0 = time.monotonic()
        # Nothing is left to stop; the hanging tab goes away and the pill
        # drops back to its own size.
        self._window_resize()
        print(f"[HUD] processing {time.time():.6f}", flush=True)
        return False

    # How long a text label stays up, in seconds.
    TOAST_SECONDS = 3

    def begin_toast(self, text: str):
        """Show a short text label in the capsule, then take it down.

        For moments with no recording to show - a microphone switch, not a
        dictation. A recording starting meanwhile takes the pill back via
        begin_show, which invalidates the pending hide.

        And for the end of one: "Saved to clipboard" arrives straight after
        the dictation's own "hide", while that pill is still fading out. It
        used to be dropped for it - the pill was "quitting" - so the label
        the daemon sent was never seen. A resident pill turns round from the
        fade and carries the label instead, as it does for the next press.
        """
        text = (text or "").strip()
        if not text or (self._quitting and not self._resident):
            return False
        self._toast_token += 1
        self._quit_gen += 1         # the fade-out's backstop must not hide it
        token = self._toast_token
        # The recording is over: its level file going away must not close
        # the label (see _level_file_gone), and nothing it said is shown.
        self.level_file = ""
        self.waiting = False
        # Measured against the screen it lands on, not the one the pill
        # last adopted: a microphone switch is exactly what a monitor
        # unplug produces, and this label was being capped by the
        # disconnected screen's width. Adopt the current output first,
        # where the old one has gone.
        self._move_to_monitor("")
        self.toast_text = text
        self._toast_w = self._toast_width(text)
        self.processing = False
        self.stop_button = False
        self.start = time.monotonic()
        self._start_fade_in()
        self._quitting = False
        self._window_resize(force=True)
        self._apply_position()
        self._placed = (not IS_WINDOWS or self.get_mapped()
                        or self._pin_proc is not None)
        self._put_up()
        print(f"[HUD] toast {time.time():.6f} {text!r}", flush=True)
        GLib.timeout_add_seconds(self.TOAST_SECONDS, self._end_toast, token)
        return False

    def _end_toast(self, token: int):
        """Take a label down, unless a recording owns the pill by now."""
        if token != self._toast_token or self.toast_text is None:
            return False
        # The label stays while the capsule fades: dropping it first faded
        # out an empty waveform in its place. Cleared once the pill is down.
        self.begin_hide()
        return False

    # Bumped by every quit and every show: a fade-out backstop only acts if
    # nothing has been shown since it was set. See quit and _after_fade_out.
    _quit_gen = 0

    def begin_prepare(self, level_file: str, point: str = "",
                      stop_button: bool = False):
        """Put the pill up now, dimmed, while the microphone is still opening.

        The same show as ever - fade, placement, stop button - only marked as
        waiting, so the daemon's later `show` can turn it live without a
        second fade-in.
        """
        self.begin_show(level_file, point, stop_button, waiting=True)
        return False

    def begin_show(self, level_file: str, point: str = "",
                   stop_button: bool = False, waiting: bool = False):
        """Show for a new recording; see _begin_show.

        A show that raised used to vanish into GLib's handler: printed,
        dropped, and the process carried on looking healthy while the pill
        never appeared. It is remembered now, and the health check reports
        it, so the daemon replaces an overlay that cannot show rather than
        sending it every press of the session.
        """
        try:
            self._begin_show(level_file, point, stop_button, waiting)
            self._show_failed = None
        except Exception as e:
            self._show_failed = f"{type(e).__name__}: {e}"
            print(f"[HUD] could not show the pill: {self._show_failed}",
                  flush=True)
        return False

    def _begin_show(self, level_file: str, point: str = "",
                    stop_button: bool = False, waiting: bool = False):
        """Show for a new recording. No process start, no window creation.

        When this recording's pill is already up and waiting, the microphone
        is what arrived: light it and leave everything else alone. Starting
        the show again would restart the fade and flash a pill that is
        already on screen.
        """
        if (not waiting and self.waiting and not self._quitting
                and level_file == self.level_file):
            self.waiting = False
            print(f"[HUD] listening {time.time():.6f}", flush=True)
            return False
        self._quit_gen += 1         # a fade-out timer set earlier must not hide this
        self.waiting = waiting
        self.ready_mix = WAITING_LIT if waiting else 1.0
        self._move_to_monitor(point)
        self.level_file = level_file
        self.processing = False
        # A recording owns the pill: whatever label was showing is done, and
        # a drag from the previous one ends here rather than fighting the
        # fresh position with a stale origin.
        self.toast_text = None
        self._toast_token += 1
        self._dragging = False
        self._drag_origin = None
        self.stop_button = stop_button
        self.stop_hover = 0.0
        self.stop_hover_target = 0.0
        self.level_pos = 0
        self.echo_pos = 0
        self._levels_at = None
        self._level_gaps = 0
        self.echo_shown = [0.0] * BARS
        self.peak = PEAK_FLOOR
        self.shown = [0.0] * BARS
        self.bars_now = None
        self.bars_shift = 0.0
        with self._levels_lock:
            self.scroll = _anim.Scroll(BARS)
            self._rms_history.clear()
            self.noise_risk = 0.0
            self.boost_lift = 0.0
        self.shown_risk = 0.0
        self.shown_lift = 0.0
        self._late_frames = 0
        self._last_tick = None      # the gap behind the first frame is the park
        self.start = time.monotonic()
        self._start_fade_in()
        self._quitting = False
        # Forced, every show: the pill's logical width never changes, so
        # an unforced resize is always a no-op, and a physical size left
        # over from a disconnected monitor's scale factor - one whose
        # change no signal caught, or caught while the pill was hidden -
        # would ride into this recording. Re-issuing it here, against
        # the output just adopted above, is the one place it cannot be
        # missed.
        self._window_resize(force=True)
        self._apply_position()
        # A window already on screen gets no map event, so no correction is
        # coming and the position applied just above is the final one. Nor is
        # one needed when the position is pinned: the map cannot move the
        # window off it, so there is nothing to wait for and the fade starts
        # on this frame rather than the one after next idle.
        self._placed = (not IS_WINDOWS or self.get_mapped()
                        or self._pin_proc is not None)
        self._put_up()
        print(f"[HUD] {'waiting' if waiting else 'visible'} "
              f"{time.time():.6f}{self._whereabouts(point)}", flush=True)

    def _whereabouts(self, point: str) -> str:
        """For hud.log: where the pill was asked for and where it went."""
        if not IS_WINDOWS:
            return ""
        try:
            info = self._monitor.now()
            return (f" for {point or 'no window'} on {info.name} "
                    f"{info.bounds} at {info.scale:g}x, pill at {self._pin}")
        except Exception:
            return ""

    def _put_up(self):
        """Map the window, and on Windows make sure Windows agrees it is up.

        present() asks GTK, and GTK only shows a window it believes is
        hidden. Something outside it - the shell, a display change, another
        program - can hide or minimise the HWND without GTK hearing of it,
        and from then on every present() was a no-op on a window nobody
        could see. Showing it through Win32 as well costs one call and
        cannot steal focus: SW_SHOWNOACTIVATE, on a NOACTIVATE window.
        """
        self.present()
        self._fit_win32()
        self._shown_at = time.monotonic()
        self._draws_at_show = self._draws
        if IS_WINDOWS and self._hwnd:
            try:
                SW_SHOWNOACTIVATE = 4
                user32 = ctypes.windll.user32
                user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
                user32.ShowWindow(ctypes.c_void_p(self._hwnd),
                                  SW_SHOWNOACTIVATE)
            except Exception as e:
                print(f"[HUD] could not show the window through Win32: {e}",
                      flush=True)
            self._raise_win32()

    def answer_ping(self, seq: str, second_look: bool = False):
        """Tell the daemon whether the pill is really on screen.

        Runs on the main loop, so an answer at all proves the loop is alive
        and taking orders - a hung overlay never answers. And the answer is
        about the window, not the process: whether Windows has it visible,
        uncloaked, on a screen, and whether anything has been drawn since it
        was put up. The daemon replaces an overlay that fails, instead of
        sending orders for the rest of the session to one that cannot show
        them.

        A pill put up a moment ago has not had its first frame yet, so the
        check waits for it to settle before judging.
        """
        if self._is_up():
            settle = HEALTH_SETTLE_S - (time.monotonic() - self._shown_at)
            if settle > 0:
                GLib.timeout_add(int(settle * 1000) + 1, self.answer_ping, seq)
                return False
        health = self._health()
        if health != "ok" and not second_look and self._is_up():
            # Screens take a second to finish changing, and being replaced
            # costs the pill for as long. Only what lasts is worth it.
            GLib.timeout_add(int(HEALTH_SETTLE_S * 1000), self.answer_ping,
                             seq, True)
            return False
        _leave_pong(seq, health)
        return False

    def _is_up(self) -> bool:
        """Whether the pill is meant to be on screen right now."""
        return (self._shown_at is not None and self.get_visible()
                and not self._quitting)

    def _health(self) -> str:
        """"ok", or "bad <why>" when the pill could not be seen."""
        try:
            if self._show_failed:
                return f"bad the last show failed: {self._show_failed}"
            if IS_WINDOWS:
                problem = self._win32_problem()
                if problem:
                    return f"bad {problem}"
            # Windows only. There GDK paints on a timer of its own, so a
            # visible pill that has not drawn once in HEALTH_SETTLE_S is a
            # window GTK has stopped painting. A Wayland compositor stops
            # asking for frames whenever it sees fit, and silence there
            # proves nothing - nor does any overlay there outlive a
            # recording for this to matter.
            if (IS_WINDOWS and self._is_up()
                    and self._draws == self._draws_at_show):
                return "bad nothing has been drawn since the pill was put up"
        except Exception as e:
            return f"bad the check itself failed: {e}"
        return "ok"

    def _win32_problem(self) -> str | None:
        """What stops Windows showing the pill, or None."""
        user32 = ctypes.windll.user32
        hwnd = self._hwnd
        if not hwnd:
            return "there is no window"
        user32.IsWindow.argtypes = [ctypes.c_void_p]
        if not user32.IsWindow(ctypes.c_void_p(hwnd)):
            return "the window was destroyed"
        if not self._is_up():
            return None
        self._bring_back_win32()
        user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
        if not user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
            return "Windows has the window hidden"
        user32.IsIconic.argtypes = [ctypes.c_void_p]
        if user32.IsIconic(ctypes.c_void_p(hwnd)):
            return "the window is minimised"
        # Cloaked: on another virtual desktop, or hidden by the shell. It is
        # "visible" to IsWindowVisible and on no screen anyone can see.
        cloaked = ctypes.c_uint(0)
        try:
            dwmapi = ctypes.windll.dwmapi
            dwmapi.DwmGetWindowAttribute.argtypes = [
                ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
            DWMWA_CLOAKED = 14
            if dwmapi.DwmGetWindowAttribute(
                    ctypes.c_void_p(hwnd), DWMWA_CLOAKED,
                    ctypes.byref(cloaked), ctypes.sizeof(cloaked)) != 0:
                cloaked.value = 0
        except Exception:
            cloaked.value = 0
        if cloaked.value:
            return f"the window is cloaked ({cloaked.value})"
        # Put right first, and measured after. The other way round, a screen
        # unplugged as the check ran was judged by where the pill had been:
        # it had just moved itself, and was replaced for being on no screen.
        wrong = self._keep_placed_win32()
        if wrong:
            return f"the pill will not go where it belongs: {wrong}"
        rect = (ctypes.c_long * 4)()
        user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        if not user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
            return "the window has no rectangle"
        user32.MonitorFromRect.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user32.MonitorFromRect.restype = ctypes.c_void_p
        MONITOR_DEFAULTTONULL = 0
        if not user32.MonitorFromRect(ctypes.byref(rect),
                                      MONITOR_DEFAULTTONULL):
            return (f"the window is on no screen "
                    f"({rect[0]},{rect[1]})-({rect[2]},{rect[3]})")
        return None

    def begin_hide(self):
        """Fade out and hide, keeping the process and window for next time."""
        if self._quitting:
            return
        self.quit()

    def _level_file_gone(self, path: str):
        """The recording `path` belonged to is over: close, unless a newer
        recording has taken the pill since the level thread looked."""
        if self.level_file != path:
            return False
        self.level_file = ""
        if self._resident and not self.get_visible():
            return False            # already parked; nothing to close
        print("[HUD] level file gone, closing", flush=True)
        self.quit()
        return False

    def _check_lifetime(self):
        """Backstop against an overlay outliving whatever spawned it."""
        if time.monotonic() - self.start > MAX_LIFETIME_S:
            print("[HUD] lifetime cap reached, closing", flush=True)
            self.quit()
            return False
        return True

    def _on_signal(self, *_):
        self.quit()
        return GLib.SOURCE_REMOVE

    def _default_pos(self):
        """Bottom-centre of the chosen output, in monitor-local coordinates.

        Of the part of it the taskbar leaves, on Windows: measured from the
        screen's edge, BOTTOM_MARGIN is less than the taskbar is tall, and the
        pill sat on top of the taskbar's own icons. A layer surface has no
        such thing to ask - Wayland does not say where the panels are - so
        on Linux it is the output's edge.
        """
        if self._monitor is None:
            return (0, 0)
        g = self._monitor.get_geometry()
        left, _top, right, bottom = self._work_insets()
        return (left + (g.width - left - right - self._window_width()) // 2,
                g.height - bottom - self._window_height() - BOTTOM_MARGIN)

    def _work_insets(self):
        """How far in from each edge the taskbar ends, in logical units.

        (left, top, right, bottom); all nought off Windows, with the taskbar
        hidden, or when Windows cannot be asked.
        """
        none = (0, 0, 0, 0)
        if not IS_WINDOWS or self._monitor is None:
            return none
        try:
            if hasattr(self._monitor, "insets"):
                return self._monitor.insets()
            g = self._monitor.get_geometry()
            scale = self._monitor_scale() or 1.0
            areas = _work_area_win32((g.x + g.width / 2) * scale,
                                     (g.y + g.height / 2) * scale)
            if areas is None:
                return none
            (ml, mt, mr, mb), (wl, wt, wr, wb) = areas
            return tuple(max(0, round(v / scale))
                         for v in (wl - ml, wt - mt, mr - wr, mb - wb))
        except Exception as e:
            print(f"[HUD] could not find the taskbar: {e}", flush=True)
            return none

    def _near_home(self, pos) -> bool:
        """Whether a dragged spot is close enough to bottom-centre to dock."""
        if self._monitor is None:
            return False
        x, y = self._centred(pos)
        home_x, home_y = self._default_pos()
        return abs(x - home_x) <= SNAP_HOME and abs(y - home_y) <= SNAP_HOME

    def _target_win32(self) -> tuple[int, int]:
        """Where the window belongs now, in physical pixels."""
        local = (self._clamp(*self._centred(self._pos))
                 if self._pos is not None else self._default_pos())
        scale = self._monitor_scale()
        if hasattr(self._monitor, "now"):
            # From the screen's own physical corner, never through logical
            # desktop coordinates: with two scales on one desktop there is
            # no such single space.
            left, top = self._monitor.now().bounds[:2]
        else:
            g = self._monitor.get_geometry() if self._monitor else None
            left, top = (g.x * scale, g.y * scale) if g else (0, 0)
        return int(left + local[0] * scale), int(top + local[1] * scale)

    # When the screens change Windows is not finished when it says so: the
    # work area, the scale and the other windows follow over a second or
    # two. Looked at again after each of these.
    SETTLE_MS = (0, 250, 1000, 3000)

    def _screens_moved_win32(self) -> None:
        """The displays, a scale or the taskbar changed. Never raises."""
        self._settle_gen = generation = getattr(self, "_settle_gen", 0) + 1

        def look():
            if generation == self._settle_gen:
                self._keep_placed_win32()
            return False

        for delay in self.SETTLE_MS:
            GLib.timeout_add(delay, look)

    def _misplaced_win32(self) -> str | None:
        """How the window differs from where and what it should be, or None."""
        from ctypes import wintypes
        if not self._hwnd or self._dragging:
            return None
        rect = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(
                ctypes.c_void_p(self._hwnd), ctypes.byref(rect)):
            return None
        if not self._monitor_still_there():
            return "its screen has gone"
        had = (rect.left, rect.top,
               rect.right - rect.left, rect.bottom - rect.top)
        want = (*self._target_win32(), *self._physical_size())
        if had != want:
            return f"at {had}, not {want}"
        if abs(self._zoom - self._zoom_win32()) > 0.001:
            return f"drawn at {self._zoom:g}, not {self._zoom_win32():g}"
        return None

    def _keep_placed_win32(self) -> str | None:
        """Put the window right if anything has moved it. What is still
        wrong afterwards, or None."""
        try:
            self._bring_back_win32()
            wrong = self._misplaced_win32()
            if wrong is None:
                return None
            if wrong != getattr(self, "_misplaced_logged", None):
                self._misplaced_logged = wrong
                print(f"[HUD] the pill is misplaced: {wrong}", flush=True)
            if not self._monitor_still_there():
                monitor = self._pick_monitor(None, None)
                if monitor is not None and monitor is not self._monitor:
                    self._adopt_monitor(monitor)
            self._reflow_for_monitor()
            self._raise_win32()
            return self._misplaced_win32()
        except Exception as e:
            print(f"[HUD] could not check the pill's place: {e}", flush=True)
            return None

    def _apply_position(self):
        """Anchor bottom-centre by default, or top-left at a dragged position."""
        if LayerShell is None:
            # Win32 coordinates are absolute and physical; layer-shell margins
            # were local, and everything above this line is in GDK's logical
            # units. This is the one place the two meet.
            # Clamped: a position saved on a larger screen, or at another
            # resolution, put the pill off the edge of this one.
            self._apply_position_win32(*self._target_win32())
            if (getattr(self, "_hwnd", None)
                    and abs(self._zoom - self._zoom_win32()) > 0.001):
                # The move took it to a screen GDK draws at another scale.
                # Not before there is a window: the constructor comes through
                # here first, with nothing yet to resize.
                self._window_resize(force=True)
            return
        if self._pos is None:
            LayerShell.set_anchor(self, LayerShell.Edge.LEFT, False)
            LayerShell.set_anchor(self, LayerShell.Edge.TOP, False)
            LayerShell.set_anchor(self, LayerShell.Edge.BOTTOM, True)
            LayerShell.set_margin(self, LayerShell.Edge.BOTTOM, BOTTOM_MARGIN)
            self._layer_top_left = False
            self._applied_pos = None
            return
        x, y = self._pos
        if self._window_width() != WIDTH:
            # A label wider than the pill: about its centre, on screen.
            x, y = self._clamp(*self._centred(self._pos))
        # Anchors, and the zeroed BOTTOM margin, only on the transition.
        # Each setter can schedule a GTK layout and a compositor commit, and
        # re-sending values that have not changed made the compositor
        # re-place the surface every frame: the pill visibly lagged and
        # flickered between its old and new spot. Margins on unanchored
        # edges are ignored per spec; zeroing BOTTOM once stops a
        # compositor that honours a stale margin from fighting the drag.
        if not getattr(self, "_layer_top_left", False):
            LayerShell.set_anchor(self, LayerShell.Edge.BOTTOM, False)
            LayerShell.set_anchor(self, LayerShell.Edge.LEFT, True)
            LayerShell.set_anchor(self, LayerShell.Edge.TOP, True)
            LayerShell.set_margin(self, LayerShell.Edge.BOTTOM, 0)
            self._layer_top_left = True
        if (int(x), int(y)) == getattr(self, "_applied_pos", None):
            return
        self._applied_pos = (int(x), int(y))
        LayerShell.set_margin(self, LayerShell.Edge.LEFT, int(x))
        LayerShell.set_margin(self, LayerShell.Edge.TOP, int(y))

    def _centred(self, pos):
        """A dragged pill's spot, for whatever width the overlay has now.

        The saved position is the pill's top-left. A label wider than the
        pill grows out of both ends of it, about the same centre, rather
        than off to the right of where the pill was put.
        """
        x, y = pos
        return (x - (self._window_width() - WIDTH) // 2, y)

    def _clamp(self, x, y):
        if self._monitor is None:
            return (x, y)
        g = self._monitor.get_geometry()
        return (max(0, min(int(x), g.width - self._window_width())),
                max(0, min(int(y), g.height - self._window_height())))

    def _on_drag_begin(self, gesture, sx, sy):
        self._drag_origin = self._pos if self._pos is not None else self._default_pos()
        self._drag_start_xy = (sx / self._zoom, sy / self._zoom)
        self._dragging = True
        pointer = getattr(self, "_relative_pointer", None)
        # Touch sequences have no wl_pointer relative motion.
        self._drag_relative = bool(pointer and pointer.available and gesture
                                   and gesture.get_current_sequence() is None)
        self._drag_delta = (0.0, 0.0)
        # Windows: where the cursor is on the screen. See _drag_travel.
        # Only where the pill is a plain window moved by SetWindowPos -
        # a layer-shell surface has the compositor to place it.
        self._drag_cursor0 = (self._cursor_win32()
                              if sys.platform == "win32" and LayerShell is None
                              else None)
        if os.environ.get("WHISPER_FLOW_HUD_DEBUG_DRAG"):
            print(f"[HUD] drag begin origin={self._drag_origin} "
                  f"press=({sx:.0f},{sy:.0f})", flush=True)

    def _request_pos_flush(self):
        """Apply the latest drag target, at most once per main-loop turn.

        Keep margin/layout changes coalesced without delaying input behind
        GLib's default low-priority idle callbacks.
        """
        if getattr(self, "_pos_flush_queued", False):
            return
        self._pos_flush_queued = True
        GLib.idle_add(self._flush_pos, priority=GLib.PRIORITY_DEFAULT)

    def _flush_pos(self):
        self._pos_flush_queued = False
        # A new recording owns the pill; a queued target from a drag it
        # ended must never move the fresh position.
        if not getattr(self, "_dragging", False):
            return False
        try:
            self._apply_position()
        except Exception:
            pass
        return False

    @staticmethod
    def _cursor_win32():
        """The cursor's position on the screen, in SetWindowPos's units."""
        from ctypes import wintypes
        point = wintypes.POINT()
        if not ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):
            return None
        return (point.x, point.y)

    def _drag_travel(self, dx, dy):
        """How far the cursor has moved since the press, in logical units.

        On Windows, from the cursor's place on the screen. The gesture's
        offsets are measured inside the pill, and the pill is what moves: each
        step of the drag carried the press point along with it, so the next
        offset came out short by the distance just travelled, the pill was
        put back towards where it started, and the one after overshot - it
        flickered between its old and new place and trailed the cursor. The
        screen does not move.
        """
        start = getattr(self, "_drag_cursor0", None)
        if start is not None:
            now = self._cursor_win32()
            if now is not None:
                scale = self._monitor_scale() or 1.0
                return ((now[0] - start[0]) / scale, (now[1] - start[1]) / scale)
        return (dx, dy)

    def _on_drag_update(self, gesture, dx, dy):
        if self._drag_origin is None:
            return
        if self._drag_relative:
            # GestureDrag offsets are local to the moving widget. Using
            # origin + offset feeds our own surface movement back into the
            # target (roughly half-speed tracking). Relative motion above
            # measures the pointer independently of compositor placement.
            return
        ox, oy = self._drag_origin
        dx, dy = self._drag_travel(dx, dy)
        self._pos = self._clamp(ox + dx, oy + dy)
        self._request_pos_flush()

    def _on_drag_end(self, gesture, dx, dy):
        if self._drag_origin is None:
            return
        if self._drag_relative:
            dx, dy = self._drag_delta
        else:
            dx, dy = self._drag_travel(dx, dy)
        moved = abs(dx) + abs(dy)
        self._drag_origin = None
        self._dragging = False
        if moved < DRAG_SLOP:
            # A tap. Only the two affordances do anything: the stop button,
            # which ends the recording, and the close X, which dismisses the
            # pill and aborts the transcription with it. Anywhere else would
            # make the pill vanish or stop whenever a drag came up a pixel
            # short.
            sx, sy = self._drag_start_xy
            if self._in_stop_button(sx, sy):
                self._request_stop()
                return
            if (getattr(self, "toast_text", None) is None and sy <= HEIGHT
                    and sx >= WIDTH - CLOSE_HIT_W):
                # Closing the pill cancels the dictation, in any mode and at
                # any stage: recording stops, live typing stops, and nothing
                # more is typed or pasted. It used to end an auto-transcribe
                # recording - which pastes it - and left a push-to-talk one
                # running with nothing on screen.
                self._request_cancel()
                self.quit()
            return
        # The last motion's apply may still be queued behind this event;
        # land the final target now rather than leaving a frame of movement
        # behind (or dropping it entirely if the pill hides first).
        self._pos_flush_queued = False
        try:
            self._apply_position()
        except Exception:
            pass
        if os.environ.get("WHISPER_FLOW_HUD_DEBUG_DRAG"):
            print(f"[HUD] drag end pos={self._pos} moved={moved:.0f}",
                  flush=True)
        if self._near_home(self._pos):
            self._pos = None
            try:
                self._apply_position()
            except Exception:
                pass
            _forget_position(self._connector)
            print(f"[HUD] back at bottom-centre on {self._connector}",
                  flush=True)
            return
        _save_position(self._connector, *self._pos)
        print(f"[HUD] position saved for {self._connector}: {self._pos}", flush=True)

    def _in_stop_button(self, x, y):
        x0, y0, x1, y1 = self._stop_rect()
        return (self.stop_button and not self.processing
                and x0 <= x <= x1 and y0 <= y <= y1)

    def _hover_targets(self, x, y):
        """Which affordance the pointer is over.

        The button and the pill's own hover (the close X, the dimmed bars)
        are alternatives: hovering the button lights the button, hovering
        the pill lights the pill.
        """
        on_button = self._in_stop_button(x, y)
        self.stop_hover_target = 1.0 if on_button else 0.0
        self.want_hover = not on_button

    def _on_enter(self, _, x, y):
        # Enter carries the position too, so a pointer that lands on the
        # button and never moves still lights it.
        self._hover_targets(x / self._zoom, y / self._zoom)

    def _on_motion(self, _, x, y):
        self._hover_targets(x / self._zoom, y / self._zoom)

    def _on_leave(self, *_):
        self.want_hover = False
        self.stop_hover_target = 0.0

    def _on_tick(self, _widget, clock) -> bool:
        """One display frame. Never lets an exception end the animation:
        a tick callback that raises is removed, and a resident pill would
        then sit frozen on screen for the rest of the session."""
        now = clock.get_frame_time() / 1_000_000
        last, self._last_tick = self._last_tick, now
        # The first frame after parking has a gap of minutes behind it.
        dt = 1 / 60 if last is None else min(max(now - last, 0.0), 0.25)
        if last is not None:
            self._note_late_frame(now - last)
        try:
            self._frame(dt)
        except Exception as e:
            if not self._tick_failed:
                self._tick_failed = True
                print(f"[HUD] frame failed: {e!r}", flush=True)
        return GLib.SOURCE_CONTINUE

    def _note_late_frame(self, gap: float) -> None:
        """Into hud.log: a frame that came long after the one before, while
        the pill is up. "The waveform slows down" is this - the pill not
        drawn - or the recorder's levels arriving late, which the daemon's
        log reports (audio.py, _note_stall); the two logs tell them apart."""
        if gap < LATE_FRAME_S or not self.get_visible():
            return
        count = getattr(self, "_late_frames", 0) + 1
        self._late_frames = count
        if count <= LATE_FRAMES_LOGGED:
            print(f"[HUD] a frame came {gap * 1000:.0f}ms after the last"
                  f"{' while processing' if self.processing else ''}",
                  flush=True)

    def _frame(self, dt: float = 1 / 60):
        if self._resident and not self.get_visible():
            return True                 # parked between recordings
        if not self._placed:
            return True         # mapped, but not yet moved where it belongs
        now = time.monotonic()
        if self._fade_out_t0 is None:
            if getattr(self, "_fade_anchor", False):
                # The fade runs from the first frame anyone can see, not from
                # the order: a window takes a frame or two to come up, and a
                # clock started before it spends the fade's opening offscreen.
                self._fade_anchor = False
                self._fade_in_t0 = now
            t = (now - self._fade_in_t0) * 1000.0 / FADE_IN_MS
            self.alpha = _anim.fade_in_alpha(self._fade_in_from, t)
            grow_to, omega = 1.0, _anim.GROW_OMEGA
            # Only once the glass is opaque: the compositor blur cannot be
            # faded, so switching it while the pill is still translucent shows
            # a bare blurred patch with hard edges instead of a fade.
            if self.alpha >= 0.999 and self._blur is not None:
                self._blur.set_active(True)
        else:
            t = (now - self._fade_out_t0) * 1000.0 / FADE_OUT_MS
            self.alpha = _anim.fade_out_alpha(self._fade_out_from, t)
            grow_to, omega = EXIT_GROW, _anim.SHRINK_OMEGA
            if t >= 1.0:
                self._after_fade_out()
        self.grow, self.grow_v = _anim.spring_step(
            self.grow, self.grow_v, grow_to, omega, dt)
        if abs(grow_to - self.grow) < 1e-4 and abs(self.grow_v) < 1e-3:
            # At rest exactly: full size is scale 1, which hit testing
            # against unscaled coordinates relies on.
            self.grow, self.grow_v = grow_to, 0.0
        process_k = _per_frame(PROCESS_EASE, dt)
        self.process_mix += ((1.0 if self.processing else 0.0)
                             - self.process_mix) * process_k
        # Processing is past the microphone, whatever it was waiting on.
        dim_target = (WAITING_LIT if self.waiting and not self.processing
                      else 1.0)
        # The ease constants are per 60Hz frame; scaled to the frame that
        # actually elapsed, so a 144Hz display does not animate 2.4x faster.
        ready_k, hover_k = _per_frame(READY_EASE, dt), _per_frame(0.25, dt)
        level_k, risk_k = _per_frame(LEVEL_EASE, dt), _per_frame(RISK_EASE, dt)
        self.ready_mix += (dim_target - self.ready_mix) * ready_k
        self.hover += ((1.0 if self.want_hover else 0.0) - self.hover) * hover_k
        self.stop_hover += (self.stop_hover_target - self.stop_hover) * hover_k
        if self.processing:
            # The sweep, eased into from wherever the waveform stood; and
            # nothing is being cancelled once the recording is over.
            self.bars_now = None
            for i, target in enumerate(self._processing_levels(now)):
                self.shown[i] += (target - self.shown[i]) * level_k
            for i in range(BARS):
                self.echo_shown[i] -= self.echo_shown[i] * level_k
            self.bars_shift -= self.bars_shift * level_k
        else:
            # Recording: the row glides on at a steady pace, whatever rhythm
            # the levels arrived in. Each bar keeps the level it came in
            # with; only the two at the ends grow and fade.
            with self._levels_lock:
                self.scroll.advance(dt)
                self.bars_now = self.scroll.placed()
                self.shown, self.bars_shift = self.scroll.levels()
            self.echo_shown = [shadow for _, _, shadow, _
                               in self.bars_now[1:]]
        with self._levels_lock:
            risk_target = self.noise_risk
            lift_target = self.boost_lift
        self.shown_risk += (risk_target - self.shown_risk) * risk_k
        self.shown_lift += (lift_target - self.shown_lift) * risk_k
        self.area.queue_draw()
        return True

    @property
    def level_file(self) -> str:
        return getattr(self, "_level_file", "")

    @level_file.setter
    def level_file(self, value: str) -> None:
        # Set before the wake, so the reader finds the path when it wakes.
        self._level_file = value or ""
        wake = getattr(self, "_level_wake", None)
        if value and wake is not None:
            wake.set()

    def _processing_levels(self, now):
        """Bar heights for the processing sweep. See hud_anim.sweep."""
        return _anim.sweep(now - self._processing_t0, BARS)

    def _levels_loop(self):
        """Follow the level file on its own thread, off the render path.

        This is disk I/O - an open, a seek and a read - and it used to run on
        the main loop between frames. Every stall on the filesystem landed
        squarely in a frame, on the one thread that has 16ms to do everything
        and is also the thread GTK draws on. Reading here leaves the main
        loop doing nothing but drawing what has already arrived.

        The main loop is never made to wait on this thread either: it takes
        the lock only to copy out the levels, and never holds it across a
        read.
        """
        while not self._levels_done.is_set():
            if not self.level_file:
                # Parked: nothing to follow. Sleep until a recording names a
                # file (the setter wakes this) rather than polling fifty
                # times a second all day. Cleared after the wait, and the
                # path is read again before sleeping: a wake can be lost
                # only if the path was already there to read.
                self._level_wake.wait(1.0)
                self._level_wake.clear()
                continue
            if self._levels_done.wait(LEVEL_POLL_S):
                break
            path = self.level_file
            if not path:
                continue
            # The daemon deletes the level file when the recording ends. If
            # it is gone this overlay has been orphaned - it must never sit
            # on screen forever because whoever spawned it failed to.
            if not os.path.exists(path):
                # Decided on the main loop, against the file the pill is
                # following *then*. Clearing it from here raced the next
                # recording: its show could land between this thread reading
                # the old path and the quit it queued, and the quit took the
                # new pill down for the whole of a recording that had only
                # just started.
                GLib.idle_add(self._level_file_gone, path)
                self._levels_done.wait(LEVEL_POLL_S * 5)
                continue
            # An overlay spawned per recording has no pipe to be told
            # anything on - that is Windows-only - so the daemon leaves a
            # marker beside the level file and this notices it. One poll of
            # latency, against a processing step measured in seconds.
            if not self.processing and os.path.exists(path + PROCESSING_SUFFIX):
                GLib.idle_add(self.begin_processing)
                continue
            if self.processing:
                continue        # no more levels are coming; do not read
            first_read = self.level_pos == 0
            try:
                with open(path, "rb") as handle:
                    handle.seek(0, 2)
                    count = handle.tell() // 4
                    if count <= self.level_pos:
                        continue
                    handle.seek(self.level_pos * 4)
                    data = handle.read((count - self.level_pos) * 4)
                    self.level_pos = count
                values = struct.unpack("<%di" % (len(data) // 4), data)
            except Exception:
                continue
            self._note_level_gap()
            boosted = self._boosted(path)
            # With the boost the peak may come down to a whisper's: the
            # room is taken off below it (hud_anim.bar_level), so the
            # bars do not dance in a quiet room for it.
            peak_floor = 0.0 if boosted else PEAK_FLOOR
            decay = BOOST_PEAK_DECAY if boosted else PEAK_DECAY

            # Read before the lock, like the levels: the render loop takes it
            # every frame and must never wait on the disk behind it.
            echoes = self._read_echo(path)
            levels, shadows = [], []
            with self._levels_lock:
                if boosted and first_read:
                    # From the first word, not after PEAK_FLOOR has decayed
                    # to a whisper's size over a second and a half.
                    self.peak = 0.0
                floor = _anim.room_floor(self._rms_history) if boosted else 0.0
                for value in values:
                    value = abs(value)
                    if value > LEVEL_CEILING:
                        # A bad value still holds its frame's place, or every
                        # shadow after it would stand behind the wrong bar.
                        levels.append(levels[-1] if levels else 0.0)
                        continue
                    self.peak = max(self.peak * decay, float(value),
                                    peak_floor)
                    levels.append(_anim.bar_level(
                        value, self.peak, floor, boosted, LEVEL_GAMMA))
                    self._rms_history.append(float(value))
                for value in echoes:
                    value = abs(value)
                    if value > LEVEL_CEILING:
                        shadows.append(0.0)
                        continue
                    # Against the same scale as the bars in front, so the
                    # part that stands above them is in proportion.
                    self.peak = max(self.peak, float(value))
                    shadows.append(_anim.bar_level(
                        value, self.peak, floor, boosted, LEVEL_GAMMA))
                self.scroll.push(levels, shadows)
                if self._rms_history:
                    # None is a pause: keep the colour the last words
                    # earned instead of judging the silence.
                    risk, lift = _anim.hearing(self._rms_history, boosted)
                    if risk is not None:
                        self.noise_risk = risk
                    if lift is not None:
                        self.boost_lift = lift

    def _note_level_gap(self) -> None:
        """Log a level that arrived long after the one before it."""
        now = time.monotonic()
        last, self._levels_at = self._levels_at, now
        if last is None or now - last < LEVEL_GAP_S:
            return
        self._level_gaps += 1
        if self._level_gaps <= LEVEL_GAPS_LOGGED:
            print(f"[HUD] no audio levels for {(now - last) * 1000:.0f}ms; "
                  f"the waveform kept time through it", flush=True)

    def _read_echo(self, path: str) -> tuple:
        """The levels before echo cancelling written since the last poll,
        or nothing when no canceller is running for this recording."""
        try:
            with open(path + ECHO_SUFFIX, "rb") as handle:
                handle.seek(0, 2)
                count = handle.tell() // 4
                if count <= self.echo_pos:
                    return ()
                handle.seek(self.echo_pos * 4)
                data = handle.read((count - self.echo_pos) * 4)
                self.echo_pos = count
            return struct.unpack("<%di" % (len(data) // 4), data)
        except Exception:
            return ()

    def _boosted(self, path: str) -> bool:
        """Whether Boost voice is on for the recording at `path`. Asked once
        per recording: the daemon leaves the marker before the pill is
        shown, and the setting does not change under a recording."""
        cached = getattr(self, "_boost_for", None)
        if cached is None or cached[0] != path:
            cached = (path, os.path.exists(path + BOOST_SUFFIX))
            self._boost_for = cached
        return cached[1]

    def _watchdog(self):
        """The lifetime cap, which no longer has a level timer to live on."""
        if not self._check_lifetime():
            return False
        if IS_WINDOWS and self._is_up():
            # Whatever moved, shrank or covered it, and whether or not
            # Windows said so, a pill that is up is put back within half a
            # second.
            self._keep_placed_win32()
        return True

    def _outline(self, cr, x, y, w, h):
        """The overlay's silhouette, which is not the same shape on Windows.

        With acrylic behind it the shape is not ours to choose: a window
        region does not clip a material, so whatever DWM rounds the window
        to is what the pill is - a rounded rectangle at the system radius.
        Drawing the capsule over that would put our outline inside the
        material's own edge, with frost showing past it at both ends.

        Everywhere else, the squircle: continuous curvature into the caps,
        which is the shape this overlay is meant to have. The stop button is
        its own small capsule, drawn separately; this path is always the pill.
        """
        if self._style == "accent-acrylic":
            _round_rect(cr, x, y, w, h, DWM_CORNER_RADIUS)
        else:
            _squircle(cr, x, y, w, h)

    def _paint_chrome(self, cr, w, h, a):
        """Everything about the pill that is not the dot or the waveform.

        Depends only on the alpha, which is why it can be cached: the fill,
        the rim and the outline are the same picture on every frame once the
        fade is over.

        The outline used to be drawn after the bars, to be certain nothing
        painted over it. It is safe here - the waveform stops well inside
        the glass - and it has to be here for the cache to hold all of it.

        The pill is the top HEIGHT of the window; with the stop button the
        window is taller, and the tab is drawn (and blurred) separately, so
        the chrome never reaches past the pill's own edge.
        """
        # Always the pill's own height, never the window's. The window can
        # be taller than HEIGHT - the hanging stop button - and if it has
        # not shrunk back yet, drawing the chrome to the window's height
        # grows the capsule over the tab instead of leaving the tab hanging.
        pill_h = HEIGHT
        inner = STROKE_W / 2
        material = (ACRYLIC_TINT_ALPHA if self._style == "accent-acrylic"
                    else MATERIAL_ALPHA)
        self._outline(cr, inner, inner, w - 2 * inner, pill_h - 2 * inner)
        cr.set_source_rgba(*MATERIAL_RGB, material * a)
        cr.fill()

        # Everything to the border is clipped to the pill, so strokes centred
        # on the outline only paint inwards.
        cr.save()
        self._outline(cr, 0, 0, w, pill_h)
        cr.clip()

        # Opaque rim covering the blur region's staircase. The region is
        # built from rectangles and cannot be antialiased, so its curved ends
        # are ragged; this hides that boundary rather than leaving it on show.
        # Not over acrylic: DWM blurs the whole window, there is no staircase
        # to hide, and the rim would only be a dark border inside the frost.
        if self._style != "accent-acrylic":
            self._outline(cr, 0, 0, w, pill_h)
            cr.set_line_width(2 * EDGE_COVER)
            cr.set_source_rgba(*MATERIAL_RGB, EDGE_COVER_ALPHA * a)
            cr.stroke()
        cr.restore()

        # Solid and fully opaque: a translucent hairline picks up whatever is
        # behind the glass and reads as a ragged edge rather than a clean one.
        self._outline(cr, inner, inner, w - 2 * inner, pill_h - 2 * inner)
        cr.set_line_width(STROKE_W)
        cr.set_source_rgba(*STROKE_RGB, a)
        cr.stroke()

    def _chrome_surface(self, w, h):
        """The chrome at full opacity, drawn once and kept."""
        size = (int(math.ceil(w)), int(math.ceil(h)))
        if self._chrome is not None and self._chrome_size == size:
            return self._chrome
        # In the screen's own pixels on Windows, so that a scaled pill is
        # drawn large rather than enlarged. The cache goes with every resize,
        # and a change of scale is one.
        dots = self._monitor_scale() if IS_WINDOWS else 1.0
        surface = cairo.ImageSurface(
            cairo.FORMAT_ARGB32, math.ceil(size[0] * dots),
            math.ceil(size[1] * dots))
        surface.set_device_scale(dots, dots)
        context = cairo.Context(surface)
        context.set_antialias(cairo.ANTIALIAS_BEST)
        self._paint_chrome(context, w, h, 1.0)
        self._chrome = surface
        self._chrome_size = size
        return surface

    def _draw_spinner(self, cr, mid, a, size=1.0):
        """A turning arc where the recording dot was.

        Same place, same size envelope, so the pill does not appear to
        rearrange itself when the recording stops - only the thing in that
        spot changes what it is doing.
        """
        t = time.monotonic() - self._processing_t0
        radius = DOT_R * PROCESS_RING_R * size
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        cr.set_line_width(1.8 * SIZE_SCALE)

        cr.new_path()
        cr.set_source_rgba(*INK_RGB, 0.14 * a)
        cr.arc(DOT_X, mid, radius, 0, 2 * math.pi)
        cr.stroke()

        head = _anim.spinner_angle(t)
        cr.new_path()
        cr.set_source_rgba(*INK_RGB, a)
        cr.arc(DOT_X, mid, radius, head, head + _anim.ARC)
        cr.stroke()

    def _draw(self, area, cr, w, h):
        self._draws += 1
        # The capsule is as wide as what it says, never as wide as the
        # window happens to be: a window left too big by a display change
        # is then a few transparent pixels, not a stretched pill.
        zoom = self._zoom
        if zoom != 1.0:
            cr.scale(zoom, zoom)
            w, h = w / zoom, h / zoom
        want = self._window_width()
        w = want if w > want - 1.5 else w    # a rounding short is not narrow
        if not getattr(self, "_drew", False):
            self._drew = True
            _mark("first draw")
        a = self.alpha
        if _TIMING and (a < 0.999 or self._quitting):
            # Every frame of a fade, with its opacity: whether a fade is
            # really drawn step by step, or only its first and last frames,
            # can only be read off a machine that runs it.
            _mark(f"fade frame alpha={a:.3f}"
                  f"{' out' if self._quitting else ''}")
        # The pill's own centre, not the window's: the stop button hangs
        # below the pill, so the window can be taller than it.
        mid = HEIGHT / 2

        cr.save()
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        cr.restore()

        cr.set_antialias(cairo.ANTIALIAS_BEST)

        # Scale with the fade, about the centre. Exactly 1 at rest, so hit
        # testing against unscaled widget coordinates stays correct. Applied
        # after the clear, which must cover the whole surface untransformed.
        # About the pill's centre, not the window's: with the stop tab
        # hanging below, the window's centre is lower and the pill would
        # drift upward as it grew.
        grow = getattr(self, "grow", a)
        scale = 1.0 - FADE_SCALE * (1.0 - grow)
        cr.save()
        cr.translate(w / 2.0, mid)
        cr.scale(scale, scale)
        cr.translate(-w / 2.0, -mid)

        # The stop tab is drawn first so the pill's complete capsule sits
        # on top of it. The tab tucks a few pixels under the pill and the
        # rest hangs below - an extrusion, not a notch carved into the glass.
        if self.stop_button and not self.processing:
            self._draw_stop_button(cr, a)

        # On Wayland the compositor blurs behind the surface and this tint
        # sits over the frost. On Windows it depends what the window got:
        # acrylic arrives already blurred and tinted, so the full material
        # over the top would flatten it back into the slab it replaced.
        # The chrome, from a cached image whenever it can be. None of it -
        # fill, rim, outline - depends on anything but
        # the alpha, and the alpha is 1 for all but the 200ms of a fade. It
        # was being rebuilt sixty times a second regardless: ten outline
        # paths and a gradient per frame, for a picture identical to the
        # last one.
        if a >= 0.999:
            cr.set_source_surface(self._chrome_surface(w, h), 0, 0)
            cr.paint()
        else:
            self._paint_chrome(cr, w, h, a)

        # A text label owns the whole capsule while it is up: words
        # instead of the waveform, in the same glass.
        # What the pill says fades up inside it when it changes on screen.
        content = (self._content_mix(time.monotonic())
                   if hasattr(self, "_content_t0") else 1.0)
        if self.toast_text is not None:
            self._draw_toast_text(cr, w, mid, a * content)
            cr.restore()
            return
        a *= content

        # How lit the dot and bars are: dim until the microphone is live.
        lit = self.ready_mix
        # Listening to processing, as a crossfade: 0 is the dot and the
        # noise ink, 1 the spinner and the processing ink.
        mix = getattr(self, "process_mix",
                      1.0 if self.processing else 0.0)
        # Live recording: wave + dot tint by noise / transcription risk
        # (white → amber → red), green while Boost voice lifts a quiet
        # voice. Processing sweeps in the secondary ink.
        risk_rgb = _anim.hearing_rgb(self.shown_risk,
                                     getattr(self, "shown_lift", 0.0))
        wave_rgb = tuple(r + (p - r) * mix
                         for r, p in zip(risk_rgb, PROCESS_RGB))

        if mix > 0.001:
            self._draw_spinner(cr, mid, a * mix, 0.6 + 0.4 * mix)
        if mix < 0.999:
            elapsed = time.monotonic() - self.start
            breathe = 0.62 + 0.38 * (0.5 + 0.5 * math.sin(elapsed * 3.0))
            # Dot follows the same risk colour so the whole pill reads one
            # status, not white bars next to a forever-red mic. No halo
            # round it: a glow is a soft shadow by another name. It shrinks
            # into the spinner's centre as the spinner opens round it.
            cr.set_source_rgba(*risk_rgb, breathe * a * lit * (1.0 - mix))
            cr.arc(DOT_X, mid, DOT_R * (1.0 - 0.5 * mix), 0, 2 * math.pi)
            cr.fill()

        # Bars as round-capped strokes rather than filled rounded rects.
        # A capsule BAR_W wide is exactly a line of width BAR_W with round
        # caps, drawn between the centres of its end caps - the same shape
        # from one path operation instead of four arcs. Ninety filled paths
        # a frame was the single largest cost in here.
        # First and last bar sit exactly on the slot's edges, so the
        # waveform is centred in the pill and the two margins match.
        step = (WAVE_R - WAVE_L - BAR_W) / float(max(1, BARS - 1))
        dim = (1.0 - 0.55 * self.hover) * lit
        half_cap = BAR_W / 2
        # Recording, the row is mid-glide (hud_anim.Scroll): bars between
        # slots, and the two at the ends shrinking out and growing in. Any
        # other time each bar stands in its own slot.
        placed = getattr(self, "bars_now", None)
        if not placed:
            cancelled = getattr(self, "echo_shown", None) or [0.0] * BARS
            shift = getattr(self, "bars_shift", 0.0)
            placed = [(i + shift, level, shadow, 1.0) for i, (level, shadow)
                      in enumerate(zip(self.shown, cancelled))]
        ends = []
        for slot, level, shadow, weight in placed:
            if weight <= 0.0:
                continue
            reach = max(0.0, max(BAR_W, level * weight * BAR_MAX * 2) / 2
                        - half_cap)
            back = max(0.0, max(BAR_W, shadow * weight * BAR_MAX * 2) / 2
                       - half_cap)
            ends.append((WAVE_L + slot * step + half_cap, reach, level,
                         back, weight))

        cr.set_line_cap(cairo.LINE_CAP_ROUND)

        cr.set_line_width(BAR_W)
        # Behind them, what echo cancelling took out: the level before
        # cancelling, drawn only where it stands clear of the bar in front,
        # and with a gap round that bar - the bars are partly see-through,
        # and grey under them muddied the voice they show.
        if mix < 0.999:
            cr.set_source_rgba(*CANCELLED_RGB, dim * a * (1.0 - mix))
            drawn = False
            for x, reach, level, back, weight in ends:
                inner = reach + 2 * half_cap + CANCELLED_GAP
                if back <= inner:
                    continue
                for sign in (-1, 1):
                    cr.move_to(x, mid + sign * back)
                    cr.line_to(x, mid + sign * inner)
                drawn = True
            if drawn:
                cr.stroke()

        # Flat bars on the flat material: no cast shadow, no dark ring. Both
        # were there to lift the bars off a glossier pill than this one.
        # Per-bar alpha; colour is risk (or processing grey) for the whole row.
        red, green, blue = wave_rgb
        for x, reach, level, back, weight in ends:
            cr.set_source_rgba(red, green, blue,
                               (0.34 + 0.66 * level) * dim * a * weight)
            cr.move_to(x, mid - reach)
            cr.line_to(x, mid + reach)
            cr.stroke()

        if self.hover > 0.01:
            r = CLOSE_R
            cr.set_source_rgba(*INK_RGB, 0.85 * self.hover * a)
            cr.set_line_width(CLOSE_W)
            cr.move_to(CLOSE_X - r, mid - r)
            cr.line_to(CLOSE_X + r, mid + r)
            cr.move_to(CLOSE_X + r, mid - r)
            cr.line_to(CLOSE_X - r, mid + r)
            cr.stroke()

        cr.restore()

    def _draw_toast_text(self, cr, w, mid, a):
        """One centred label in the capsule: words instead of the waveform.

        Set with Pango, in the desktop's own UI font, so it is the same type
        as the settings window rather than cairo's toy "Sans". Centred on the
        font's line box, not on the ink of this one string: measured from
        the ink, a label with a descender sat higher than one without.
        """
        layout = self._toast_layout(cr, w)
        text = self.toast_text or ""
        key = (text, int(w))
        if getattr(self, "_toast_fit", (None, None))[0] != key:
            self._toast_fit = (key, _fit_toast(layout, text))
        layout.set_markup(self._toast_fit[1], -1)
        width, height = layout.get_pixel_size()
        cr.set_source_rgba(*INK_RGB, a)
        cr.move_to((w - width) / 2, mid - height / 2)
        _PangoCairo.show_layout(cr, layout)

    def _toast_width(self, text: str) -> int:
        """The capsule width that carries `text` whole, label and all.

        The text plus a cap's radius at each end, the same inset the label
        is set with. Never narrower than the pill, and never wider than
        TOAST_MAX_W or the screen: past that the name is cut in the middle.
        """
        try:
            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1, 1)
            layout = self._toast_layout(cairo.Context(surface), None)
            layout.set_markup(_toast_markup(text), -1)
            needed = layout.get_pixel_size()[0] + 2 * RADIUS + 2 * TOAST_PAD
        except Exception as e:
            print(f"[HUD] could not measure a label: {e}", flush=True)
            return WIDTH
        widest = TOAST_MAX_W
        if self._monitor is not None:
            widest = min(widest, self._monitor.get_geometry().width - 48)
        return int(max(WIDTH, min(widest, math.ceil(needed))))

    def _toast_layout(self, cr, w):
        """A one-line layout that ellipsizes in the middle to fit the capsule.

        In the middle, because a device name carries its meaning at both
        ends: Windows calls a microphone "Microphone Array (Realtek(R)
        Audio)", and cut at the end that is "Microphone Array (Re…".
        """
        global _Pango, _PangoCairo
        if _PangoCairo is None:
            # Only a toast needs it, and the pill is on the hot path of every
            # key press: loaded the first time a label is drawn, not at start.
            gi.require_version("Pango", "1.0")
            gi.require_version("PangoCairo", "1.0")
            from gi.repository import Pango as _Pango  # noqa: N814
            from gi.repository import PangoCairo as _PangoCairo  # noqa: N814
        layout = _PangoCairo.create_layout(cr)
        font = _Pango.FontDescription.from_string(_ui_font_family())
        font.set_weight(_Pango.Weight.MEDIUM)
        font.set_absolute_size(TOAST_PX * _Pango.SCALE)
        layout.set_font_description(font)
        if w is not None:
            layout.set_width(int((w - 2 * RADIUS) * _Pango.SCALE))
            layout.set_ellipsize(_Pango.EllipsizeMode.MIDDLE)
        layout.set_single_paragraph_mode(True)
        return layout

    def _draw_stop_button(self, cr, a):
        """The round-rect tab tucked under the pill's bottom centre.

        Flat top sits under the capsule; the bottom corners are the only
        curve that shows. Same glass as the pill so it reads as grown from
        it, not a chip floating underneath.
        """
        x0, y0, x1, y1 = self._stop_rect()
        bw, bh = x1 - x0, y1 - y0
        hov = self.stop_hover

        _bottom_round_rect(cr, x0, y0, bw, bh, STOP_BTN_R)
        material = (ACRYLIC_TINT_ALPHA if self._style == "accent-acrylic"
                    else MATERIAL_ALPHA)
        cr.set_source_rgba(*MATERIAL_RGB, material * a)
        if hov > 0.01:
            cr.fill_preserve()
            # The settings window's hover: white at 6%, nothing more.
            cr.set_source_rgba(1, 1, 1, 0.06 * hov * a)
        cr.fill()

        # Stroke only the hanging lip. The flat top lives under the pill
        # and must not draw a second rim across the capsule.
        inner = STROKE_W / 2
        cr.save()
        cr.rectangle(x0 - 2, HEIGHT, bw + 4, bh)
        cr.clip()
        _bottom_round_rect(cr, x0 + inner, y0 + inner,
                           bw - 2 * inner, bh - 2 * inner, STOP_BTN_R)
        cr.set_line_width(STROKE_W)
        cr.set_source_rgba(*STROKE_RGB, a)
        cr.stroke()
        cr.restore()

        # Stop mark, centred in the part that hangs below the pill.
        hang_top = HEIGHT
        hang_h = y1 - hang_top
        gx = x0 + (bw - STOP_GLYPH) / 2
        gy = hang_top + max(0.0, (hang_h - STOP_GLYPH) / 2)
        ink = tuple(s + (i - s) * hov for s, i in zip(PROCESS_RGB, INK_RGB))
        cr.set_source_rgba(*ink, a)
        _round_rect(cr, gx, gy, STOP_GLYPH, STOP_GLYPH, 1.6)
        cr.fill()


# Loaded on first use; see HudWindow._toast_layout.
_Pango = None
_PangoCairo = None
TOAST_PX = 12.0
# A label grows the capsule to fit, to this width at most (logical pixels),
# with this much air at each end beyond the cap's radius.
TOAST_MAX_W = 560
TOAST_PAD = 4


def _ui_font_family() -> str:
    """The desktop's UI font, the one the settings window is set in."""
    try:
        name = Gtk.Settings.get_default().props.gtk_font_name or ""
    except Exception:
        name = ""
    family = name.rsplit(" ", 1)[0] if name[-1:].isdigit() else name
    return family or "Sans"


def _fit_toast(layout, text: str) -> str:
    """The label's markup, cut to fit the layout's width.

    The label stays whole - without it a device name is a word on a pill
    nobody can place - and the name gives way, from its middle, where it
    carries the least: "Microphone Array (Intel® Smart…Microphones)".
    """
    markup = _toast_markup(text)
    layout.set_markup(markup, -1)
    name, sep, value = text.partition(": ")
    value = value.strip()
    if not layout.is_ellipsized() or not sep or not value:
        return markup
    keep = len(value)
    while keep > 4:
        keep -= 1
        head = (keep + 1) // 2
        short = value[:head].rstrip() + "…" + value[len(value) - (keep - head):].lstrip()
        markup = _toast_markup(f"{name}: {short}")
        layout.set_markup(markup, -1)
        if not layout.is_ellipsized():
            return markup
    return _toast_markup(text, label=False)


def _toast_markup(text: str, label: bool = True) -> str:
    """"Mic: AirPods Pro" as a label and its value.

    The label is in the secondary ink and the value in the primary one, so
    the eye lands on what changed. Text with no label is all primary; with
    `label` False only the value is set.
    """
    from html import escape
    name, sep, value = text.partition(": ")
    if not sep or not value.strip():
        return escape(text)
    if not label:
        return escape(value.strip())
    # The label in the reading weight, the value in the medium the pill is
    # set in: the eye goes to what changed, by ink and by weight.
    return (f'<span foreground="#a1a1aa" weight="normal">{escape(name)}</span>'
            f"  {escape(value.strip())}")


def _post(callback, *args):
    """Run an order on the main loop, ahead of the idle work.

    Every order goes through here at the same priority, so they still run in
    the order they were sent. GLib's idle default is the lowest priority there
    is, below the frame timer and everything GDK queues, and a pill that was
    asked for while the loop had anything else to do waited behind it.
    """
    GLib.idle_add(callback, *args, priority=GLib.PRIORITY_DEFAULT)


def _command_loop(win: "HudWindow"):
    """Read daemon orders from stdin. End of stream means the daemon is
    gone, which is the guarantee a resident overlay is never left behind."""
    try:
        # UTF-8, whatever the code page: the daemon writes a path from the
        # user's profile folder and microphone names, and either can hold
        # characters the locale's code page cannot.
        try:
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        for line in sys.stdin:
            command = line.strip()
            if command.startswith(("show", "prepare")):
                # "show <x>,<y> <stop-button> <path>". The point comes first
                # so the path, which may hold spaces, is simply the rest of
                # the line. A daemon that has no point to give sends "-";
                # the stop flag is 0 or 1, for whether this mode's overlay
                # should offer its stop button.
                _, _, rest = command.partition(" ")
                point, _, rest = rest.partition(" ")
                stop, _, path = rest.partition(" ")
                path = path.strip()
                # A press that came before this overlay was up is replayed
                # from the pipe now, however long ago it was. If its recording
                # has ended the daemon has already deleted the level file, and
                # putting the pill up for it is a flash for nothing - the
                # level thread would close it again the moment it looked.
                if path and not os.path.exists(path):
                    print(f"[HUD] ignoring {command.split(' ', 1)[0]}: that "
                          f"recording is already over", flush=True)
                    continue
                # "prepare" is the same order sent at the key press, before
                # the microphone is open; "show" follows once it is.
                _post(win.begin_prepare if command.startswith("prepare")
                      else win.begin_show, path,
                      "" if point in ("", "-") else point,
                      stop == "1")
            elif command == "processing":
                _post(win.begin_processing)
            elif command.startswith("toast "):
                _post(win.begin_toast, command[6:].strip())
            elif command == "hide":
                _post(win.begin_hide)
            elif command.startswith("ping "):
                # Answered from the main loop, never from here: this thread
                # reads the pipe even while the loop is hung, and an answer
                # from it would vouch for a window nothing is drawing.
                _post(win.answer_ping, command[5:].strip())
            elif command == "quit":
                os._exit(0)
    except Exception:
        pass
    os._exit(0)


# Where the daemon asked to be told the overlay is ready. Kept in step with
# hud.READY_FILE_ENV, which is not imported: see PROCESSING_SUFFIX there.
READY_FILE_ENV = "WHISPER_FLOW_HUD_READY_FILE"
# Where a health check is answered, beside the ready marker. Kept in step
# with hud.PONG_SUFFIX.
PONG_SUFFIX = ".pong"
# How long a freshly shown pill is given to draw its first frames before a
# health check judges it. Kept in step with nothing: the daemon's wait for an
# answer is longer than this by design.
HEALTH_SETTLE_S = 0.5


def _leave_pong(seq: str, status: str) -> None:
    """Answer a health check, beside the ready marker: "<seq> <status>".

    Written whole and then renamed into place, so the daemon never reads half
    an answer. The rename is retried because on Windows it fails while the
    daemon has the old answer open for the instant it takes to read it.
    """
    path = os.environ.get(READY_FILE_ENV)
    if not path:
        return
    target = path + PONG_SUFFIX
    scratch = target + ".tmp"
    try:
        with open(scratch, "w", encoding="utf-8") as answer:
            answer.write(f"{seq} {status}")
    except OSError as e:
        print(f"[HUD] could not answer the health check: {e}", flush=True)
        return
    for _ in range(20):
        try:
            os.replace(scratch, target)
            break
        except OSError:
            time.sleep(0.01)
    if status != "ok":
        print(f"[HUD] health check {seq}: {status}", flush=True)


def _signal_ready() -> None:
    """Tell the daemon this overlay can take orders.

    A file, because a windowed frozen build has no stdout the daemon could
    read - the overlay's prints reach hud.log through a tee and nowhere else.
    Written once, after the window is built and the command thread is
    reading; whatever was sent before that is already waiting in the pipe.
    """
    print(f"[HUD] ready {time.time():.6f}", flush=True)
    path = os.environ.get(READY_FILE_ENV)
    if not path:
        return
    try:
        with open(path, "w") as marker:
            marker.write(str(time.time()))
    except OSError as e:
        print(f"[HUD] could not leave the ready marker: {e}", flush=True)


def _tee_hud_output() -> None:
    # A persistent copy of everything the overlay prints, so a crash leaves
    # evidence even when the daemon that spawned it is gone.
    try:
        _log_dir = os.path.join(os.path.expanduser("~"), ".config",
                                "whisper-flow")
        os.makedirs(_log_dir, exist_ok=True)
        _log_path = os.path.join(_log_dir, "hud.log")

        class _Tee:
            def __init__(self, stream, path):
                self._stream = stream
                self._file = open(path, "a", buffering=1, encoding="utf-8",
                                  errors="replace")

            def write(self, data):
                try:
                    self._file.write(data)
                except OSError:
                    pass
                try:
                    if self._stream is not None:
                        self._stream.write(data)
                except OSError:
                    pass
                return len(data)

            def flush(self):
                try:
                    self._file.flush()
                except OSError:
                    pass
                try:
                    if self._stream is not None:
                        self._stream.flush()
                except OSError:
                    pass

            def __getattr__(self, name):
                return getattr(self._stream, name)

        sys.stdout = _Tee(sys.stdout, _log_path)
        sys.stderr = _Tee(sys.stderr, _log_path)
        print(f"[HUD] log -> {_log_path}", flush=True)
    except Exception:
        pass


def main() -> int:
    _tee_hud_output()
    level_file = os.environ.get("WHISPER_FLOW_HUD_LEVEL_FILE", "")
    monitor = os.environ.get("WHISPER_FLOW_HUD_MONITOR") or None
    # Only when the daemon says so: run by hand, stdin is inherited and would
    # reach end of stream at once, closing the overlay immediately.
    resident = os.environ.get("WHISPER_FLOW_HUD_RESIDENT") == "1"
    print(f"[HUD] starting level_file={level_file} monitor={monitor}",
          flush=True)

    # A plain window and main loop, not Gtk.Application: registering an
    # application id costs a D-Bus round trip before anything can be drawn,
    # and this window is opened every time the user starts talking.
    #
    # Which also means nothing here opens the display for us. GtkApplication
    # calls gtk_init() during startup; without one it is this process's job,
    # and GTK 4 does not check. Constructing a window with no display walked
    # off a null pointer deep inside GTK's style machinery, so the overlay
    # died with an access violation before its first frame - no traceback,
    # no window, and a daemon that went on believing it had one. Every test
    # that drives HudWindow called Gtk.init() itself, so this was the one
    # line no test covered.
    if not Gtk.init_check():
        print("[HUD] no display: GTK could not be initialised", flush=True)
        return 1

    loop = GLib.MainLoop()
    win = HudWindow(level_file, monitor, on_quit=loop.quit, resident=resident)
    win.connect("close-request", lambda *_: (win.quit(), False)[1])
    if resident:
        # Realize now so the window, its HWND and its styling all exist
        # before the first show; a show is then just a map, not a build.
        win.realize()
        threading.Thread(target=_command_loop, args=(win,), daemon=True,
                         name="whisper-flow-hud-commands").start()
        _signal_ready()
    else:
        # A standalone label (WHISPER_FLOW_HUD_TEXT): the capsule shows
        # words for a few seconds and then the process leaves, no
        # recording involved.
        toast = os.environ.get("WHISPER_FLOW_HUD_TEXT", "").strip()
        if toast:
            win.begin_toast(toast)
        else:
            win.present()
    _mark("present() returned")
    loop.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

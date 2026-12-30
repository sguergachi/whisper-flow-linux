"""The settings window: GTK4 + libadwaita, with real backdrop blur on Wayland.

Runs as its own process (``python -m whisper_flow.settings_gtk``), like every
other window this app shows - the daemon's pystray loop and GTK each demand
their own main thread. One window on both platforms; there has been no
tkinter version of it for some time.

The blur is the HUD's own path: ext-background-effect-v1, with a region
tracing the window's rounded corners, and it only engages on Wayland with a
compositor that offers the protocol (KWin does). Everywhere else the window
keeps the stock opaque Adwaita look, which is the point of having a fallback
rather than a failure.

Saving writes the .env file and restarts the daemon so the new values apply
immediately. There is no "restart later" step: if a restart is needed, it
happens as part of Save.

UI thread rule
--------------
The GTK main loop must never block. PortAudio, ``systemctl``, disk writes,
and network downloads run only on worker threads. Results return via
``GLib.idle_add``. If something feels frozen, something has broken this rule.
"""

import contextlib
import ctypes
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

# Measured from the click, not from this import. The daemon stamps the moment
# it launched us into the environment, so these numbers include the process
# start - which in a frozen build is a real part of what the user waits for
# and is invisible from inside. Wall clock rather than monotonic because it
# has to mean the same thing in two processes.
_T0 = float(os.environ.get("WHISPER_FLOW_TOOL_T0") or 0.0) or time.time()


def _mark(label: str, since: float | None = None) -> None:
    """Report a stage of opening this window, in ms since the click.

    To a file, not to stdout. A PyInstaller windowed build leaves sys.stdout
    as None, and print() silently returns when it is - so the first round of
    these went nowhere at all and the log came back with no sign the window
    had ever been opened. The daemon names the file and reads it back into
    the log the tray menu shows.

    `since` is for a window that was built before anyone asked for it: the
    stages of that build are measured from the process start as usual, but
    the number that matters afterwards is measured from the click, which
    happens minutes or hours later.
    """
    elapsed = (time.time() - (_T0 if since is None else since)) * 1000
    line = f"[SETTINGS] +{elapsed:6.0f}ms {label}"
    path = os.environ.get("WHISPER_FLOW_TOOL_LOG")
    if path:
        # One route or the other, never both. The daemon reads the file *and*
        # drains our stdout, so writing to each printed every stage twice in
        # the log - which reads as the window having been built twice.
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            return
        except OSError:
            pass                # fall through and print; better than silence
    try:
        print(line, flush=True)     # a source checkout still has a console
    except Exception:
        pass


def _prefetch_the_config_stack() -> None:
    """Load the non-GTK imports while GTK is still loading.

    They are independent and were strictly serial: GTK first, then 720ms of
    pydantic-settings, measured, purely so Config can exist. Nothing about
    that ordering is required - the window needs both before it can draw and
    does not care which finishes first - so the slower half starts here and
    runs alongside the GTK import below.

    Python's per-module import locks make the duplicate import safe: whichever
    thread arrives second waits for the first rather than doing the work twice.
    Failures are ignored because the real import below will raise them again,
    in the place that can report them.
    """
    def work():
        try:
            import whisper_flow.backend      # noqa: F401
            import whisper_flow.config       # noqa: F401
        except Exception:
            pass

    threading.Thread(target=work, daemon=True,
                     name="whisper-flow-settings-prefetch").start()


_prefetch_the_config_stack()

import gi  # noqa: E402

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, GObject, Gtk, Pango  # noqa: E402

_mark("gtk imported")

from . import (envfile, restart, settings_def,  # noqa: E402
               settings_single, updater, wayland_blur)
from .backend import GPU_MODELS, LocalBackend  # noqa: E402
from .config import Config, reload_config  # noqa: E402
from .logging import log, set_logging_enabled  # noqa: E402
from .version import build_version  # noqa: E402

_mark("imports done")

WIDTH, HEIGHT = 920, 820
# Room the window leaves on a screen too short for HEIGHT: a taskbar or
# panel, and the title bar a desktop may draw over it.
SCREEN_MARGIN = 72


def _window_height() -> int:
    """HEIGHT, or less on a screen that cannot hold it.

    The window is a fixed size, so on a 768px laptop panel a taller one
    would simply run off the bottom, Save bar and all. The shortest
    monitor decides, since the window may open on any of them.
    """
    try:
        monitors = Gdk.Display.get_default().get_monitors()
        heights = [monitors.get_item(i).get_geometry().height
                   for i in range(monitors.get_n_items())]
        heights = [h for h in heights if h > 0]
        if heights:
            return max(480, min(HEIGHT, min(heights) - SCREEN_MARGIN))
    except Exception:
        pass
    return HEIGHT
# The page grid, in 8px steps. Every page is one column of COLUMN px - the
# cards' own width - and never less than GUTTER of empty space either side
# of it, however narrow the window. A wider window only widens the margins.
COLUMN = 504
GUTTER = 48
PAGE_WIDTH = COLUMN + 2 * GUTTER   # the clamp's width: column and gutters
# A model row's slot changing what it shows - download, progress, chosen.
# Short: a crossfade in place is a confirmation, not an event to watch.
SLOT_FADE_MS = 150
# From the right edge of the meters to the right edge of the model list:
# the 32px slot, the gap between a row's suffixes and the row's own end
# padding. The column captions in the list's header stop this far short of
# its edge, which puts each caption over its column of meters.
SIDEBAR_WIDTH = 210
MODEL_SLOT_TRAIL = 32 + 6 + 12 + 2   # and the list's 1px border, twice
# The save bar comes up over 220ms and goes in 150: an exit is quicker than
# an entrance. Gone at once when the keyboard put it away (Ctrl+S, Esc).
SAVE_BAR_IN_MS = 220
SAVE_BAR_OUT_MS = 150
CORNER_RADIUS = 12      # Adwaita's window corner radius

# Every icon this window names, in one place so the frozen build can check
# that the bundled theme actually has them. An icon GTK cannot find is not an
# error it reports - it silently draws the broken-image glyph, which is what
# the view switcher showed for three of its four tabs while the fourth, which
# happens to be in the set GTK compiles into libgtk, looked perfectly fine.
SECTION_ICONS = {
    "Model": "audio-speakers-symbolic",
    "Hotkeys": "input-keyboard-symbolic",
    "Dictation": "audio-input-microphone-symbolic",
    "General": "emblem-system-symbolic",
}
# object-select-symbolic, not emblem-ok-symbolic: Adwaita 50 dropped the
# latter, and the running-daemon row would have drawn the broken-image glyph.
# The selftest caught it, which is the whole reason it checks these by name.
STATUS_ICONS = ("object-select-symbolic", "dialog-warning-symbolic")
# The copy button beside the version, on the About group, the download
# button in a model row's slot, and the start/restart button on Status.
ACTION_ICONS = ("edit-copy-symbolic", "folder-download-symbolic",
                "view-refresh-symbolic")
ICON_NAMES = tuple(SECTION_ICONS.values()) + STATUS_ICONS + ACTION_ICONS

CSS = b"""
/* Type. One family - the desktop's own UI font, at the size the desktop
   sets it - and contrast at the ends rather than steps in the middle:

     display 2.14em  700  -0.03em   the page's name
     body    1em     400            row names, values, the sidebar's pages
     small   0.857em 400            the line under a row, buttons, keycaps
     label   0.857em 600  CAPS +0.06em   a group's name

   The page's name is big and heavy, the group names small, spaced
   capitals: so the eye has a top and a bottom to the page, and the body
   between them stays quiet. 700 for the page and the app's name, 600 for
   a group, 500 for what is pressed (a model, a button, a keycap), 400 for
   what is read. Inks: #fafafa for what is read first, #a1a1aa for what
   explains it, #71717a never for text. */

/* Monochrome. Near-black surfaces, hairline borders, white for the one
   thing to press; colour is kept for what needs it - a warning, and the
   dot that says the app is running. Both spellings of each colour: the
   named one for libadwaita before 1.6, the variable for 1.6 and later. */
@define-color accent_bg_color #ededed;
@define-color accent_fg_color #0a0a0b;
@define-color accent_color #ededed;
@define-color window_bg_color #0a0a0b;
@define-color view_bg_color #0a0a0b;
@define-color headerbar_bg_color #0a0a0b;
@define-color headerbar_shade_color rgba(0, 0, 0, 0);
@define-color sidebar_bg_color #0a0a0b;
/* And the same when the window loses focus. libadwaita repaints the sidebar
   pane in its own backdrop colour (#28282c in dark) the moment focus goes,
   so the darkest part of the window became its brightest - a pale grey
   slab beside a black page, inverted for no reason a person could see. */
@define-color sidebar_backdrop_color #0a0a0b;
@define-color secondary_sidebar_bg_color #0a0a0b;
@define-color secondary_sidebar_backdrop_color #0a0a0b;
@define-color card_bg_color #141416;
@define-color card_shade_color rgba(0, 0, 0, 0);
@define-color popover_bg_color #18181b;
@define-color dialog_bg_color #18181b;

window.settings headerbar { box-shadow: none; }

/* The sidebar: four words, and a quiet fill for the page you are on.
   Nothing on it animates - it is driven by the arrow keys as often as by
   the mouse, and a selection that fades in reads as lag. */
.settings-sidebar { background-color: @window_bg_color; }
.settings-sidebar list.navigation-sidebar { background-color: transparent; }
.settings-sidebar list.navigation-sidebar > row {
    min-height: 34px;
    padding: 0 10px;
    border-radius: 8px;
    margin: 1px 8px;
    color: #a1a1aa;
    transition: none;
}
.settings-sidebar list.navigation-sidebar > row:hover {
    background-color: alpha(#ffffff, 0.05);
}
.settings-sidebar list.navigation-sidebar > row:selected {
    background-color: alpha(#ffffff, 0.10);
    color: #fafafa;
}
.sidebar-title { font-weight: 700; }

/* The page's column: close under the title bar, and room at its foot for
   the save bar to float over without covering the last row. */
preferencespage > scrolledwindow > viewport > clamp > box {
    margin-top: 6px;
    margin-bottom: 88px;
    margin-left: 48px;    /* GUTTER */
    margin-right: 48px;   /* GUTTER */
}

/* Group titles: small spaced capitals, muted but readable (about 7:1 on
   the background). A label over a card, not a line to read. */
preferencespage preferencesgroup > box > box.header label.heading {
    font-size: 0.857em;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #a1a1aa;
}

/* Except the first on each page, which is the page's name, and one line
   under it on what the page is for. */
preferencespage preferencesgroup.page-header > box > box.header label.heading {
    font-size: 2.14em;
    font-weight: 700;
    letter-spacing: -0.03em;
    text-transform: none;
    color: #fafafa;
}
preferencespage preferencesgroup.page-header > box > box.header label.dimmed {
    margin-top: 2px;
}

/* Cards: one hairline, no shadow, rows divided by the same line. */
preferencespage list.boxed-list {
    background-color: @card_bg_color;
    border: 1px solid alpha(#ffffff, 0.07);
    border-radius: 12px;
    box-shadow: none;
}
preferencespage list.boxed-list > row:not(:last-child),
preferencespage list.nested > row:not(:last-child) {
    border-bottom: 1px solid alpha(#ffffff, 0.06);
}
preferencespage list.nested { border-top: 1px solid alpha(#ffffff, 0.06); }
/* Figures that change - a download's percentage, a count - in digits of
   one width, so the text around them stays put. */
row .subtitle, .engine-line, .save-count { font-feature-settings: "tnum"; }

/* A white switch has a black knob, or the knob disappears into it. */
switch:checked > slider { background-color: #0a0a0b; }

/* The model list. Each row's right edge is one 32px slot: a download
   button, the ring of a download under way, or the check of the model in
   use. Grey until pointed at, so five rows of buttons are not five calls
   to action. */
.model-slot, .row-slot { min-width: 32px; min-height: 32px; }
button.model-action, button.row-action {
    min-width: 32px;
    min-height: 32px;
    padding: 0;
    color: #a1a1aa;
}
button.model-action:hover, button.row-action:hover { color: #fafafa; }
/* A download under way is the one live thing on the page: full white. */
button.model-stop { color: #fafafa; }
.model-chosen { color: #fafafa; }
/* Two lines to a model: the name, and what to choose it by. Room for both
   without crowding, and the second line quieter than the first. */
row.model-row { min-height: 64px; }
row.model-row .title { font-weight: 500; }
row.model-row .subtitle { color: #a1a1aa; opacity: 1; font-size: 0.857em; }
row.model-row.not-installed .title { color: alpha(#fafafa, 0.78); }
.model-meters { color: #fafafa; }
/* The meters' columns take the width of their caption, with a little air
   between them: the header and every row share each column's width
   through a size group. A single fixed width had to cover the widest
   caption on every font, and on Linux fonts it ate the room the longest
   model name needed. */
.model-column {
    font-size: 0.857em;
    color: #a1a1aa;
}
.model-warning { color: #fbbf24; font-size: 0.857em; }
.engine-line { font-size: 0.857em; color: #a1a1aa; }
/* A row's value, on its right: the version, whether the app is running. */
.row-value { color: #a1a1aa; font-feature-settings: "tnum"; }
button.quiet-action {
    min-height: 26px;
    padding: 0 10px;
    font-size: 0.857em;
    font-weight: 500;
    background-color: transparent;
    border: 1px solid alpha(#ffffff, 0.16);
    border-radius: 8px;
}
button.quiet-action:hover { background-color: alpha(#ffffff, 0.06); }

/* The unsaved-changes bar floats over the page, at its foot. Lifted by a
   lighter fill and a hairline, never a shadow: on Windows the window is
   see-through acrylic, and a soft shadow's half-transparent pixels let the
   backdrop through as a pale halo around the bar. */
.save-bar {
    margin: 0 0 24px 0;
    padding: 8px 8px 8px 16px;
    border-radius: 12px;
    background-color: #18181b;
    border: 1px solid alpha(#ffffff, 0.12);
    box-shadow: none;
}

/* Everything that floats over the page - the save bar, toasts, dialogs,
   dropdown lists - is one surface: #18181b, a hairline, a 12px corner, and
   no soft shadow (a pale halo on Windows acrylic). */
toast {
    background-color: #18181b;
    color: #fafafa;
    border: 1px solid alpha(#ffffff, 0.12);
    border-radius: 12px;
    box-shadow: none;
    margin-bottom: 24px;
}
toast button { color: #a1a1aa; }
toast button:hover { color: #fafafa; }
popover > contents {
    border: 1px solid alpha(#ffffff, 0.12);
    border-radius: 12px;
    box-shadow: none;
}
/* A tooltip is a floating surface, so it takes the same one. Adwaita paints
   it near-black at 80% alpha; on this near-black page and on Windows' acrylic
   that is white text with no box under it, which reads as no tooltip at all -
   the figures and explanations every row now keeps in its tooltip become
   unreadable exactly where they are needed. Opaque, so it always separates
   from whatever it is explaining, wherever it is drawn. */
tooltip.background {
    background-color: #18181b;
    background-clip: padding-box;
    border: 1px solid alpha(#ffffff, 0.12);
    color: #fafafa;
}
tooltip {
    border-radius: 10px;
    box-shadow: none;
}
window.messagedialog, window.dialog-action-area, dialog.alert > sheet {
    border: 1px solid alpha(#ffffff, 0.12);
    box-shadow: none;
}

/* Number steppers: outlined like every other secondary button, rather than
   two filled grey discs heavier than anything else on the row. */
spinbutton > button {
    background-color: transparent;
    border: 1px solid alpha(#ffffff, 0.14);
    color: #a1a1aa;
}
spinbutton > button:hover { background-color: alpha(#ffffff, 0.06); color: #fafafa; }
spinbutton > button:disabled { opacity: 0.35; }

/* Motion: quick and quiet. A press answers in 160ms with a slight scale,
   hover fills and colours fade in 150ms, and nothing is animated that the
   keyboard drives. Named properties, never "all"; ease-out, never ease-in.
   Transform, opacity and colour only: the Windows build draws with Cairo,
   in software, where anything that changes layout or blur costs a frame. */
window.settings button {
    transition: transform 160ms cubic-bezier(0.23, 1, 0.32, 1),
                background-color 150ms ease,
                color 150ms ease;
}
window.settings button:active { transform: scale(0.97); }
window.settings list.boxed-list > row {
    transition: background-color 150ms ease;
}
/* The device list, not the row: the row stays the width of the page and
   ellipsizes the one name it shows, while the popup you open to compare
   names is wide enough to read them. 520px is a long Windows device name
   inside a 760px window. Restored - it was lost
   resolving a merge, leaving the factory without the floor it needs for the
   case where the popover declines to grow past the row. */
.mic-row popover listview { min-width: 520px; }
/* Drawn level strip under Device (DrawingArea, not ProgressBar). */
.mic-meter {
    min-width: 160px;
    min-height: 14px;
    margin-left: 8px;
    margin-right: 8px;
}
.daemon-ok { color: #4ade80; }
.status-dot { min-width: 8px; min-height: 8px; border-radius: 99px;
              margin: 0 4px; }
.status-dot.daemon-ok { background-color: #4ade80; }
.status-dot.daemon-bad { background-color: #f87171; }
/* A shortcut is drawn as keycaps, the way it is pressed, rather than as the
   text it is saved as. */
.hotkey-cap {
    min-width: 14px;
    padding: 2px 7px;
    border-radius: 6px;
    font-size: 0.857em;
    font-weight: 500;
    color: #e4e4e7;
    background-color: alpha(#ffffff, 0.05);
    border: 1px solid alpha(#ffffff, 0.14);
}
.hotkey-hint { color: #a1a1aa; }
/* Listening: an edge of its own, not just a hover-like fill. The fill and
   the edge come in together, over 150ms; they go at once, because what ends
   a capture is a key press. */
window.settings list.boxed-list > row.hotkey-row { transition: none; }
window.settings list.boxed-list > row.hotkey-row.capturing {
    background-color: alpha(#ffffff, 0.06);
    box-shadow: inset 0 0 0 1px alpha(#ffffff, 0.45);
    transition: background-color 150ms ease, box-shadow 150ms ease;
}
.daemon-bad { color: #f87171; }
"""


# Only loaded once compositor blur is confirmed, so none of this can reach a
# window that has no frost behind it to show.
#
# Frosting the window alone was not enough to see: libadwaita paints the
# page, the viewport and every preferences card from its own named colours,
# and those are opaque. They cover all but a few pixels of margin, so the
# blur was real and invisible at the same time. Overriding the names frosts
# what the eye actually sees, rather than chasing widget selectors that
# change between libadwaita releases.
# Windows only, and applied before the window is realized rather than after.
#
# GTK keeps a transparent margin around the window to draw its own drop
# shadow into, and sizes the surface to include it. DWM knows nothing about
# that margin and fills the whole window rectangle, so the backdrop appears
# as a rectangle standing well outside the rounded window. Removing the
# shadow is what shrinks the surface to the window - and it has to be in
# place before realize, because that is when the extents are computed.
#
# Unscoped, deliberately: the .blurred class is only added once a backdrop
# is confirmed, which is after realize and therefore too late for this.
CSS_WIN_FRAME = b"""
decoration, decoration:backdrop {
    box-shadow: none;
    margin: 0;
    border-radius: 0;
}
"""

# Windows acrylic frost. Applied only after accent acrylic is confirmed.
#
# CSS_BLUR (shared with Wayland) sets window_bg_color to 0.66 near-black and
# paints the window that way. On Wayland that *is* the material. On Windows
# acrylic is already tinted by ACCENT_TINT_DARK, so the same fill (and every
# Adwaita node that uses @window_bg_color) flattens the blur into a solid
# slab - which is exactly "I used to see acrylic and now I do not".
#
# Named colours are overridden here at a higher priority than CSS_BLUR.
# Selectors clear every intermediate node; one opaque box in the chain
# hides the whole backdrop.
CSS_WIN_BACKDROP = b"""
@define-color window_bg_color rgba(0, 0, 0, 0);
@define-color view_bg_color rgba(0, 0, 0, 0);
@define-color headerbar_bg_color rgba(0, 0, 0, 0);
@define-color sidebar_bg_color rgba(0, 0, 0, 0);
@define-color secondary_sidebar_bg_color rgba(0, 0, 0, 0);
@define-color sidebar_backdrop_color rgba(0, 0, 0, 0);
@define-color secondary_sidebar_backdrop_color rgba(0, 0, 0, 0);

/* Every node between the surface and the content. */
window.blurred,
window.blurred > .background,
window.blurred > widget,
window.blurred windowhandle,
window.blurred box,
window.blurred toolbarview,
window.blurred .toolbar-view,
window.blurred stack,
window.blurred viewstack,
window.blurred overlay,
window.blurred toastoverlay,
window.blurred .toast-overlay,
window.blurred scrolledwindow,
window.blurred viewport,
window.blurred preferencespage,
window.blurred preferencesgroup,
window.blurred clamp,
window.blurred headerbar,
window.blurred overlaysplitview,
window.blurred .settings-sidebar,
window.blurred list.navigation-sidebar { background-color: transparent; background-image: none; }

/* Except the save bar, which floats over rows and has to cover them: the
   rule above clears every box, and left it a see-through outline. */
window.blurred box.save-bar { background-color: #18181b; }

/* And except the tooltip. Its window is a direct child of this window's
   node and carries the same .background class, so the clear above erased
   its fill - leaving white text and a hairline floating over the page with
   nothing behind them. That is what a tooltip looked like on Windows. */
window.blurred > tooltip.background { background-color: #18181b; }

/* DWM rounds the window; GTK must paint square so frost is not clipped short. */
window.blurred,
window.blurred > .background { border-radius: 0; }

window.blurred headerbar { box-shadow: none; border-color: transparent; }

/* Cards stay lightly lifted so content still reads on the acrylic. */
window.blurred .boxed-list,
window.blurred list.boxed-list,
window.blurred listview.boxed-list {
    background-color: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: none;
}
"""

CSS_BLUR = b"""
@define-color window_bg_color rgba(22, 23, 29, 0.66);
@define-color view_bg_color rgba(22, 23, 29, 0.0);
@define-color headerbar_bg_color rgba(22, 23, 29, 0.0);
@define-color card_bg_color rgba(255, 255, 255, 0.055);
@define-color popover_bg_color rgba(30, 31, 38, 0.94);
@define-color dialog_bg_color rgba(24, 25, 31, 0.94);

window.blurred,
window.blurred > .background { background-color: rgba(22, 23, 29, 0.66); }

/* Each layer between the window and the cards draws its own background.
   Any one of them left opaque hides the frost under everything above it. */
window.blurred headerbar,
window.blurred .toolbar-view,
window.blurred scrolledwindow,
window.blurred viewport,
window.blurred preferencespage,
window.blurred preferencesgroup,
window.blurred clamp,
window.blurred overlaysplitview,
window.blurred .settings-sidebar,
window.blurred list.navigation-sidebar { background-color: transparent; background-image: none; }
window.blurred headerbar { box-shadow: none; border-color: transparent; }

/* Glass, not a slab: a hairline of light and a barely-there fill, so the
   card reads as sitting in the blur rather than on top of it. */
window.blurred .boxed-list,
window.blurred list.boxed-list,
window.blurred listview.boxed-list {
    background-color: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: none;
}
window.blurred row,
window.blurred row.activatable { background-color: transparent; }
window.blurred row.activatable:hover {
    background-color: rgba(255, 255, 255, 0.05);
}

/* The switcher is chrome, not content: let it float on the frost. */
window.blurred viewswitcher button:not(:checked) { background-color: transparent; }
window.blurred viewswitcher button:checked {
    background-color: rgba(255, 255, 255, 0.10);
}

window.blurred box.save-bar { background-color: #18181b; }

/* A tooltip is a native popup and its node sits directly under this
   window's node with the same .background class, so the glass fill above
   landed on it. It floats: give it its own surface at the usual corner. */
window.blurred > tooltip.background { background-color: #18181b; }

/* The unsaved-changes banner, on the frost rather than on a filled strip. */
window.blurred banner > revealer > widget {
    background-color: rgba(255, 255, 255, 0.09);
}
"""


def _load_css(provider, css: bytes):
    """Feed CSS to a provider, whichever call this GTK offers.

    load_from_data() has always taken the length as a second argument. Older
    introspection data annotated it as the array's own length, so PyGObject
    filled it in and the one-argument call worked; newer data does not, and
    the same call raises TypeError instead. This window builds itself inside
    an activate handler, where GObject prints the traceback and carries on -
    so on Windows the process sat there for as long as you left it, holding
    no window and reporting no error.

    load_from_string() has no length to get wrong and has been there since GTK
    4.12, so it is the call everywhere it exists. The fallback is for GTK
    before that, where the one-argument form is the correct one.
    """
    if hasattr(provider, "load_from_string"):
        provider.load_from_string(css.decode())
    else:
        provider.load_from_data(css)


# Keysyms for "switch input source". Most Linux layouts and input methods
# bind Ctrl+Shift+Space (and friends) to this, and deliver the keysym instead
# of the space it was pressed on. Without this the capture records only
# "ctrl+shift", which is a shortcut that fires on every Ctrl+Shift chord.
_GROUP_SWITCH_KEYSYMS = frozenset({
    Gdk.KEY_ISO_Next_Group,
    Gdk.KEY_ISO_Prev_Group,
    Gdk.KEY_ISO_First_Group,
    Gdk.KEY_ISO_Last_Group,
    Gdk.KEY_ISO_Group_Latch,
    Gdk.KEY_ISO_Group_Shift,
    Gdk.KEY_Multi_key,
})


def _state_has_modifier(state: int) -> bool:
    """Whether the GDK state holds any modifier meaningful to a hotkey."""
    mask = (Gdk.ModifierType.CONTROL_MASK | Gdk.ModifierType.SHIFT_MASK
            | Gdk.ModifierType.ALT_MASK | Gdk.ModifierType.SUPER_MASK
            | Gdk.ModifierType.META_MASK | Gdk.ModifierType.HYPER_MASK
            | Gdk.ModifierType.LOCK_MASK)
    return bool(int(state) & int(mask))


def _gdk_key_to_hotkey_part(keyval: int, state: int = 0) -> str | None:
    """Map a GDK keyval to the config name the hotkey listeners understand.

    Returns None for keys that cannot be part of a binding (unknown, pure
    dead keys, etc.). Modifiers and a-z / 0-9 / F-keys / a few named keys
    match what hotkey_evdev and hotkey_win parse.

    `state` is the GDK modifier mask from the same event. It decides what
    the layout-switch keysyms stand for: see _GROUP_SWITCH_KEYSYMS.
    """
    keyval = Gdk.keyval_to_lower(keyval)
    if keyval in (Gdk.KEY_Control_L, Gdk.KEY_Control_R):
        return "ctrl"
    if keyval in (Gdk.KEY_Alt_L, Gdk.KEY_Alt_R):
        return "alt"
    if keyval in (Gdk.KEY_Shift_L, Gdk.KEY_Shift_R):
        return "shift"
    if keyval in (Gdk.KEY_Super_L, Gdk.KEY_Super_R,
                  Gdk.KEY_Hyper_L, Gdk.KEY_Hyper_R):
        return "super"
    # Meta is Super on many layouts; keep it out of the Alt bucket.
    if keyval in (Gdk.KEY_Meta_L, Gdk.KEY_Meta_R):
        return "super"
    if keyval == Gdk.KEY_space:
        return "space"
    # Layout-switch keysyms. On Linux, Ctrl+Shift+Space is most layouts' and
    # input methods' "switch input source" shortcut, and by the time the key
    # arrives here it has already been turned into ISO_Next_Group or one of
    # its siblings - so the capture would silently record "ctrl+shift" and
    # the user would save a shortcut that fires on every Ctrl+Shift chord.
    # With a modifier held the physical key behind these is space, which is
    # the chord the user is actually recording. Without one they are a plain
    # layout toggle and stay unrecordable.
    if keyval in _GROUP_SWITCH_KEYSYMS and _state_has_modifier(state):
        return "space"
    if keyval in (Gdk.KEY_Escape,):
        return "escape"
    if keyval in (Gdk.KEY_BackSpace,):
        return "backspace"
    if keyval in (Gdk.KEY_Tab, Gdk.KEY_ISO_Left_Tab):
        return "tab"
    if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter):
        return "enter"
    if keyval == Gdk.KEY_Caps_Lock:
        return "capslock"
    # a-z
    if Gdk.KEY_a <= keyval <= Gdk.KEY_z:
        return chr(ord("a") + (keyval - Gdk.KEY_a))
    # 0-9 (top row and keypad)
    if Gdk.KEY_0 <= keyval <= Gdk.KEY_9:
        return chr(ord("0") + (keyval - Gdk.KEY_0))
    if Gdk.KEY_KP_0 <= keyval <= Gdk.KEY_KP_9:
        return chr(ord("0") + (keyval - Gdk.KEY_KP_0))
    # F1–F24
    if Gdk.KEY_F1 <= keyval <= Gdk.KEY_F12:
        return f"f{1 + (keyval - Gdk.KEY_F1)}"
    if Gdk.KEY_F13 <= keyval <= Gdk.KEY_F24:
        return f"f{13 + (keyval - Gdk.KEY_F13)}"
    return None


def _wide_list_factory(row) -> Gtk.SignalListItemFactory:
    """Dropdown rows that keep their full text, however long it is.

    AdwComboRow's stock factory ellipsizes to the width of the closed row.
    A plain Gtk.Label does not ellipsize at all, and GtkDropDown's popover
    propagates its natural width, so the popup grows to fit the widest entry
    instead of truncating all of them to the same useless prefix.

    The tick is the other half of what the stock factory does, and replacing
    the factory is what lost it: an open list of twenty near-identical device
    names with nothing marking the one in use. The row this list belongs to
    is asked which that is, rather than the list's own selection model - the
    popup builds a fresh one, so on the frame the list first appears its idea
    of the selection is not yet the row's.

    Hidden by opacity, not by visibility: an invisible tick takes no width,
    so every row would shift sideways as the selection moved.
    """
    factory = Gtk.SignalListItemFactory()
    shown = set()

    def mark(item):
        item.get_child().get_last_child().set_opacity(
            1.0 if item.get_position() == row.get_selected() else 0.0)

    def setup(_factory, item):
        box = Gtk.Box(spacing=12)
        box.append(Gtk.Label(xalign=0.0, hexpand=True))
        box.append(Gtk.Image(icon_name="object-select-symbolic"))
        item.set_child(box)

    def bind(_factory, item):
        value = item.get_item()
        item.get_child().get_first_child().set_text(
            value.get_string() if value else "")
        shown.add(item)
        mark(item)

    def unbind(_factory, item):
        shown.discard(item)

    def selection_changed(*_args):
        for item in shown:
            mark(item)

    factory.connect("setup", setup)
    factory.connect("bind", bind)
    factory.connect("unbind", unbind)
    row.connect("notify::selected", selection_changed)
    return factory


_MIC_WRAPPER = re.compile(r"Microphone(?: Array)? \((.+)\)$")


def _unwrapped_mic_name(text: str) -> str:
    """'System default · Microphone (Logi USB Headset)' -> 'System default ·
    Logi USB Headset'. Only the closed row's value: it sits beside the word
    Microphone already."""
    head, sep, name = text.rpartition(" · ")
    match = _MIC_WRAPPER.fullmatch(name)
    return f"{head}{sep}{match.group(1)}" if match else text


def _closed_value_factory() -> Gtk.SignalListItemFactory:
    """The chosen microphone, in full, on the closed Device row.

    AdwComboRow caps the value it shows at twenty characters, so the first
    row - "System default · " and then the microphone it resolves to - was
    cut off right after "Microphone", which is the part every device name
    shares. The row has the width for the whole name, so the value takes
    it - less the "Microphone (...)" Windows wraps around a name, which on
    a row titled Microphone says it twice. Still ellipsized: a narrow
    window shortens the name rather than growing to fit it. The full name
    is the tooltip either way, and the open list's.
    """
    factory = Gtk.SignalListItemFactory()

    def setup(_factory, item):
        label = Gtk.Label(xalign=1.0)
        label.set_ellipsize(Pango.EllipsizeMode.END)
        item.set_child(label)

    def bind(_factory, item):
        value = item.get_item()
        text = value.get_string() if value else ""
        label = item.get_child()
        label.set_text(_unwrapped_mic_name(text))
        label.set_tooltip_text(text or None)

    factory.connect("setup", setup)
    factory.connect("bind", bind)
    return factory


def _gobject_pointer(obj) -> int:
    """Address of the underlying GObject, via PyGObject's capsule."""
    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return ctypes.pythonapi.PyCapsule_GetPointer(obj.__gpointer__, None)


# Windows host APIs we will not open for capture. PortAudio still lists them
# (one physical mic becomes four rows), but DirectSound hangs the settings
# Test meter and freezes the UI, and WDM-KS is exclusive kernel streaming
# that fails whenever anything else holds the endpoint. Recording picks
# the best API of each microphone itself; the dropdown offers each
# microphone once and never a backend by name.
# The predicate lives in audio.py so capture and the dropdown agree.


def _host_api_supported(api: str) -> bool:
    """Whether this PortAudio host API is safe to offer for capture."""
    from .audio import host_api_supported
    return host_api_supported(api)


def _enumerate_mics() -> tuple[list[tuple[int, str]], str]:
    """Physical microphones plus the name of the system default input.

    The pair travels together: the default's name is only true of the
    enumeration that read it, so it is returned with that list rather
    than left in a module global for the next caller to pair with a
    different one. The name is empty when it could not be read.
    """
    try:
        import pyaudio
        from .audio import physical_capture_devices
        try:
            pa = pyaudio.PyAudio()
        except Exception as e:
            log(f"[SETTINGS] could not open the audio system: {e}")
            return [], ""
        try:
            try:
                default_name = str(
                    pa.get_default_input_device_info().get("name", "") or "")
            except Exception:
                default_name = ""
            raw = []
            count = pa.get_device_count()
            for i in range(count):
                # A device that vanishes mid-enumeration (unplugged headset,
                # dead Bluetooth) raises from get_device_info_by_index; one
                # missing row must not lose the whole list.
                try:
                    info = pa.get_device_info_by_index(i)
                    if int(info.get("maxInputChannels", 0)) <= 0:
                        continue
                    raw.append((i, str(info.get("name", f"device {i}")),
                                _host_api_name(pa, info)))
                except Exception:
                    continue
            return ([(i, name) for i, name, _api in
                     physical_capture_devices(raw)], default_name)
        finally:
            pa.terminate()
    except Exception as e:
        log(f"[SETTINGS] could not list microphones: {e}")
        return [], ""


def _list_input_devices() -> list[tuple[int, str]]:
    """(index, name) for every physical microphone, or nothing if down.

    One row per microphone, on the capture path recording will use:
    PortAudio enumerates each device once per Windows audio API - MME,
    DirectSound, WASAPI, WDM-KS - so one headset used to be four rows
    with the same name, differing only in a suffix nobody should have
    to decode. `audio.physical_capture_devices` keeps the best row of
    each (WASAPI on Windows) and drops the rest, so the name here is
    just the microphone's name: no index, no API, nothing to learn.
    """
    return _enumerate_mics()[0]


def _system_default_label(devices: list, default_name: str) -> str:
    """The first dropdown row: which microphone the system default is.

    "System default" alone asks the user to trust a promise; naming the
    microphone it resolves to - the full name, matched across MME's
    truncated spelling - makes the promise checkable at a glance.
    """
    if default_name:
        try:
            from .audio import default_capture_index
            index = default_capture_index(
                [(i, name, "") for i, name in devices], default_name)
        except Exception:
            index = None
        if index is not None:
            name = next((n for i, n in devices if i == index), "")
            if name:
                return f"System default · {name}"
    return "System default"


def _remap_unsupported_mic(index: int) -> int | None:
    """Worker-thread: best-API twin of a saved index the list no longer shows.

    The dropdown lists each microphone once, on its best API, so a saved
    MME, DirectSound or WDM-KS index is not among its rows. Recording
    rematches the same way; this is so the row shows the microphone
    that will actually open, on the path it will actually use.
    """
    try:
        import pyaudio
        from .audio import rematch_capture_index

        try:
            pa = pyaudio.PyAudio()
        except Exception as e:
            log(f"[SETTINGS] could not rematch microphone {index}: {e}")
            return None
        try:
            devices = []
            for i in range(pa.get_device_count()):
                try:
                    info = pa.get_device_info_by_index(i)
                    if int(info.get("maxInputChannels", 0)) <= 0:
                        continue
                    api = _host_api_name(pa, info)
                    name = str(info.get("name", f"device {i}"))
                    devices.append((i, name, api))
                except Exception:
                    continue
            return rematch_capture_index(index, devices)
        finally:
            pa.terminate()
    except Exception as e:
        log(f"[SETTINGS] could not rematch microphone {index}: {e}")
        return None


def _list_devices_and_remap(
        configured: int | None,
        name: str | None = None) -> tuple[list[tuple[int, str]], int | None, str]:
    """Physical devices, the index the dropdown should land on, and the
    name of the system default input.

    ``configured`` is followed by ``name`` when Windows has renumbered the
    devices since it was chosen, and rematched when it is missing from the
    list (a saved MME/DirectSound/WDM-KS row). None means System default.
    """
    devices, default_name = _enumerate_mics()
    if configured is None:
        return devices, None, default_name
    if name:
        from .audio import _same_device
        here = dict(devices).get(configured)
        if here is None or not _same_device(here, name):
            for index, listed in devices:
                if _same_device(listed, name):
                    return devices, index, default_name
    if any(i == configured for i, _ in devices):
        return devices, configured, default_name
    return devices, _remap_unsupported_mic(configured), default_name


def _env_quoted(text: str) -> str:
    """A .env value that reads back as `text`: device names have spaces,
    brackets, and now and then a '#'."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


@contextlib.contextmanager
def _suppress_alsa_for_meter():
    """Quiet ALSA chatter while the Device meter opens a capture stream.

    Same problem the recorder has: PortAudio's ALSA backend prints probe
    noise on stderr for every device it walks, and that lands in the
    settings process log while nobody is diagnosing the audio stack.
    """
    with open(os.devnull, "w") as devnull:
        old_stderr = sys.stderr
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stderr = old_stderr


def _meter_native_rate(pa, device) -> int:
    """Sample rate the device actually runs at (never assume 16 kHz)."""
    try:
        if device is not None:
            info = pa.get_device_info_by_index(device)
        else:
            info = pa.get_default_input_device_info()
        native = int(info.get("defaultSampleRate") or 0)
        if native > 0:
            return native
    except Exception:
        pass
    return 16000


def _linux_shared_input_index(pa) -> int | None:
    """ALSA PCM that shares with PipeWire/Pulse, or None.

    Hardware nodes PipeWire already holds are missing or EBUSY. The
    pulse/pipewire/default PCMs are how a second process (settings Test)
    hears the same microphone the desktop is using. Prefer pulse, then
    pipewire, then default — PortAudio's own default is often `default`,
    but pulse is the one that actually follows the session source.
    """
    if sys.platform == "win32":
        return None
    prefer = ("pulse", "pipewire", "default")
    found: dict[str, int] = {}
    try:
        for i in range(pa.get_device_count()):
            try:
                info = pa.get_device_info_by_index(i)
            except Exception:
                continue
            if int(info.get("maxInputChannels") or 0) <= 0:
                continue
            name = str(info.get("name", "")).strip().lower()
            if name in prefer and name not in found:
                found[name] = i
    except Exception:
        return None
    for name in prefer:
        if name in found:
            return found[name]
    return None


def _resolve_meter_device(pa, device):
    """Device index to open for Test: the one recording would open.

    Test that listens to a different microphone than dictation will use
    proves nothing, so System default (None) resolves here exactly the
    way the recorder resolves it. On Windows that is the OS default
    input, matched by name, on its best API - opening None would take
    PortAudio's own default through MME and could light up a different
    device entirely. On Linux it is the shared Pulse/PipeWire PCM, so
    Test does not try a hw: node the session already owns.
    """
    if device is not None:
        return device
    if sys.platform == "win32":
        try:
            from .audio import default_capture_index
            raw = []
            for i in range(pa.get_device_count()):
                try:
                    info = pa.get_device_info_by_index(i)
                    if int(info.get("maxInputChannels", 0)) <= 0:
                        continue
                    raw.append((i, str(info.get("name", "")),
                                _host_api_name(pa, info)))
                except Exception:
                    continue
            try:
                default_name = str(
                    pa.get_default_input_device_info().get("name", "") or "")
            except Exception:
                default_name = ""
            resolved = default_capture_index(raw, default_name)
            if resolved is not None:
                return resolved
        except Exception:
            pass
        return device
    shared = _linux_shared_input_index(pa)
    return shared if shared is not None else device


def _meter_read_frames(stream, chunk: int) -> bytes:
    """Read one meter chunk, including when ALSA reports 0 available.

    PortAudio's ALSA/PipeWire backend often reports 0 frames available
    until a blocking read waits for the next period. Skipping those
    reads (``get_read_available() < 32``) left the Linux Test bar at
    zero and then toasted "sent no audio". WASAPI typically has a
    buffer waiting, so the available>0 branch still avoids a wait
    there.

    ``stream.read`` of ~20 ms runs on the meter worker thread. PyAudio
    0.2.14 releases the GIL around ``Pa_ReadStream``, so GTK stays
    responsive.
    """
    available = None
    try:
        available = int(stream.get_read_available())
    except Exception:
        available = None
    # PortAudio error codes are negative; treat them as "unknown".
    if available is not None and available < 0:
        available = None
    n = chunk if chunk else 512
    if available is not None and available > 0:
        n = min(available, n)
    return stream.read(n, exception_on_overflow=False)


def _open_meter_stream(pa, device):
    """Open a capture stream for the Device-row level meter.

    Worker-thread only. Uses the device's own rate so WASAPI shared mode
    accepts the open. Returns ``(stream, frames_per_read)`` or ``(None, 0)``.
    """
    import pyaudio

    device = _resolve_meter_device(pa, device)
    rate = _meter_native_rate(pa, device)
    # ~20 ms of audio per read when data is available.
    chunk = max(256, rate // 50)
    try:
        with _suppress_alsa_for_meter():
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=rate,
                input=True,
                input_device_index=device,
                frames_per_buffer=chunk,
            )
        return stream, chunk
    except Exception as e:
        log(f"[SETTINGS] mic meter could not open device {device}: {e}")
        return None, 0


def _close_meter_stream(stream) -> None:
    if stream is None:
        return
    try:
        if getattr(stream, "is_active", lambda: False)():
            stream.stop_stream()
    except Exception:
        pass
    try:
        stream.close()
    except Exception:
        pass


def _format_error(err) -> str:
    """One short line for a toast: OS errors without the errno prefix noise."""
    if err is None:
        return "unknown error"
    if isinstance(err, BaseException):
        if isinstance(err, PermissionError):
            return f"permission denied ({err.filename or 'file'})"
        if isinstance(err, FileNotFoundError):
            return f"not found ({err.filename or err})"
        if isinstance(err, OSError):
            detail = err.strerror or str(err)
            if err.filename:
                return f"{detail} ({err.filename})"
            return detail
        text = str(err).strip() or err.__class__.__name__
        return text
    text = str(err).strip()
    return text or "unknown error"


# Raw errors, in words a person can act on. The raw text stays one click
# away (Copy error) for whoever helps them.
_PLAIN_ERRORS = (
    (("HTTP Error 5", "Service Unavailable", "Bad Gateway", "Gateway Time"),
     "The download server isn't responding. Try again in a few minutes."),
    (("HTTP Error 404", "Not Found"),
     "The file wasn't found on the download server."),
    (("CERTIFICATE", "SSL", "certificate"),
     "A secure connection couldn't be made. A firewall or proxy may be "
     "blocking it."),
    (("timed out", "Timeout", "getaddrinfo", "Name or service not known",
      "name resolution", "Network is unreachable", "Connection refused",
      "Connection reset", "No route to host", "urlopen error"),
     "Can't reach the internet. Check your connection and try again."),
    (("No space left", "not enough space", "ENOSPC"),
     "There isn't enough free disk space."),
    (("Permission denied", "permission denied", "Access is denied"),
     "Whisper Flow isn't allowed to write there."),
)


def _plain_error(detail: str) -> str:
    """'HTTP Error 503: Service Unavailable' -> what it means, plainly."""
    text = detail or ""
    for needles, plain in _PLAIN_ERRORS:
        if any(n in text for n in needles):
            return plain
    return text


def _run_in_background(name: str, work, done=None) -> None:
    """Run ``work()`` off the GTK thread; optional ``done`` on the main loop.

    ``work`` may return a value or raise. When ``done`` is given it is always
    scheduled via ``GLib.idle_add`` as ``done(ok, result_or_error)`` so the
    GTK thread never waits on the worker. Call this for any disk, PortAudio,
    ``systemctl``, or network work that Save / Restart / downloads need.
    """
    def runner():
        try:
            result = work()
            payload = (True, result)
        except Exception as e:
            log(f"[SETTINGS] background {name} failed: {e}")
            payload = (False, e)
        if done is None:
            return

        def finish(p=payload):
            try:
                done(*p)
            except Exception as e:
                log(f"[SETTINGS] background {name} done-handler failed: {e}")
            return False            # idle_add: run once

        GLib.idle_add(finish)

    threading.Thread(target=runner, daemon=True,
                     name=f"whisper-flow-settings-{name}").start()


def _host_api_name(pa, info) -> str:
    """Which Windows audio API serves a device, "" if it cannot be read.

    Shortened the way the system does: PortAudio calls them "Windows WASAPI"
    and "Windows DirectSound", and the word is on every entry in the list, so
    it is on none of them here.
    """
    try:
        name = str(pa.get_host_api_info_by_index(info["hostApi"])["name"])
    except Exception:
        return ""
    prefix = "Windows "
    return name[len(prefix):] if name.startswith(prefix) else name


class _DirtyBanner:
    """Adw.Banner-shaped handle over the custom Save/Cancel strip.

    The dirty poll and tests already speak in set_title / set_revealed;
    the strip underneath is a Revealer because Adw.Banner only has one button
    and we need Cancel as well as Save.
    """

    def __init__(self, revealer: Gtk.Revealer, label: Gtk.Label):
        self._revealer = revealer
        self._label = label
        self.instant = False

    def set_title(self, title: str) -> None:
        self._label.set_text(title)

    def set_revealed(self, revealed: bool) -> None:
        revealed = bool(revealed)
        if revealed == self._revealer.get_reveal_child():
            return
        # Up a little slower than it goes away, and not animated at all when
        # a key sent it (Ctrl+S, Esc): the keyboard is the fast path, and
        # motion on it reads as lag.
        if revealed:
            duration = SAVE_BAR_IN_MS
        else:
            duration = 0 if self.instant else SAVE_BAR_OUT_MS
        self.instant = False
        self._revealer.set_transition_duration(duration)
        self._revealer.set_reveal_child(revealed)

    def get_revealed(self) -> bool:
        return bool(self._revealer.get_reveal_child())


# Spin adjustment (digits, step) per numeric field; anything not listed is a
# plain text row.
_SPIN = {
    "live_interval": (1, 0.1),
    "auto_stop_silence_duration": (1, 0.5),
    "max_recording_duration": (0, 30),
}

# Live Device-row meter. Absolute ref so ordinary speech (peaks ~1k–8k of
# int16) fills the bar; adaptive peak still prevents permanent pegging.
_MIC_METER_PEAK_FLOOR = 80.0
_MIC_METER_PEAK_DECAY = 0.90
_MIC_METER_LEVEL_GAMMA = 0.55
_MIC_METER_LEVEL_CEILING = 32767.0
# ~normal speech peak in int16; quieter mics still show via adaptive gain.
_MIC_METER_SPEECH_REF = 2500.0
# How fast the bar falls back once the voice stops: rising is instant, the
# way a meter answers a sound, and falling eases off over about this long,
# so a pause between words does not flicker the bar to nothing.
_MIC_METER_FALL_S = 0.12
# "off" means close the stream; None means the platform default input.
_MIC_METER_OFF = "off"


def _mic_level_from_rms(rms: float, peak: float) -> tuple[float, float]:
    """Map a frame level onto 0..1 and the peak used for adaptive gain.

    Pure so the test can pin the scaling without opening a microphone.
    Combines an absolute speech reference (so the bar moves even before the
    adaptive peak has learned the room) with adaptive gain for loud mics.
    """
    if rms <= 0:
        return 0.0, max(peak * _MIC_METER_PEAK_DECAY, _MIC_METER_PEAK_FLOOR)
    if rms > _MIC_METER_LEVEL_CEILING:
        rms = _MIC_METER_LEVEL_CEILING
    peak = max(peak * _MIC_METER_PEAK_DECAY, float(rms), _MIC_METER_PEAK_FLOOR)
    adaptive = min(1.0, (rms / peak) ** _MIC_METER_LEVEL_GAMMA)
    absolute = min(1.0, (rms / _MIC_METER_SPEECH_REF) ** _MIC_METER_LEVEL_GAMMA)
    # Absolute so a first word moves the bar; adaptive so a loud mic does
    # not sit pegged at full forever.
    level = max(absolute * 0.65, adaptive * 0.85)
    return min(1.0, level), peak


class _MicLevelStrip(Gtk.DrawingArea):
    """A single green fill bar. ProgressBar/LevelBar both fought Adwaita CSS
    and read as empty even when the fraction was non-zero."""

    def __init__(self):
        super().__init__()
        self._level = 0.0
        self._at = time.monotonic()
        self.set_content_width(160)
        self.set_content_height(14)
        self.set_hexpand(False)
        self.set_valign(Gtk.Align.CENTER)
        self.add_css_class("mic-meter")
        self.set_draw_func(self._draw)

    def set_level(self, level: float, instant: bool = False) -> None:
        import math
        level = max(0.0, min(1.0, float(level)))
        now = time.monotonic()
        if not instant and level < self._level:
            dt = min(0.25, max(0.0, now - self._at))
            level = max(level, self._level * math.exp(-dt / _MIC_METER_FALL_S))
            if level < 0.002:
                level = 0.0
        self._at = now
        if level == self._level:
            return
        self._level = level
        self.queue_draw()

    def get_level(self) -> float:
        return self._level

    @staticmethod
    def _draw(area, cr, width: int, height: int) -> None:
        # A slim rounded line in the middle of the strip: a hairline trough
        # at rest, filled white as the voice comes in.
        import math
        bar = 4.0
        top = (height - bar) / 2

        def pill(w):
            r = bar / 2
            cr.new_sub_path()
            cr.arc(r, top + r, r, math.pi / 2, 3 * math.pi / 2)
            cr.arc(w - r, top + r, r, 3 * math.pi / 2, math.pi / 2)
            cr.close_path()

        cr.set_source_rgba(1.0, 1.0, 1.0, 0.10)
        pill(width)
        cr.fill()
        fill = max(0.0, min(1.0, area._level)) * width
        if fill > bar:
            cr.set_source_rgba(0.98, 0.98, 0.98, 0.92)
            pill(fill)
            cr.fill()


class _ProgressRing(Gtk.DrawingArea):
    """Download progress as a ring the size of the icon it stands in for.

    It sits in the slot the download button left, inside a stop button: the
    small square in the middle is the stop. A bar beside the row's text was
    110px wide and pushed the row over; a ring the size of an icon moves
    nothing. Filled linearly - progress is a measurement, not an animation.
    """

    SIZE = 18

    def __init__(self, stop: bool = True):
        super().__init__()
        self._fraction = 0.0
        # Without the square where there is nothing to stop: an update's
        # download is one the user cannot take back half-way.
        self._stop = stop
        self.set_content_width(self.SIZE)
        self.set_content_height(self.SIZE)
        self.set_halign(Gtk.Align.CENTER)
        self.set_valign(Gtk.Align.CENTER)
        self.set_draw_func(self._draw)

    def set_fraction(self, fraction: float) -> None:
        fraction = max(0.0, min(1.0, float(fraction)))
        if fraction != self._fraction:
            self._fraction = fraction
            self.queue_draw()

    def get_fraction(self) -> float:
        return self._fraction

    @staticmethod
    def _draw(area, cr, width: int, height: int) -> None:
        import math
        try:
            color = area.get_color()            # GTK 4.10 and later
            r, g, b = color.red, color.green, color.blue
        except Exception:
            r = g = b = 0.98
        line = 2.0
        cx, cy = width / 2, height / 2
        radius = min(width, height) / 2 - line / 2
        cr.set_line_width(line)
        cr.set_source_rgba(r, g, b, 0.18)
        cr.arc(cx, cy, radius, 0, 2 * math.pi)
        cr.stroke()
        if area._fraction > 0:
            import cairo
            cr.set_line_cap(cairo.LINE_CAP_ROUND)
            cr.set_source_rgba(r, g, b, 0.95)
            start = -math.pi / 2
            cr.arc(cx, cy, radius, start, start + 2 * math.pi * area._fraction)
            cr.stroke()
        if not area._stop:
            return
        side = 6.0
        cr.set_source_rgba(r, g, b, 0.95)
        cr.rectangle(cx - side / 2, cy - side / 2, side, side)
        cr.fill()


class _Meter(Gtk.DrawingArea):
    """A rank from 1 to 5, as five bars rising left to right.

    The pill's own vocabulary - bars - at the size of a glyph, so a column
    of them down the model list reads at a glance as "this one is faster,
    that one is better", which a word on each row made you read six times.
    Lit bars in the primary ink, unlit ones a faint trace of it, so the
    scale is always there to measure against.
    """

    BARS = 5
    BAR_W = 3.0
    GAP = 2.0
    HEIGHT = 12

    def __init__(self, level: int):
        super().__init__()
        self._level = max(0, min(self.BARS, int(level)))
        width = self.BARS * self.BAR_W + (self.BARS - 1) * self.GAP
        self.set_content_width(int(math.ceil(width)))
        self.set_content_height(self.HEIGHT)
        self.set_halign(Gtk.Align.CENTER)
        self.set_valign(Gtk.Align.CENTER)
        self.set_draw_func(self._draw)

    def get_level(self) -> int:
        return self._level

    @staticmethod
    def _draw(area, cr, width: int, height: int) -> None:
        try:
            color = area.get_color()            # GTK 4.10 and later
            r, g, b = color.red, color.green, color.blue
        except Exception:
            r = g = b = 0.98
        bars = _Meter.BARS
        for i in range(bars):
            # Rising: the shortest bar is a third of the tallest.
            h = height * (1.0 + 2.0 * i / (bars - 1)) / 3.0
            x = i * (_Meter.BAR_W + _Meter.GAP)
            y = height - h
            radius = _Meter.BAR_W / 2
            cr.new_sub_path()
            cr.arc(x + radius, y + radius, radius, math.pi, 0)
            cr.arc(x + radius, y + h - radius, radius, 0, math.pi)
            cr.close_path()
            lit = i < area._level
            cr.set_source_rgba(r, g, b, 0.92 if lit else 0.16)
            cr.fill()


class _HotkeyRow(Adw.ActionRow):
    """A shortcut drawn as keycaps. Click it, then press the new keys.

    get_text() and set_text() are the saved form (ctrl+alt+space), so the
    row loads, saves and diffs like the entry rows beside it.
    """

    __gsignals__ = {"capture-ended": (GObject.SignalFlags.RUN_FIRST, None, ())}

    def __init__(self, title: str, subtitle: str = ""):
        super().__init__(title=title)
        if subtitle:
            # One line per row: what the setting does waits under the pointer.
            self.set_tooltip_text(subtitle)
        self.add_css_class("hotkey-row")
        self.set_activatable(True)
        self._text = ""
        self._before = ""
        self._capturing = False
        self._fresh = False     # capturing, and no key pressed yet
        self._caps = Gtk.Box(spacing=4, valign=Gtk.Align.CENTER)
        self.add_suffix(self._caps)
        self.connect("activated", lambda *_: self.start_capture())
        focus = Gtk.EventControllerFocus()
        focus.connect("leave", lambda *_: self.stop_capture())
        self.add_controller(focus)
        self._draw()

    def get_text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        self._text = text or ""
        self._fresh = False
        self._draw()

    def capturing(self) -> bool:
        return self._capturing

    def start_capture(self) -> None:
        if self._capturing:
            return
        self._before, self._capturing = self._text, True
        self._fresh = True
        self.add_css_class("capturing")
        self.grab_focus()
        self._draw()

    def stop_capture(self, restore: bool = False) -> None:
        if not self._capturing:
            return
        if restore:
            self._text = self._before
        self._capturing = self._fresh = False
        self.remove_css_class("capturing")
        self._draw()
        self.emit("capture-ended")

    def _draw(self) -> None:
        child = self._caps.get_first_child()
        while child is not None:
            following = child.get_next_sibling()
            self._caps.remove(child)
            child = following
        if self._capturing and self._fresh:
            hint = Gtk.Label(label="Press keys…")
            hint.add_css_class("hotkey-hint")
            self._caps.append(hint)
            return
        caps = settings_def.hotkey_caps(self._text,
                                        windows=sys.platform == "win32")
        if not caps:
            hint = Gtk.Label(label="Not set")
            hint.add_css_class("hotkey-hint")
            self._caps.append(hint)
        for cap in caps:
            label = Gtk.Label(label=cap)
            label.add_css_class("hotkey-cap")
            self._caps.append(label)


class SettingsWindow(Adw.ApplicationWindow):
    """The preferences window itself."""

    def __init__(self, application=None, config=None):
        super().__init__(title="WhisperFlow settings")
        if application is not None:
            # Registered, or closing the window leaves the process running.
            self.set_application(application)
        # Handed the one main() already built where there is one. Constructing
        # a second Config re-reads and re-validates the whole schema for an
        # answer this process is holding, and it happens on the path the user
        # is waiting on.
        self.config = config if config is not None else Config()
        self.backend = LocalBackend(self.config)
        self._current_model = self.backend.working_model()
        self._daemon_pid = restart.daemon_pid()
        self._show_t0 = _T0
        # Set while this process holds the one-settings-window lock. See
        # settings_single: the window says it is open, and anyone wanting a
        # second asks this one to come forward instead.
        self._single_held = False
        self._single_seen = 0.0
        _mark("config and backend read")
        self._working = False
        # The "Saving…" toast on screen, until what it waits on answers.
        self._progress_toast = None
        # One raise cycle and one backdrop re-apply at a time. A tray click
        # storm (clicks queue while the daemon's message loop is blocked, then
        # all arrive at once) used to schedule a fresh present + _finish_raise
        # pair and a DWM acrylic re-apply per click - the window died under
        # that churn on Windows (0xC0000005). Coalesced: the first click does
        # the work, the rest find a cycle already in flight.
        self._raise_pending = False
        self._backdrop_pending = False
        self._rows: dict[str, Gtk.Widget] = {}
        # Stable ViewStack children that hold each PreferencesPage. Speech is
        # rebuilt in place inside its host so tab order never changes and the
        # stack never reparents Hotkeys/Dictation/General mid-session (that
        # path access-violates on Windows once those pages have been shown).
        self._page_hosts: dict[str, Gtk.Box] = {}
        self._mic_display: dict[str, str] = {}
        # ComboRow values, published on notify::selected. Dirty-poll and
        # Save read this cache - reading ComboRow.get_selected() while the
        # device popover is open re-enters GTK and freezes the window.
        self._choice_values: dict[str, str] = {}
        self._mic_meter: _MicLevelStrip | None = None
        self._mic_test_button: Gtk.Button | None = None
        # At the foot of Hotkeys; greyed out while the shortcuts shown are
        # already the defaults.
        self._reset_hotkeys_button: Gtk.Button | None = None
        # Only True while the user has pressed Test. The meter never opens
        # the microphone just because settings is on screen.
        self._mic_meter_active = False
        # GLib source id for the meter paint timer; only armed during Test.
        self._mic_meter_tick_id = 0
        # Shared with the capture thread. Main thread writes the wanted
        # device; the thread opens/closes and publishes the drawn level.
        # The ComboRow is NOT read from the paint tick - doing that every
        # 50ms while the device popover is open re-enters GTK and freezes
        # the window. Device is published on Test and on selection-changed.
        self._mic_want_device = _MIC_METER_OFF   # int | None | "off"
        self._mic_drawn_level = 0.0
        # One-shot error from the capture thread (open failed), shown as toast.
        self._mic_meter_error: str | None = None
        self._mic_meter_lock = threading.Lock()
        self._mic_meter_stop = threading.Event()
        self._mic_meter_thread: threading.Thread | None = None
        self._model_checks: dict[str, Gtk.CheckButton] = {}
        self._model_rows: dict[str, Adw.ActionRow] = {}
        self._model_slots: dict[str, Gtk.Stack] = {}
        self._model_rings: dict[str, "_ProgressRing"] = {}
        self._model_items: dict[str, dict] = {}
        self._downloading_keys: set[str] | None = None
        self._progress_pending = None
        self._engine_button = None
        self._download_cancel: threading.Event | None = None
        self._downloading_model: str | None = None
        self._last_toast_title = ""
        self._last_error_dialog = None
        self._blur = None

        Adw.StyleManager.get_default().set_color_scheme(
            Adw.ColorScheme.FORCE_DARK)
        self._height = _window_height()
        self.set_default_size(WIDTH, self._height)
        # Fixed: the blur region is in surface-local coordinates and would
        # be stale the moment the window changed size.
        self.set_resizable(False)

        provider = Gtk.CssProvider()
        _load_css(provider, CSS)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        # Adwaita-specific icons (entry edit/apply affordances) live in
        # libadwaita's own resources; under a non-Adwaita icon theme - breeze
        # on KDE, for one - they are not on the lookup path and render as
        # the broken-image glyph on every text row.
        icon_theme = Gtk.IconTheme.get_for_display(Gdk.Display.get_default())
        icon_theme.add_resource_path("/org/gnome/Adwaita/icons")

        self._build()
        _mark("pages built")
        self._load()
        self._refresh_dirty()
        self._load_mics_in_background()
        GLib.timeout_add(400, self._refresh_dirty)
        GLib.timeout_add(2000, self._watch_the_daemon)
        # LevelBar paint timer is armed only for an active Test (see
        # _start_mic_test). Leaving it idle here keeps rebuilds free of
        # widget traffic on the Device row.
        self.connect("notify::visible", self._on_visible_for_mic_meter)
        self._win_frosted = False
        self._win_backdrop = None
        if sys.platform == "win32":
            # Undecorated, and before realize. GTK's client-side decoration
            # carries a shadow the surface is sized to include; DWM knows
            # nothing of it and fills the whole window rectangle, so the
            # backdrop appears as a rectangle standing outside the window.
            # The header bar is Adwaita's own and is unaffected - this drops
            # only the frame GTK draws around it. DWMWCP_ROUND supplies the
            # corners in its place.
            self.set_decorated(False)
            provider = Gtk.CssProvider()
            _load_css(provider, CSS_WIN_FRAME)
            Gtk.StyleContext.add_provider_for_display(
                Gdk.Display.get_default(), provider,
                Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 2)
            # Map, not only realize: prewarm realizes the window while it is
            # still hidden, and DWM often drops accent acrylic before the
            # first show. Re-applying on map is what makes Settings glass.
            self.connect("map", self._on_map_win32)
        self.connect("realize", self._on_realize)

    # ------------------------------------------------------ shown on request
    def show_for_click(self, at: float | None = None) -> bool:
        """Put a window that was built in advance on screen.

        The whole point of building it in advance is that this costs a map
        and nothing else, so what happens here has to stay small. The reload
        is the exception, and it is not optional: this window may have been
        built at login and asked for hours later, by which time the daemon
        could have downloaded a model, installed the GPU engine, or written
        the .env itself. Showing what was true at login would be showing the
        user stale settings and then saving them back.

        Only on the way up from hidden, though. Clicking Settings while this
        window is already open is someone asking for it to be raised, and
        re-reading the config there would throw away edits they have made and
        not yet saved. Skipped while a download is running too, because that
        owns these rows and holds progress bars this would drop mid-flight.
        """
        self._show_t0 = at or time.time()
        # One settings window at a time, whichever process made it. A window
        # on screen elsewhere (this daemon's earlier one, one left open across
        # a restart, one started by hand) is asked to come forward and this
        # one stays as it is.
        if not self.claim_single():
            return False
        if not self.get_visible() and not self._working:
            self._reload_from_disk()
            # Built at login, shown hours later: the app may have fetched a
            # release in between.
            row = getattr(self, "_update_row", None)
            if row is not None and row.get_visible():
                self._look_for_downloaded_update()
        self._raise_to_front()
        # Map re-applies acrylic; also nudge once on idle so a window that
        # was already mapped still gets a fresh composition attribute after
        # a long prewarm sleep. One queued apply at a time: a click storm
        # must not stack idle callbacks re-running the DWM calls.
        if sys.platform == "win32":
            if not self._backdrop_pending:
                self._backdrop_pending = True
                GLib.idle_add(self._backdrop_idle)
        return False                    # idle_add: run once

    def claim_single(self) -> bool:
        """Take the one-settings-window lock, or ask its holder to come forward.

        True when this window may show. False when another process's window
        is up: it has been asked to raise itself, and this one should stay as
        it is.
        """
        config_dir = self.config.config_dir
        if not settings_single.claim(config_dir):
            settings_single.request_raise(config_dir)
            log("[SETTINGS] another settings window is open; asked it to "
                "come forward instead of showing a second one")
            return False
        if not self._single_held:
            self._single_held = True
            self._single_seen = time.time()
            GLib.timeout_add(int(settings_single.HEARTBEAT_S * 1000),
                             self._single_tick)
        return True

    def _single_tick(self) -> bool:
        """Keep the lock alive, and come forward when someone asks."""
        if not self._single_held:
            return False
        config_dir = self.config.config_dir
        settings_single.heartbeat(config_dir)
        asked = settings_single.raise_requested(config_dir, self._single_seen)
        if asked is not None:
            self._single_seen = asked
            self._raise_to_front()
        return True

    def release_single(self) -> None:
        """Give the lock up: this window is closing, or the process is."""
        self._single_held = False
        settings_single.release(self.config.config_dir)

    def _backdrop_idle(self) -> bool:
        """One coalesced acrylic re-apply, from the queue above."""
        self._backdrop_pending = False
        self._ensure_win32_backdrop()
        return False

    def _raise_to_front(self) -> None:
        """Map, unminimize and take focus after a tray click.

        ``present()`` alone maps a hidden window but does not take focus when
        the click came from another process. On Wayland the compositor
        refuses focus-steal without an xdg-activation token the tray cannot
        hand us, so after present we ask the window manager (kdotool on KDE,
        wmctrl/xdotool elsewhere) to activate us by title.

        The finish cycles are coalesced: a burst of tray clicks must not
        stack idle/timeout pairs, each re-presenting and re-talking to the
        compositor. One cycle per window-state change is what raising needs.
        """
        try:
            if bool(self.get_property("minimized")):
                self.unminimize()
        except Exception:
            pass
        self.set_visible(True)
        self.present()
        if self._raise_pending:
            return
        self._raise_pending = True
        # Once the surface is mapped (and again a moment later for slow WMs).
        GLib.idle_add(self._finish_raise)
        GLib.timeout_add(120, self._finish_raise)

    def _finish_raise(self) -> bool:
        self._raise_pending = False
        try:
            self.present()
            if sys.platform == "win32":
                self._raise_win32_foreground()
            else:
                self._raise_linux_foreground()
        except Exception as e:
            log(f"[SETTINGS] could not raise the window: {e}")
        return False                    # idle/timeout: run once each

    def _raise_win32_foreground(self) -> None:
        """Ask Windows to put this HWND in front after a tray click."""
        try:
            from . import blur_win
            surface = self.get_surface()
            if surface is None:
                return
            hwnd = blur_win.surface_handle(_gobject_pointer(surface))
            if not hwnd:
                return
            from . import system_win
            # Restored only if it is minimised: SW_RESTORE on a maximised
            # window un-maximises it. Then focus, attached to the foreground
            # thread's input, which is what makes Windows honour it from a
            # process that was not clicked.
            if not system_win.bring_to_front(hwnd):
                log("[SETTINGS] Windows did not give the window the focus")
        except Exception as e:
            log(f"[SETTINGS] Win32 raise failed: {e}")

    def _raise_linux_foreground(self) -> None:
        """Activate this window via the compositor after a tray click.

        Runs off the GTK thread: kdotool/wmctrl can block briefly and must
        not stall the settings UI.
        """
        title = self.get_title() or "WhisperFlow settings"

        def work():
            try:
                self._activate_by_title(title)
            except Exception as e:
                log(f"[SETTINGS] compositor raise failed: {e}")

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-settings-raise").start()

    @staticmethod
    def _activate_by_title(title: str) -> None:
        """Best-effort focus for a window whose title matches `title`."""
        import shutil

        def run(cmd: list[str]) -> subprocess.CompletedProcess | None:
            try:
                return subprocess.run(
                    cmd, capture_output=True, text=True, timeout=3,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as e:
                log(f"[SETTINGS] focus tool failed ({cmd[0]}): {e}")
                return None

        # KDE (Wayland + X11): same tool the paste path uses.
        if shutil.which("kdotool"):
            found = run(["kdotool", "search", "--name", title])
            if found is not None:
                for wid in found.stdout.splitlines():
                    wid = wid.strip()
                    if not wid:
                        continue
                    run(["kdotool", "windowactivate", wid])
                    return
        if shutil.which("wmctrl"):
            run(["wmctrl", "-a", title])
            return
        # X11 only; harmless no-op when DISPLAY is unset.
        if shutil.which("xdotool") and os.environ.get("DISPLAY"):
            run(["xdotool", "search", "--name", title, "windowactivate"])

    def _watch_the_daemon(self) -> bool:
        """Follow what the daemon does while this window is open.

        The Speech page answers "which model is being used", and it answered
        it once, when the page was built. Saving a different model and
        pressing Restart therefore left the pill reading the old one against
        a daemon that had already moved on - the page contradicting the app
        it describes, on the one question it exists to settle. The same goes
        for the daemon's own status row and the pid in it.

        Two seconds rather than the dirty poll's 400ms, and only while the
        window is on screen: this reads the .env and the models directory,
        which is cheap but not free, and nothing here changes faster than a
        person can restart a daemon.
        """
        if not self.get_visible():
            return True
        try:
            model = self.backend.working_model()
            pid = restart.daemon_pid()
        except Exception as e:
            log(f"[SETTINGS] could not check on the daemon: {e}")
            return True

        if model != self._current_model:
            # What the radio says now, before the rebuild rewrites it from
            # _current_model. An unsaved choice is the user's, and a daemon
            # restarting underneath is no reason to throw it away.
            chosen = self._selected_model()
            picked = chosen if chosen != self._current_model else None
            self._current_model = model
            self._rebuild_speech_page(focus=False)
            if picked and picked in self._model_checks:
                self._model_checks[picked].set_active(True)

        if pid != self._daemon_pid:
            self._daemon_pid = pid
            self._apply_daemon_status()
        return True

    def _reload_from_disk(self) -> None:
        """Catch up with everything that changed since this window was built."""
        try:
            self.config = reload_config(self.config.config_dir)
            self.backend = LocalBackend(self.config)
            self._current_model = self.backend.working_model()
        except Exception as e:
            # A window showing what it read at login beats no window at all.
            log(f"[SETTINGS] could not re-read the config: {e}")
            return
        self._rebuild_speech_page()
        # In the same breath, so the status row is right on the first frame
        # rather than two seconds into it: the daemon that built this window
        # need not be the one running now.
        self._daemon_pid = restart.daemon_pid()
        self._apply_daemon_status()
        # After the rebuild, which carries edits across rather than reloading:
        # right for a download that lands mid-edit, wrong here, where the
        # window has been sitting unseen and has no edits worth keeping.
        self._load()
        self._refresh_dirty()
        # Devices come and go while this window waits - a headset paired after
        # login is exactly the case someone opens this window to deal with.
        self._load_mics_in_background()

    # ---------------------------------------------------------------- layout
    def _build(self):
        self.add_css_class("settings")
        self._toasts = Adw.ToastOverlay()
        self.set_content(self._toasts)

        # A sidebar of pages beside the page itself, the way system settings
        # are laid out now, rather than a row of tabs across the title bar.
        split = Adw.OverlaySplitView()
        split.set_collapsed(False)
        split.set_enable_hide_gesture(False)
        split.set_enable_show_gesture(False)
        # Wide enough to read as a sidebar rather than a strip beside the
        # page: 164 looked tiny next to Windows' sidebar.
        split.set_min_sidebar_width(SIDEBAR_WIDTH)
        split.set_max_sidebar_width(SIDEBAR_WIDTH)
        self._toasts.set_child(split)

        # ------------------------------------------------------- sidebar
        side = Adw.ToolbarView()
        side.add_css_class("settings-sidebar")
        side_header = Adw.HeaderBar()
        side_header.set_show_end_title_buttons(False)
        # Left, on the same edge as the pages under it, not centred over them.
        title = Gtk.Label(label="Whisper Flow", xalign=0.0)
        title.add_css_class("sidebar-title")
        # On the same left edge as the words in the list under it.
        title.set_margin_start(13)
        side_header.pack_start(title)
        side_header.set_title_widget(Gtk.Box())
        side.add_top_bar(side_header)
        self._sidebar = Gtk.ListBox()
        self._sidebar.add_css_class("navigation-sidebar")
        self._sidebar.set_selection_mode(Gtk.SelectionMode.BROWSE)
        side.set_content(self._sidebar)
        split.set_sidebar(side)

        # ------------------------------------------------------- content
        toolbar = Adw.ToolbarView()
        header = Adw.HeaderBar()
        # The host's GTK settings can impose a foreign decoration layout -
        # KDE's adds a dead "menu" chevron and drops min/max. Ask for the
        # ordinary set instead.
        header.set_decoration_layout(":minimize,maximize,close")
        header.set_show_start_title_buttons(False)
        # The page says its own name, large, at the top of the page.
        header.set_title_widget(Gtk.Box())
        toolbar.add_top_bar(header)

        self._stack = Adw.ViewStack()
        # Over the page rather than above it: the unsaved-changes bar floats
        # at the foot of the window, and only while there is something to
        # save - how many changes, Discard, Save. Adw.Banner has one button,
        # so this is a small custom bar.
        overlay = Gtk.Overlay()
        overlay.set_child(self._stack)
        toolbar.set_content(overlay)
        split.set_content(toolbar)

        self._dirty_revealer = Gtk.Revealer(
            transition_type=Gtk.RevealerTransitionType.SLIDE_UP,
            reveal_child=False)
        self._dirty_revealer.set_halign(Gtk.Align.CENTER)
        self._dirty_revealer.set_valign(Gtk.Align.END)
        dirty = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        dirty.add_css_class("save-bar")
        self._dirty_label = Gtk.Label(xalign=0.0)
        self._dirty_label.add_css_class("save-count")
        # Wide enough for "12 unsaved changes": the bar is centred, and a
        # label sized to its text moved Save sideways as the count changed.
        self._dirty_label.set_width_chars(18)
        self._dirty_label.set_hexpand(True)
        self._dirty_label.set_margin_end(24)
        dirty.append(self._dirty_label)
        cancel = Gtk.Button(label="Discard")
        cancel.add_css_class("flat")
        cancel.set_tooltip_text("Discard changes (Esc)")
        cancel.connect("clicked", lambda *_: self._on_cancel())
        dirty.append(cancel)
        save = Gtk.Button(label="Save")
        save.add_css_class("suggested-action")
        save.set_tooltip_text("Save and restart (Ctrl+S)")
        save.connect("clicked", lambda *_: self._on_save())
        dirty.append(save)
        self._dirty_revealer.set_child(dirty)
        overlay.add_overlay(self._dirty_revealer)
        # Same surface the dirty poll and tests already talk to.
        self._banner = _DirtyBanner(self._dirty_revealer, self._dirty_label)

        # Ctrl+S regardless, because the bar is only reachable by mouse
        # and this is a window people close by keyboard. Escape discards.
        save_action = Gio.SimpleAction.new("save", None)
        save_action.connect("activate", lambda *_: self._by_key(self._on_save))
        self.add_action(save_action)
        cancel_action = Gio.SimpleAction.new("cancel", None)
        cancel_action.connect("activate",
                              lambda *_: self._by_key(self._on_cancel))
        self.add_action(cancel_action)
        app = self.get_application()
        if app is not None:
            app.set_accels_for_action("win.save", ["<Control>s"])
            app.set_accels_for_action("win.cancel", ["Escape"])

        builders = {
            "Model": self._build_speech_page,
            "Hotkeys": self._build_hotkeys_page,
            "Dictation": self._build_plain_page,
            "General": self._build_general_page,
        }
        self._sidebar_rows: dict[str, Gtk.ListBoxRow] = {}
        for section in settings_def.SECTIONS:
            name = section.lower()
            # Box stays in the stack for the life of the window; only its
            # child PreferencesPage is swapped when Speech is rebuilt.
            host = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            host.set_hexpand(True)
            host.set_vexpand(True)
            page = builders[section](section)
            host.append(page)
            self._page_hosts[name] = host
            # The icon is named even though the sidebar draws its own: the
            # stack would draw the broken-image glyph anywhere it shows one.
            self._stack.add_titled_with_icon(
                host, name, section, SECTION_ICONS[section])
            self._sidebar.append(self._sidebar_row(section, name))

        # Both ways: a click picks the page, and a page picked in code (a
        # restart, the tests) moves the selection with it.
        self._sidebar.connect("row-selected", self._on_sidebar_selected)
        self._stack.connect("notify::visible-child-name",
                            lambda *_: self._follow_stack())
        self._follow_stack()

    def _by_key(self, action) -> None:
        """Run a save-bar action the keyboard asked for: the bar goes at once."""
        self._banner.instant = True
        try:
            action()
        finally:
            self._banner.instant = False

    def _sidebar_row(self, section: str, name: str) -> Gtk.ListBoxRow:
        row = Gtk.ListBoxRow()
        row._wf_page = name
        box = Gtk.Box(spacing=12)
        icon = Gtk.Image.new_from_icon_name(SECTION_ICONS[section])
        # One size for all four, in the row's own colour: dim with the
        # words beside it, white with them on the page you are on.
        icon.set_pixel_size(16)
        icon.add_css_class("sidebar-icon")
        box.append(icon)
        box.append(Gtk.Label(label=section, xalign=0.0))
        row.set_child(box)
        self._sidebar_rows[name] = row
        return row

    def _on_sidebar_selected(self, _list, row) -> None:
        if row is not None and self._stack.get_visible_child_name() != row._wf_page:
            self._stack.set_visible_child_name(row._wf_page)

    def _follow_stack(self) -> None:
        # A mic test is for the page it is on. Leaving the page leaves the
        # microphone open otherwise, with nothing on screen saying so.
        if (self._stack.get_visible_child_name() != "dictation"
                and getattr(self, "_mic_meter_active", False)):
            self._stop_mic_test()
        row = self._sidebar_rows.get(self._stack.get_visible_child_name() or "")
        if row is not None and self._sidebar.get_selected_row() is not row:
            self._sidebar.select_row(row)

    @staticmethod
    def _even(page: Adw.PreferencesPage) -> Adw.PreferencesPage:
        """Every page the same width.

        The page's clamp sizes to what is in it, between two bounds, so the
        Speech page - a wide row of badges and buttons - came out wider than
        the rest, and its left edge jumped on every switch. One width for all:
        the grid's column and its two gutters (DESIGN.md, rule 7).
        """
        stack = [page]
        while stack:
            widget = stack.pop()
            if isinstance(widget, Adw.Clamp):
                widget.set_maximum_size(PAGE_WIDTH)
                widget.set_tightening_threshold(PAGE_WIDTH)
            child = widget.get_first_child()
            while child is not None:
                stack.append(child)
                child = child.get_next_sibling()
        return page

    @staticmethod
    def _page_header(section: str, line: str | None = None) -> Adw.PreferencesGroup:
        """The page's name, large, and nothing under it: a line restating
        what the sidebar had just said ("The keys that start and stop
        dictation") was one more thing to read on every page."""
        group = Adw.PreferencesGroup(title=section, description=line or "")
        group.add_css_class("page-header")
        return group

    def _add_field_groups(self, page, section: str, lead_rows=None):
        """Render a section as titled groups, expert rows behind an expander.

        Every page used to be one untitled column holding everything in its
        section, which read as a wall: Dictation put the microphone, the
        live-typing interval, VAD aggressiveness, frame size and three
        different timeouts in a single list of ten. The schema carries the
        grouping, so the order and the headings are the same everywhere and
        a new field cannot land somewhere arbitrary.
        """
        ordered: dict[str, list] = {}
        for field in settings_def.FIELDS:
            if field.section == section:
                ordered.setdefault(field.group, []).append(field)

        for name, fields in ordered.items():
            # A group that is advanced through and through (the engine) is one
            # collapsed row named for it, not a heading over a lone expander.
            hidden = all(field.advanced for field in fields)
            group = Adw.PreferencesGroup() if hidden else Adw.PreferencesGroup(title=name)
            page.add(group)

            for row in (lead_rows or {}).get(name, ()):
                group.add(row)
            for field in fields:
                if not field.advanced:
                    group.add(self._build_row(field))
                    # Level + Test sit on their own row under Device, not as
                    # ComboRow suffixes. Reparenting a ComboRow that held a
                    # LevelBar and a Button through ViewStack rebuilds was
                    # access-violating on Windows (and SIGSEGV here) when the
                    # Speech page rotated the stack.
                    if field.key == "mic_device_index":
                        group.add(self._build_mic_meter_row())

            # Per group rather than one bin at the foot of the page: sample
            # rate belongs with the microphone, not with a watchdog timer.
            advanced = [field for field in fields if field.advanced]
            if advanced:
                expander = Adw.ExpanderRow(title=name if hidden else "Advanced")
                expander.set_tooltip_text(
                    settings_def.ADVANCED_SUBTITLES.get(name, "Advanced"))
                for field in advanced:
                    expander.add_row(self._build_row(field))
                group.add(expander)

    def _build_plain_page(self, section: str):
        page = Adw.PreferencesPage()
        page.add(self._page_header(section))
        self._add_field_groups(page, section)
        return self._even(page)

    def _build_hotkeys_page(self, section: str):
        """The shortcuts, and under them the way back to the defaults."""
        page = Adw.PreferencesPage()
        page.add(self._page_header(section))
        self._add_field_groups(page, section)
        group = Adw.PreferencesGroup()
        # Outlined, not filled: the floating Save is the one filled button
        # in the window. Greyed out rather than hidden when there is nothing
        # to reset, so nothing on the page moves (DESIGN.md, rule 5).
        button = Gtk.Button(label="Reset to defaults")
        button.add_css_class("quiet-action")
        button.set_halign(Gtk.Align.START)
        button.set_tooltip_text(self._hotkey_defaults_tip())
        button.connect("clicked", lambda *_: self._reset_hotkeys())
        group.add(button)
        page.add(group)
        self._reset_hotkeys_button = button
        return self._even(page)

    @staticmethod
    def _hotkey_fields() -> list:
        return [field for field in settings_def.FIELDS
                if field.section == "Hotkeys"]

    @staticmethod
    def _hotkey_default(field) -> str:
        """The shortcut Config falls back to with nothing in the .env.

        Read off the Config field itself, so there is one place the defaults
        are written down and this button cannot drift from it.
        """
        default = Config.model_fields[field.key].get_default(
            call_default_factory=True)
        return "" if default is None else str(default)

    def _hotkey_defaults_tip(self) -> str:
        windows = sys.platform == "win32"
        return "\n".join(
            f"{field.label}: "
            + "+".join(settings_def.hotkey_caps(self._hotkey_default(field),
                                                windows=windows))
            for field in self._hotkey_fields())

    def _hotkeys_are_defaults(self) -> bool:
        """Whether every shortcut row already shows its default."""
        def keys(text: str) -> str:
            return settings_def.format_hotkey((text or "").split("+"))

        for field in self._hotkey_fields():
            row = self._rows.get(field.key)
            if row is None:
                continue
            if keys(row.get_text()) != keys(self._hotkey_default(field)):
                return False
        return True

    def _refresh_reset_hotkeys(self) -> None:
        button = self._reset_hotkeys_button
        if button is not None:
            button.set_sensitive(not self._hotkeys_are_defaults())

    def _reset_hotkeys(self) -> None:
        """Put the default shortcuts back in the rows.

        An edit like any other: the save bar comes up, Save writes and
        restarts, and Discard takes the reset back.
        """
        for field in self._hotkey_fields():
            row = self._rows.get(field.key)
            if row is None:
                continue
            row.stop_capture()
            row.set_text(self._hotkey_default(field))
        self._refresh_reset_hotkeys()
        self._refresh_dirty()

    def _build_general_page(self, section: str):
        page = Adw.PreferencesPage()
        page.add(self._page_header(section))

        # First in the App group: whether the app is running is the one
        # thing on this page worth reading before changing anything.
        row = Adw.ActionRow(title="Status")
        # A dot, not a tick: green running, red not.
        icon = Gtk.Box(valign=Gtk.Align.CENTER)
        icon.add_css_class("status-dot")
        row.add_suffix(icon)
        # The value on the right, beside its dot, like every other row's.
        self._status_label = Gtk.Label(valign=Gtk.Align.CENTER)
        self._status_label.add_css_class("row-value")
        row.add_suffix(self._status_label)
        row.add_suffix(self._build_daemon_slot())
        self._status_row, self._status_icon = row, icon
        self._apply_daemon_status()

        self._add_field_groups(page, section, lead_rows={"App": [row]})
        page.add(self._about_group())
        return self._even(page)

    def _about_group(self) -> Adw.PreferencesGroup:
        """Which build this is, at the foot of the last page.

        Nowhere in the app said so. The tray menu says it too, but that is a
        menu that closes the moment you look away from it - somebody writing
        a bug report needs a version they can read and copy, and the settings
        window is where people already go looking for one.
        """
        group = Adw.PreferencesGroup(title="About")
        self._version_row = Adw.ActionRow(title="Version")
        version = Gtk.Label(label=build_version(), valign=Gtk.Align.CENTER)
        version.add_css_class("row-value")
        version.set_selectable(True)
        self._version_row.add_suffix(version)
        self._version_label = version
        # Selectable in the sense that matters: a button that puts it on the
        # clipboard. Label text in a row is not selectable by dragging.
        copy = Gtk.Button(icon_name="edit-copy-symbolic",
                          tooltip_text="Copy version")
        copy.set_valign(Gtk.Align.CENTER)
        copy.add_css_class("flat")
        copy.connect("clicked", lambda *_: self._copy_version())
        self._version_row.add_suffix(copy)
        group.add(self._version_row)
        group.add(self._build_update_row())
        return group

    # --------------------------------------------------------------- updates
    # One row under Version. Its value says where the update stands, and its
    # slot holds the one thing to do about it: check, watch the download,
    # restart into it. One click checks and, if there is something newer,
    # downloads it - nobody checks for an update they do not want.

    _UPDATE_STATES = ("check", "working", "progress", "install")

    def _build_update_row(self) -> Adw.ActionRow:
        row = Adw.ActionRow(title="Updates")
        self._update_label = Gtk.Label(valign=Gtk.Align.CENTER)
        self._update_label.add_css_class("row-value")
        row.add_suffix(self._update_label)

        slot = Gtk.Stack()
        slot.add_css_class("row-slot")
        slot.set_hhomogeneous(True)
        slot.set_vhomogeneous(True)
        slot.set_valign(Gtk.Align.CENTER)
        slot.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        slot.set_transition_duration(SLOT_FADE_MS)

        def action(icon: str, tip: str, handler, live: bool = False):
            button = Gtk.Button(icon_name=icon, tooltip_text=tip)
            button.add_css_class("flat")
            button.add_css_class("circular")
            button.add_css_class("row-action")
            if live:
                button.add_css_class("model-stop")    # full white: act on me
            button.set_valign(Gtk.Align.CENTER)
            button.set_halign(Gtk.Align.CENTER)
            button.update_property([Gtk.AccessibleProperty.LABEL], [tip])
            button.connect("clicked", lambda *_: handler())
            return button

        # The icons this window already draws, and for what they already
        # mean: a model row's download, the Status row's restart. An update
        # icon of its own is not in every theme - Breeze drew the
        # broken-image glyph in its place.
        self._update_check_button = action(
            "folder-download-symbolic", "Check for updates",
            self._on_check_updates)
        slot.add_named(self._update_check_button, "check")
        if hasattr(Adw, "Spinner"):
            spinner = Adw.Spinner()
        else:
            spinner = Gtk.Spinner(spinning=True)
        spinner.set_size_request(16, 16)
        spinner.set_valign(Gtk.Align.CENTER)
        spinner.set_halign(Gtk.Align.CENTER)
        slot.add_named(spinner, "working")
        self._update_ring = _ProgressRing(stop=False)
        slot.add_named(self._update_ring, "progress")
        self._update_install_button = action(
            "view-refresh-symbolic", "Restart to update",
            self._on_install_update, live=True)
        slot.add_named(self._update_install_button, "install")
        row.add_suffix(slot)

        self._update_slot, self._update_row = slot, row
        self._update = None
        self._update_busy = False
        self._update_percent = -1
        # A build that cannot update itself (a source checkout) has nothing
        # to offer here, and a row that can only say so is noise.
        row.set_visible(updater.available())
        self._set_update_state("check", "")
        return row

    def _set_update_state(self, slot: str, text: str) -> None:
        self._update_slot.set_visible_child_name(slot)
        self._update_label.set_text(text)
        self._update_row.set_tooltip_text(None)

    def _look_for_downloaded_update(self) -> None:
        """Offer the restart if the app already fetched an update.

        The daemon downloads new releases in the background; a window opened
        afterwards that only offered "check" would fetch it a second time.
        """
        def done(ok, update):
            if not ok or not update or self._update_busy or self._update:
                return
            self._update = update
            self._set_update_state(
                "install", f"{updater.version_of(update)} is ready")
        _run_in_background("update-pending", updater.downloaded_update, done)

    def _on_check_updates(self) -> None:
        if self._update_busy:
            return
        self._update_busy = True
        self._set_update_state("working", "Checking…")

        def done(ok, result):
            status, update = result if ok else ("failed", None)
            if status == "available":
                self._download_update(update)
                return
            self._update_busy = False
            if status == "current":
                self._set_update_state("check", "Up to date")
            elif status == "unavailable":
                self._set_update_state("check", "Not available in this build")
            else:
                self._set_update_state("check", "Couldn't check")
                self._update_row.set_tooltip_text(
                    "No connection to the update server. Try again later")
        _run_in_background("update-check", updater.find_update, done)

    def _download_update(self, update) -> None:
        version = updater.version_of(update)
        self._update_percent = -1
        self._update_ring.set_fraction(0.0)
        self._set_update_state("progress", f"Downloading {version}")

        def progress(fraction):
            # Called on the download's thread; the label changes on GTK's.
            percent = int(fraction * 100)
            if percent != self._update_percent:
                self._update_percent = percent
                GLib.idle_add(self._show_update_progress, version, fraction)

        def done(ok, landed):
            self._update_busy = False
            if ok and landed:
                self._update = update
                self._set_update_state("install", f"{version} is ready")
                return
            self._set_update_state("check", "Download failed")
            self._update_row.set_tooltip_text(
                f"{version} did not download. Check again to retry")
        _run_in_background("update-download",
                           lambda: updater.fetch_update(update, progress),
                           done)

    def _show_update_progress(self, version: str, fraction: float) -> bool:
        if self._update_slot.get_visible_child_name() == "progress":
            self._update_ring.set_fraction(fraction)
            self._update_label.set_text(
                f"Downloading {version} · {int(fraction * 100)}%")
        return False

    def _on_install_update(self) -> None:
        """Stop the app, put the new build in place, start it, and leave.

        Unsaved changes would go with this window, so they are settled first
        rather than lost without a word.
        """
        update = self._update
        if update is None or self._update_busy or self._working:
            return
        if self._dirty_revealer.get_reveal_child():
            self._toast("Save or discard your changes first")
            return
        self._update_busy = True
        version = updater.version_of(update)
        self._set_update_state("working", "Restarting…")

        def done(ok, result):
            installed, detail = result if ok else (False, _format_error(result))
            if installed:
                # Long enough to read; then this window, still the old
                # build, makes way for the new one.
                self._toast(f"Updating to {version}…", progress=True)
                GLib.timeout_add(700, _quit_settings, self)
                return
            self._update_busy = False
            self._set_update_state("install", f"{version} is ready")
            self._toast_error("Couldn't update", detail,
                              on_retry=self._on_install_update)
        _run_in_background("update-install",
                           lambda: updater.install_update(update), done)

    def _copy_version(self) -> None:
        """Put the version on the clipboard, and say that it went there.

        Through a content provider rather than Gdk.Clipboard.set(), which is
        a varargs C convenience with no binding: the introspected pair is
        what every GTK4 version here offers.
        """
        version = build_version()
        display = self.get_display()
        if display is not None:
            provider = Gdk.ContentProvider.new_for_value(
                GObject.Value(str, version))
            display.get_clipboard().set_content(provider)
        self._toast(f"Copied {version}")

    def _build_daemon_slot(self) -> Gtk.Stack:
        """The Status row's one action: start the app, or restart it.

        A daemon that died left this row saying "Not running" with nothing
        to do about it short of finding the AppImage again. The button is
        there in both states, so the row never grows or shifts when the
        daemon comes and goes (and a daemon that is up but stuck - a dead
        hotkey - is the other reason to want it). While it works the slot
        holds a spinner instead, in the same 32px, as a model download does.
        """
        slot = Gtk.Stack()
        slot.add_css_class("row-slot")
        slot.set_hhomogeneous(True)
        slot.set_vhomogeneous(True)
        slot.set_valign(Gtk.Align.CENTER)
        slot.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        slot.set_transition_duration(SLOT_FADE_MS)

        button = Gtk.Button(icon_name="view-refresh-symbolic")
        button.add_css_class("flat")
        button.add_css_class("circular")
        button.add_css_class("row-action")
        button.set_valign(Gtk.Align.CENTER)
        button.set_halign(Gtk.Align.CENTER)
        button.connect("clicked", lambda *_: self._on_daemon_action())
        slot.add_named(button, "action")

        # Adw.Spinner from libadwaita 1.6; Gtk.Spinner before it.
        if hasattr(Adw, "Spinner"):
            spinner = Adw.Spinner()
        else:
            spinner = Gtk.Spinner(spinning=True)
        spinner.set_size_request(16, 16)
        spinner.set_valign(Gtk.Align.CENTER)
        spinner.set_halign(Gtk.Align.CENTER)
        slot.add_named(spinner, "working")

        self._daemon_slot, self._daemon_button = slot, button
        return slot

    def _on_daemon_action(self) -> None:
        """Start the daemon if it is down, restart it if it is up."""
        if self._daemon_pid:
            self._on_restart()
        else:
            self._restart_daemon(toast_start="Starting Whisper Flow…",
                                 toast_ok="Whisper Flow is running",
                                 toast_fail_prefix="Couldn't start")

    def _show_daemon_working(self, working: bool) -> None:
        slot = getattr(self, "_daemon_slot", None)
        if slot is not None:
            slot.set_visible_child_name("working" if working else "action")

    def _apply_daemon_status(self) -> None:
        """Say whether the daemon is running, as of now."""
        pid = self._daemon_pid
        # Both dropped first: this runs again when the daemon comes and goes,
        # and a green tick left carrying the red class is how a row ends up
        # saying one thing and looking like another.
        self._status_icon.remove_css_class("daemon-ok")
        self._status_icon.remove_css_class("daemon-bad")
        self._status_icon.add_css_class("daemon-ok" if pid else "daemon-bad")
        # The pid is for whoever is debugging, so it waits in the tooltip.
        self._status_label.set_text("Running" if pid else "Not running")
        self._status_row.set_tooltip_text(f"Process {pid}" if pid else None)
        verb = "Restart Whisper Flow" if pid else "Start Whisper Flow"
        self._daemon_button.set_tooltip_text(verb)
        self._daemon_button.update_property(
            [Gtk.AccessibleProperty.LABEL], [verb])

    def _build_speech_page(self, section: str):
        page = Adw.PreferencesPage()
        # No line under the title, even with no model yet: a list of
        # models each with a download button says what to do.
        page.add(self._page_header(section))

        # One list of choices, and what they run on in its header.
        #
        # The engine used to be the first row of this list: a status sitting
        # in a list of choices, with no radio, its text at a different left
        # edge from every model name under it. It is a fact about the whole
        # list, so it is said once, where the list is named - and the page
        # still answers which engine will run the model (an NVIDIA machine
        # on the CPU build looked exactly like one doing the right thing).
        # Its header is built here rather than given as a title: the
        # heading, what the list runs on beside it, and the meters'
        # captions at the far end, all on one baseline. As a title and a
        # suffix they sat at two heights, and the engine line read as a
        # third caption.
        # Each meter column shares its width between the header's caption
        # and every row's meter, so they stay over one another at any font
        # without a fixed column width wider than the caption needs.
        self._meter_groups = {
            kind: Gtk.SizeGroup(mode=Gtk.SizeGroupMode.HORIZONTAL)
            for kind in ("speed", "accuracy", "load")
        }
        group = Adw.PreferencesGroup()
        group.add_css_class("model-group")
        group.set_header_suffix(self._model_header())
        self._header_owns_its_line(group)
        page.add(group)
        self._model_group = group
        self._model_rows = {}
        self._model_slots = {}
        self._model_rings = {}
        self._model_items = {}
        self._model_meters_by_name = {}
        self._model_facts = {}

        items = settings_def.by_accuracy(self.backend.model_inventory())
        any_gpu = any(item["accelerated"] for item in items)
        leader = None
        for item in items:
            name = item["name"]
            # A row is a model, and a model is chosen by comparing: so it
            # carries what to compare it by. Its name, with "Recommended"
            # beside it where that applies; a second line of facts (what it
            # understands, what it costs to fetch, and any exception); two
            # meters in aligned columns, speed and accuracy, which is the
            # trade the whole list is about; and one fixed slot at the right
            # edge for the one thing the row can do. Badges for
            # "recommended", "GPU" on every row and "in use" beside a
            # checked radio once said the same things twice, in four
            # styles - this says each thing once, in its own place.
            row = Adw.ActionRow(title=settings_def.model_title(name))
            row.add_css_class("model-row")
            row.set_title_lines(1)
            row.set_subtitle_lines(1)

            # The choice is still a radio group - _selected_model, Save and
            # the daemon watcher all speak in it - but it is not drawn. The
            # check in the slot is what says which model is chosen, so the
            # rows keep one left edge, and a model that is not on disk has
            # no radio to refuse a click with.
            check = Gtk.CheckButton()
            if leader is None:
                leader = check
            else:
                check.set_group(leader)
            if name == self._current_model:
                check.set_active(True)
            check.connect("toggled", self._on_model_toggled, name)
            self._model_checks[name] = check

            row.add_suffix(self._model_meters(item))
            row.add_suffix(self._model_slot(name, item))
            row.connect("activated", self._on_model_row_activated, name)

            self._model_rows[name] = row
            self._update_model_row(item, any_gpu)
            group.add(row)

        self._sync_model_slots()
        self._add_field_groups(page, section)
        return self._even(page)

    def _model_meters(self, item: dict) -> Gtk.Box:
        """Speed, accuracy and load, as three meters in fixed columns.

        Load is the one where more bars is more cost: how much of the
        machine the model holds while it works, so a fast, accurate model
        that would take a laptop's every core says so beside the others.
        """
        box = Gtk.Box(spacing=6, valign=Gtk.Align.CENTER, hexpand=False)
        box.add_css_class("model-meters")
        traits = settings_def.model_traits(item)
        load = settings_def.model_load(item)
        levels = {"speed": traits[0] if traits else None,
                  "accuracy": traits[1] if traits else None,
                  "load": load}
        where = ("on your GPU" if item.get("accelerated")
                 else "on your processor")
        for kind in ("speed", "accuracy", "load"):
            column = Gtk.CenterBox(valign=Gtk.Align.CENTER, hexpand=False)
            column.add_css_class("model-meter")
            self._meter_groups[kind].add_widget(column)
            level = levels[kind]
            if level is not None:
                meter = _Meter(level)
                if kind == "speed":
                    tip = f"{settings_def.SPEED_WORDS[level - 1]} {where}"
                elif kind == "accuracy":
                    word = settings_def.ACCURACY_WORDS[level - 1]
                    tip = f"Accuracy: {word.lower()}"
                else:
                    word = settings_def.LOAD_WORDS[level - 1]
                    tip = f"{word} load {where}"
                meter.set_tooltip_text(tip)
                meter.update_property([Gtk.AccessibleProperty.LABEL], [tip])
                column.set_center_widget(meter)
                self._model_meters_by_name.setdefault(
                    item["name"], {})[kind] = meter
            box.append(column)
        return box

    def _model_columns_header(self) -> Gtk.Box:
        """'Speed', 'Accuracy' and 'Load', over the meters' columns, and room
        for the slot so the captions sit exactly over what they name."""
        baseline = getattr(Gtk.Align, "BASELINE_FILL", Gtk.Align.END)
        box = Gtk.Box(spacing=0, valign=baseline)
        box.add_css_class("model-columns")
        labels = Gtk.Box(spacing=6, valign=baseline)
        for kind, caption in (("speed", "Speed"), ("accuracy", "Accuracy"),
                              ("load", "Load")):
            label = Gtk.Label(label=caption, valign=baseline)
            label.add_css_class("model-column")
            self._meter_groups[kind].add_widget(label)
            labels.append(label)
        box.append(labels)
        # The slot's 32px, the row's suffix gap and its end padding.
        spacer = Gtk.Box()
        spacer.set_size_request(MODEL_SLOT_TRAIL, -1)
        box.append(spacer)
        return box

    def _model_slot(self, name: str, item: dict) -> Gtk.Stack:
        """The fixed place at a row's right edge: download, progress, chosen.

        One Stack, the same size whatever it shows, so nothing on the row
        moves when a download starts or ends. The text button used to become
        a cancel button and a 110px bar in its place, which pushed the rest
        of the row over and could wrap its subtitle onto a second line.
        """
        slot = Gtk.Stack()
        slot.add_css_class("model-slot")
        slot.set_hhomogeneous(True)
        slot.set_vhomogeneous(True)
        slot.set_valign(Gtk.Align.CENTER)
        slot.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        slot.set_transition_duration(SLOT_FADE_MS)

        slot.add_named(Gtk.Box(), "none")

        chosen = Gtk.Image.new_from_icon_name("object-select-symbolic")
        chosen.add_css_class("model-chosen")
        chosen.set_tooltip_text("In use")
        slot.add_named(chosen, "chosen")

        download = Gtk.Button(icon_name="folder-download-symbolic")
        download.add_css_class("flat")
        download.add_css_class("circular")
        download.add_css_class("model-action")
        download.set_valign(Gtk.Align.CENTER)
        download.set_halign(Gtk.Align.CENTER)
        download.set_tooltip_text(
            f"Download {settings_def.model_title(name)}, "
            f"{settings_def._mb(item['size_mb'])}")
        download.update_property([Gtk.AccessibleProperty.LABEL],
                                 [f"Download {settings_def.model_title(name)}"])
        download.connect("clicked", lambda _b, m=name: self._start_download(m))
        slot.add_named(download, "download")

        # The ring is the stop button: the square in its middle says so.
        ring = _ProgressRing()
        stop = Gtk.Button()
        stop.set_child(ring)
        stop.add_css_class("flat")
        stop.add_css_class("circular")
        stop.add_css_class("model-action")
        stop.add_css_class("model-stop")
        stop.set_valign(Gtk.Align.CENTER)
        stop.set_halign(Gtk.Align.CENTER)
        stop.set_tooltip_text("Stop download")
        stop.update_property([Gtk.AccessibleProperty.LABEL], ["Stop download"])
        stop.connect("clicked", lambda _b, m=name: self._cancel_download(m))
        slot.add_named(stop, "progress")

        self._model_slots[name] = slot
        self._model_rings[name] = ring
        return slot

    def _update_model_row(self, item: dict, any_gpu: bool) -> None:
        """Put one inventory entry onto its row, in place."""
        name = item["name"]
        row = self._model_rows.get(name)
        if row is None:
            return
        self._model_items[name] = item
        from html import escape
        title = escape(settings_def.model_title(name))
        if item.get("recommended"):
            # The small size of the type scale (see CSS), not Pango's
            # "small", which is a step of its own at 83%. Regular weight,
            # like every explanatory word: the row's 500 belongs to the
            # model name. A plain space, not an em space, so the longest
            # name still fits its line whole.
            title += ('<span size="85.7%" weight="normal" foreground="#a1a1aa">'
                      ' Recommended</span>')
        row.set_title(title)
        self._model_facts[name] = self._facts_markup(item, any_gpu)
        if name not in (self._downloading_keys or ()):
            row.set_subtitle(self._model_facts[name])
        # The memory it takes, for whoever is weighing that too.
        row.set_tooltip_text(settings_def.model_sizes(item))
        # On disk: the whole row chooses it. Not on disk: the download
        # button is the one thing to press, and a click anywhere else on
        # the row does not start a 1.6 GB download.
        row.set_activatable(bool(item["installed"]))
        if item["installed"]:
            row.remove_css_class("not-installed")
        else:
            row.add_css_class("not-installed")

    @staticmethod
    def _facts_markup(item: dict, any_gpu: bool) -> str:
        """The row's second line, with its one possible warning in colour.

        A model that needs a GPU on a machine where it would not get one is
        the only thing on the page in colour: an exception, said first."""
        from html import escape
        facts = escape(settings_def.model_facts(
            item, on_cpu=any_gpu and not item["accelerated"]))
        if item["gpu_only"] and not item["accelerated"]:
            warn = '<span foreground="#fbbf24">Needs GPU setup</span>'
            return f"{warn} · {facts}" if facts else warn
        return facts

    def _sync_model_slots(self) -> None:
        """Show in every slot what that row can do right now."""
        busy = self._downloading_keys or set()
        for name, slot in self._model_slots.items():
            item = self._model_items.get(name, {})
            check = self._model_checks.get(name)
            if name in busy:
                page = "progress"
            elif not item.get("installed"):
                page = "download"
            elif check is not None and check.get_active():
                page = "chosen"
            else:
                page = "none"
            if slot.get_visible_child_name() != page:
                slot.set_visible_child_name(page)
            download = slot.get_child_by_name("download")
            if download is not None:
                # One download at a time: the others wait, visibly.
                download.set_sensitive(not self._working)
        button = getattr(self, "_engine_button", None)
        if button is not None:
            button.set_sensitive(not self._working)

    def _on_model_row_activated(self, _row, name: str) -> None:
        check = self._model_checks.get(name)
        if check is not None and not check.get_active():
            check.set_active(True)

    def _on_model_toggled(self, check: Gtk.CheckButton, name: str) -> None:
        if not check.get_active():
            return
        self._sync_model_slots()
        item = self._model_items.get(name, {})
        if item.get("gpu_only") and item.get("installed"):
            # On disk, but nothing to run it on yet: choosing it fetches the
            # GPU engine.
            self._gpu_model_chosen(check, name)

    @staticmethod
    def _header_owns_its_line(group: Adw.PreferencesGroup) -> None:
        """Give a title-less group's header suffix the whole header line.

        libadwaita keeps an empty title box beside the suffix, and it
        expands: the two split the spare width and the suffix started
        halfway along. Hidden, the suffix starts at the list's left edge.
        Found by shape, not by name, and left alone if the shape changes -
        the header is then centred, which is untidy and nothing worse.
        """
        outer = group.get_first_child()
        header = outer.get_first_child() if outer is not None else None
        if header is None or not header.has_css_class("header"):
            return
        child = header.get_first_child()
        while child is not None:
            if child is not group.get_header_suffix():
                child.set_visible(False)
            child = child.get_next_sibling()

    def _model_header(self) -> Gtk.Widget:
        """What the models run on, and the meters' captions, in one line.

        No heading of its own: the page is called Model, and a list headed
        "Model" straight under it said the same word twice.
        """
        baseline = getattr(Gtk.Align, "BASELINE_FILL", Gtk.Align.END)
        box = Gtk.Box(spacing=10, hexpand=True, valign=baseline)
        box.add_css_class("model-header")
        engine = self._engine_suffix()
        engine.set_valign(baseline)
        engine.set_hexpand(True)
        engine.set_halign(Gtk.Align.START)
        box.append(engine)
        columns = self._model_columns_header()
        columns.set_valign(baseline)
        box.append(columns)
        return box

    def _engine_suffix(self) -> Gtk.Widget:
        """What the models run on, and the one action that improves it.

        In the list's header rather than a row of its own: a fact about the
        whole list, said once, at the level of the list.
        """
        baseline = getattr(Gtk.Align, "BASELINE_FILL", Gtk.Align.CENTER)
        box = Gtk.Box(spacing=12)
        box.set_valign(baseline)
        summary = self.backend.engine_summary()
        try:
            from .backend import shared_data_dir
            shared = str(self.backend.server_exe).startswith(
                str(shared_data_dir()))
        except Exception:
            shared = False
        # "Runs on your GPU", not "Vulkan GPU": people know what a GPU is
        # and that it makes things faster, and nothing more is needed to
        # read this line. The engine's real name is for whoever helps them,
        # in the tooltip.
        on_gpu = self.backend.engine_on_gpu()
        label = Gtk.Label(label=f"Runs on {self.backend.engine_plain()}",
                          xalign=0.0, valign=baseline)
        label.add_css_class("engine-line")
        if on_gpu:
            tip = "Your graphics card does the speech to text, which makes it fast."
        else:
            tip = "Your computer's processor does the speech to text."
            if self.backend.needs_gpu_upgrade():
                tip += " Your graphics card could do it much faster."
        label.set_tooltip_text(
            f"{tip}\nEngine: {summary}"
            + (", installed for all users" if shared else ""))
        box.append(label)
        self._engine_label = label

        self._engine_button = None
        if self.backend.needs_gpu_upgrade():
            # The fine print rides on the button. Not filled: the floating
            # Save is the one filled button in the window.
            button = Gtk.Button(label="Use my GPU")
            button.set_tooltip_text(self.backend.gpu_upgrade_note())
            button.connect("clicked", lambda _b: self._start_engine_download())
        elif (sys.platform == "win32" and not shared
              and not self.backend.resident_available()):
            # Endpoint protection kills user-profile binaries on some
            # machines while the same bytes run fine from the admin-written
            # shared store. One click seeds it (UAC prompt included).
            button = Gtk.Button(label="Install for all users")
            button.set_tooltip_text(
                "Needs admin. Helps if your antivirus blocks speech to text")
            button.connect("clicked", lambda _b: self._install_shared_engine())
        else:
            return box
        button.add_css_class("quiet-action")
        button.set_valign(Gtk.Align.CENTER)
        box.append(button)
        self._engine_button = button
        return box

    def _show_download_progress(self, fraction: float,
                                stage: str | None = None) -> None:
        """The ring fills, and the row's second line says how far.

        In the line's own place, so the row keeps its height: what it
        understands and its size come back when the download is over."""
        fraction = max(0.0, min(1.0, fraction))
        percent = int(round(fraction * 100))
        if stage == "engine":
            text = f"Setting up your GPU · {percent}%"
        elif fraction <= 0:
            text = "Starting download…"
        else:
            text = f"Downloading · {percent}%"
        for key in self._downloading_keys or ():
            row = self._model_rows.get(key)
            item = self._model_items.get(key, {})
            if row is not None:
                line = text
                size = item.get("size_mb")
                if stage != "engine" and fraction > 0 and size:
                    done = int(size * fraction)
                    line = (f"Downloading · {settings_def._mb(done)} "
                            f"of {settings_def._mb(size)}")
                row.set_subtitle(line)
            ring = self._model_rings.get(key)
            if ring is not None:
                ring.set_fraction(fraction)
            slot = self._model_slots.get(key)
            stop = slot.get_child_by_name("progress") if slot else None
            if stop is not None:
                stop.set_tooltip_text(f"{text}. Click to stop.")

    def _gpu_model_chosen(self, check: Gtk.CheckButton, name: str) -> None:
        if check.get_active() and self.backend.needs_gpu_upgrade():
            self._toast("Setting up your GPU for it")
            self._start_engine_download(name)

    def _start_engine_download(self, model: str = "ggml-large-v3-turbo"):
        """Fetch the cuBLAS engine, keeping whatever model is already here.

        install() compares the engine on disk against the one this machine
        wants, so the bundled CPU build no longer counts as "an engine is
        present" and the cuBLAS one is fetched. Naming the model in use keeps
        it from re-fetching gigabytes of weights that are already here.
        """
        if self._working:
            return
        self._working = True
        self._downloading_model = "engine"
        self._download_cancel = threading.Event()
        # Progress shows on the model's own row, in its slot: the engine has
        # no row, and the model is what the download is for.
        self._downloading_keys = {"engine", model}
        self._sync_model_slots()
        self._show_download_progress(0.0, "engine")

        # The bundled default is base.en. This button is the GPU model,
        # large-v3-turbo, not a faster copy of whatever is already selected.
        cancel_evt = self._download_cancel

        def work():
            try:
                ok = self.backend.install(model, progress=self._on_progress,
                                          cancel_event=cancel_evt)
                if ok:
                    self.backend.adopt_gpu_model(force=True)
                err = None
            except Exception as e:
                log(f"[SETTINGS] engine download failed: {e}")
                ok, err = False, _format_error(e)
            GLib.idle_add(self._engine_download_done, ok, err)

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-engine-download").start()

    def _engine_download_done(self, ok: bool, err: str | None = None):
        self._working = False
        self._download_cancel = None
        self._downloading_model = None
        self._downloading_keys = None
        if not ok:
            self._refresh_model_rows()
            if err and "cancelled" in err.lower():
                return          # the slot going back to Download says it
            self._toast_error("Couldn't set up your GPU",
                              err or "The download failed.",
                              on_retry=self._start_engine_download)
            return
        self._rebuild_speech_page()
        self._restart_daemon(toast_start="Your GPU is set up. Restarting…",
                             toast_ok="Your GPU is ready",
                             toast_fail_prefix="Your GPU is set up, but "
                                               "Whisper Flow couldn't restart")

    def _install_shared_engine(self):
        """Seed the machine-wide store via an elevated self-relaunch.

        The unelevated --seed-shared child prompts for admin itself and
        does the copy; this process just starts it and says what happens
        next. A restart picks the shared binaries up automatically.
        """
        if sys.platform != "win32":
            self._toast("Installing for all users is only on Windows")
            return
        try:
            if self.backend.shared_store_seeded():
                self._toast("Already installed for all users")
                return
        except Exception:
            pass
        try:
            subprocess.Popen(
                [sys.executable, "--seed-shared"],
                creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
            )
        except Exception as e:
            self._toast(f"Couldn't start the installer: {e}")
            return
        self._toast("Approve the admin prompt, then restart Whisper Flow")

    # ------------------------------------------------------------------ rows
    def _build_row(self, field) -> Gtk.Widget:
        if field.kind == "bool":
            row = Adw.ActionRow(title=field.label)
            if field.help:
                row.set_tooltip_text(field.help)
            switch = Gtk.Switch(valign=Gtk.Align.CENTER)
            row.add_suffix(switch)
            row.set_activatable_widget(switch)
            self._rows[field.key] = switch
            return row

        if field.kind == "choice":
            is_mic = field.key == "mic_device_index"
            choices = (self._mic_choices() if is_mic else
                       [settings_def.choice_label(field.key, c)
                        for c in field.choices])
            row = Adw.ComboRow(title=field.label,
                               model=Gtk.StringList.new(choices))
            if is_mic:
                # Capture device names are long and all alike at the front -
                # "Microphone Array (AMD Audio Device)" and its neighbours -
                # so the default factory, which ellipsizes each row to the
                # width of the closed combo, cut every one of them off at
                # exactly the point where they start to differ. The list is
                # unreadable and the setting unusable. A factory whose labels
                # do not ellipsize lets the popup take its natural width, and
                # the CSS floor covers the case where the popover declines to
                # grow past the row it hangs off.
                row.set_factory(_closed_value_factory())
                row.set_list_factory(_wide_list_factory(row))
                row.add_css_class("mic-row")
                # Device choice for an in-progress Test - never polled from
                # the paint timer (that freezes the combo popover).
                row.connect("notify::selected", self._on_mic_device_changed)
            # Cache on change so dirty-poll and Save never call
            # ComboRow.get_selected() - that freezes the open popover.
            row.connect(
                "notify::selected",
                lambda r, *_a, key=field.key: self._cache_choice(key, r))
            if field.help:
                row.set_tooltip_text(field.help)
            self._rows[field.key] = row
            return row

        if field.kind in ("int", "float") and field.key in _SPIN:
            digits, step = _SPIN[field.key]
            adjustment = Gtk.Adjustment(
                value=field.minimum or 0, lower=field.minimum or 0,
                upper=field.maximum or 100, step_increment=step,
                page_increment=step * 10, page_size=0)
            row = Adw.SpinRow(adjustment=adjustment, climb_rate=step,
                              digits=digits, title=field.label)
            if field.help:
                row.set_tooltip_text(field.help)
            self._rows[field.key] = row
            return row

        if field.key.startswith("hotkey_"):
            # Capture, do not type: free text never recorded a chord as the
            # user pressed it, so the field looked broken. Click, press the
            # combination, and the row shows what the daemon will bind.
            #
            # An ActionRow with keycaps, not an EntryRow: the entry drew a
            # text caret and a pencil, and so looked like somewhere to type,
            # and it has no subtitle on many libadwaita builds - which is
            # where the mode (hold vs tap) is said.
            row = _HotkeyRow(field.label, field.help)
            self._wire_hotkey_capture(row)
            row.connect("capture-ended",
                        lambda *_: self._refresh_reset_hotkeys())
            self._rows[field.key] = row
            return row

        row = (Adw.PasswordEntryRow(title=field.label)
               if field.kind == "password"
               else Adw.EntryRow(title=field.label))
        self._rows[field.key] = row
        return row

    def _wire_hotkey_capture(self, row: "_HotkeyRow") -> None:
        """Record a chord into the row as keys go down, not as typed text.

        Only while the row is capturing (it was clicked): otherwise Tab and
        the arrows move focus as they do everywhere else. Escape puts the
        old shortcut back, Backspace clears it, and letting go of every key
        ends the capture with the chord that was held.
        """
        held: set[str] = set()

        def pressed(_controller, keyval, _keycode, _state):
            if not row.capturing():
                return False
            try:
                part = _gdk_key_to_hotkey_part(keyval, _state)
                if part is None:
                    return True         # swallow unknowns; record no junk
                if part == "escape":
                    held.clear()
                    row.stop_capture(restore=True)
                    return True
                if part == "backspace":
                    held.clear()
                    row.set_text("")
                    row.stop_capture()
                    return True
                held.add(part)
                row.set_text(settings_def.format_hotkey(held))
                return True
            except Exception as e:
                # Nothing in capture may take the window down; a chord that
                # crashes its own formatter leaves the row as it was.
                log(f"[SETTINGS] hotkey capture error: {e}")
                return True

        def released(_controller, keyval, _keycode, _state):
            if not row.capturing():
                return False
            try:
                part = _gdk_key_to_hotkey_part(keyval, _state)
                if part is not None:
                    held.discard(part)
                # The chord stays as it was at its fullest, so a
                # modifiers-only shortcut (super+alt) survives letting go.
                if not held and row.get_text():
                    row.stop_capture()
            except Exception as e:
                log(f"[SETTINGS] hotkey release error: {e}")
            return True

        def ended(*_args):
            held.clear()

        row.connect("capture-ended", ended)

        controller = Gtk.EventControllerKey()
        controller.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        controller.connect("key-pressed", pressed)
        controller.connect("key-released", released)
        row.add_controller(controller)

    def _mic_choices(self) -> list[str]:
        """Display strings for the microphone dropdown, system default first.

        Deliberately does not enumerate anything. Opening PortAudio walks
        every host API on the machine, forty-odd devices between them on
        a laptop with a headset paired, and the window cannot be shown
        until it returns. The real list arrives from a thread once there
        is a window to put it in; until then this is enough for the
        configured device to be selected correctly.
        """
        self._mic_display = {"System default": ""}
        configured = self.config.mic_device_index
        if configured is not None:
            self._mic_display["Selected microphone"] = str(configured)
        return list(self._mic_display)

    def _load_mics_in_background(self):
        """Fill the microphone dropdown once the window is up."""
        def work():
            name = getattr(self.config, "mic_device_name", None)
            devices, remapped, default_name = _list_devices_and_remap(
                self.config.mic_device_index,
                name if isinstance(name, str) else None)
            GLib.idle_add(self._apply_mics, devices, remapped, default_name)

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-mic-list").start()

    def _apply_mics(self, devices: list, remapped=None, default_name="") -> bool:
        """Swap in the real device list, keeping whatever is selected.

        One idle callback for the whole swap, so the dirty poll never sees a
        dropdown mid-rebuild and offers to save a change nobody made.

        The selection is read off the cache rather than out of `_current`.
        `_current` is the saved baseline the dirty poll diffs against, not
        live widget state, so restoring from it would silently undo a choice
        made while the enumeration was still running - and the reason that
        enumeration is on a thread at all is that it is slow enough for
        someone to get there first.

        A saved MME/DirectSound/WDM-KS index is rematched to the same
        microphone on its best API. That row is never offered and never
        kept selected - picking it is what froze Test, opened a backend
        that cannot be used, or recorded quietly through a legacy one.
        """
        row = self._rows.get("mic_device_index")
        if row is None:
            return False
        selected = self._choice_values.get("mic_device_index", "")

        # Clean names only: no index, no host API. Two microphones that
        # share a name (a pair of identical headsets) get a number, so
        # every row still maps to exactly one device.
        self._mic_display = {_system_default_label(devices, default_name): ""}
        self._mic_names = {str(index): name for index, name in devices}
        seen: dict[str, int] = {}
        for index, name in devices:
            display = name
            seen[name] = seen.get(name, 0) + 1
            if seen[name] > 1 or display in self._mic_display:
                display = f"{name} ({seen[name]})"
            self._mic_display[display] = str(index)
        saved = ("" if self.config.mic_device_index is None
                 else str(self.config.mic_device_index))
        if selected and selected not in self._mic_display.values():
            if (remapped is not None
                    and str(remapped) in self._mic_display.values()):
                selected = str(remapped)
            else:
                selected = ""
        elif (selected and selected == saved and remapped is not None
              and str(remapped) != selected
              and str(remapped) in self._mic_display.values()):
            # The saved microphone, renumbered: show it, not what took its
            # number.
            selected = str(remapped)

        displays = list(self._mic_display)
        row.set_model(Gtk.StringList.new(displays))
        for i, display in enumerate(displays):
            if self._mic_display[display] == selected:
                row.set_selected(i)
                break
        # Rematch is not a user edit: treat the twin as the saved baseline
        # so opening settings does not look dirty. A choice the user made
        # while the list was loading (Default, another row) is left dirty.
        if (selected
                and remapped is not None
                and selected == str(remapped)
                and selected != saved
                and self._current.get("mic_device_index") == saved):
            self._current["mic_device_index"] = selected
        self._choice_values["mic_device_index"] = selected
        return False

    # -------------------------------------------------------- mic meter
    def _build_mic_meter_row(self) -> Gtk.Widget:
        """Level bar + Test/Stop, under the Device combo.

        Built as its own ActionRow so the Device ComboRow stays a plain
        dropdown. Suffix widgets on ComboRow did not survive ViewStack
        page rotation on Windows.
        """
        row = Adw.ActionRow(title="Level")
        meter = _MicLevelStrip()
        meter.set_tooltip_text("Mic level")
        row.add_suffix(meter)
        self._mic_meter = meter
        test = Gtk.Button(label="Test", valign=Gtk.Align.CENTER)
        # As wide as "Stop" or "Test", whichever it says: the meter beside it
        # must not jump sideways when a test starts.
        test.set_size_request(64, -1)
        test.add_css_class("quiet-action")
        test.connect("clicked", self._on_mic_test_toggle)
        row.add_suffix(test)
        self._mic_test_button = test
        return row

    def _on_visible_for_mic_meter(self, *_args) -> None:
        """Drop an in-progress Test when the window is hidden."""
        if not self.get_visible() and self._mic_meter_active:
            self._stop_mic_test()

    def _on_mic_test_toggle(self, *_args) -> None:
        """Test starts capture; Stop releases it."""
        if self._mic_meter_active:
            self._stop_mic_test()
        else:
            self._start_mic_test()

    def _on_mic_device_changed(self, *_args) -> None:
        """Follow the Device dropdown while a Test is running."""
        if not self._mic_meter_active:
            return
        with self._mic_meter_lock:
            self._mic_want_device = self._selected_mic_device()

    def _start_mic_test(self) -> None:
        self._mic_meter_active = True
        if self._mic_test_button is not None:
            self._mic_test_button.set_label("Stop")
        # Publish the device immediately. Never re-read the ComboRow from
        # the paint timer - that freezes the device list popover.
        with self._mic_meter_lock:
            self._mic_want_device = self._selected_mic_device()
            self._mic_drawn_level = 0.0
            self._mic_meter_error = None
        if self._mic_meter is not None:
            self._mic_meter.set_level(0.0, instant=True)
        self._ensure_mic_meter_thread()
        if not self._mic_meter_tick_id and self._mic_meter is not None:
            # On the frame clock, like the overlay: drawn once per frame the
            # screen shows, and not at all while the page is not on screen,
            # rather than on a 50ms timer that stepped at 20fps.
            self._mic_meter_tick_id = self._mic_meter.add_tick_callback(
                self._on_mic_frame)

    def _on_mic_frame(self, _widget, _clock) -> bool:
        if self._tick_mic_meter():
            return GLib.SOURCE_CONTINUE
        return GLib.SOURCE_REMOVE

    def _stop_mic_test(self) -> None:
        self._mic_meter_active = False
        if self._mic_meter_tick_id:
            if self._mic_meter is not None:
                self._mic_meter.remove_tick_callback(self._mic_meter_tick_id)
            self._mic_meter_tick_id = 0
        with self._mic_meter_lock:
            self._mic_want_device = _MIC_METER_OFF
            self._mic_drawn_level = 0.0
            self._mic_meter_error = None
        if self._mic_meter is not None:
            self._mic_meter.set_level(0.0, instant=True)
        if self._mic_test_button is not None:
            self._mic_test_button.set_label("Test")

    def _ensure_mic_meter_thread(self) -> None:
        """One capture thread for the life of the window."""
        thread = self._mic_meter_thread
        if thread is not None and thread.is_alive():
            return
        self._mic_meter_stop.clear()
        self._mic_meter_thread = threading.Thread(
            target=self._mic_meter_loop, daemon=True,
            name="whisper-flow-mic-meter")
        self._mic_meter_thread.start()

    def _cache_choice(self, key: str, row) -> None:
        """Remember a ComboRow value from notify::selected.

        This is the only place dirty-poll and Save are allowed to learn a
        choice from. Reading the row later, especially while its popover
        is open, re-enters GTK and freezes the settings window.
        """
        try:
            model = row.get_model()
            if model is None:
                return
            position = row.get_selected()
            if position >= model.get_n_items():
                return
            display = model.get_string(position) or ""
        except Exception:
            return
        if key == "mic_device_index":
            self._choice_values[key] = (
                self._mic_display.get(display, display) if display else "")
        else:
            self._choice_values[key] = settings_def.choice_raw(key, display)

    def _selected_mic_device(self):
        """Index the Device row is showing, or None for the platform default.

        Reads the cache, never the ComboRow. The capture thread never
        calls this; it reads the copy `_mic_want_device` published on Test
        and on selection-changed.
        """
        raw = self._choice_values.get("mic_device_index", "")
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    def _tick_mic_meter(self) -> bool:
        """Paint the latest level. Does not touch the Device ComboRow.

        Reading the combo from this timer while its popover was open
        re-entered GTK and froze the settings window.

        Returns False to disarm the GLib source when Test is no longer
        running.
        """
        if (self._mic_meter is None
                or not self._mic_meter_active
                or not self.get_visible()):
            self._mic_meter_tick_id = 0
            return False

        self._ensure_mic_meter_thread()
        with self._mic_meter_lock:
            level = self._mic_drawn_level
            error = self._mic_meter_error
            self._mic_meter_error = None
        self._mic_meter.set_level(level)
        if error:
            self._toast_error("Microphone test failed", error,
                              on_retry=self._start_mic_test)
            self._stop_mic_test()
            return False
        return True

    def _mic_meter_loop(self) -> None:
        """Open the chosen input and publish levels until asked to stop.

        ALSA/PipeWire often report 0 frames available until a short
        blocking read waits for the next period; `_meter_read_frames`
        does that. Callback streams were tried first and delivered no
        frames on those backends, so the bar sat at zero.
        """
        try:
            import pyaudio
            import numpy as np
        except ImportError:
            with self._mic_meter_lock:
                self._mic_meter_error = (
                    "Mic test needs PyAudio")
            return

        pa = None
        stream = None
        chunk = 0
        open_device = _MIC_METER_OFF
        peak = _MIC_METER_PEAK_FLOOR
        open_failures = 0

        try:
            try:
                with _suppress_alsa_for_meter():
                    pa = pyaudio.PyAudio()
            except Exception as e:
                log(f"[SETTINGS] mic meter could not open audio: {e}")
                with self._mic_meter_lock:
                    self._mic_meter_error = (
                        "Couldn't open your microphone")
                return

            while not self._mic_meter_stop.is_set():
                with self._mic_meter_lock:
                    want = self._mic_want_device

                if want == _MIC_METER_OFF:
                    if stream is not None:
                        _close_meter_stream(stream)
                        stream = None
                        open_device = _MIC_METER_OFF
                        chunk = 0
                    with self._mic_meter_lock:
                        self._mic_drawn_level = 0.0
                    peak = _MIC_METER_PEAK_FLOOR
                    open_failures = 0
                    self._mic_meter_stop.wait(0.1)
                    continue

                if stream is None or open_device != want:
                    if stream is not None:
                        _close_meter_stream(stream)
                        stream = None
                    stream, chunk = _open_meter_stream(pa, want)
                    open_device = want if stream is not None else _MIC_METER_OFF
                    peak = _MIC_METER_PEAK_FLOOR
                    if stream is None:
                        open_failures += 1
                        with self._mic_meter_lock:
                            self._mic_drawn_level = 0.0
                            if open_failures >= 1:
                                self._mic_meter_error = (
                                    "Mic busy or unavailable")
                        self._mic_meter_stop.wait(0.4)
                        continue
                    open_failures = 0
                    log(f"[SETTINGS] mic meter listening on device {want}")

                try:
                    data = _meter_read_frames(stream, chunk)
                except Exception as e:
                    log(f"[SETTINGS] mic meter read failed: {e}")
                    _close_meter_stream(stream)
                    stream = None
                    open_device = _MIC_METER_OFF
                    chunk = 0
                    with self._mic_meter_lock:
                        self._mic_drawn_level = 0.0
                    continue

                try:
                    samples = np.frombuffer(data, dtype=np.int16)
                    if samples.size < 1:
                        self._mic_meter_stop.wait(0.02)
                        continue
                    loud = float(np.max(np.abs(samples.astype(np.float32))))
                    rms = float(np.sqrt(
                        np.mean(samples.astype(np.float32) ** 2)))
                    measure = max(loud * 0.85, rms)
                except Exception:
                    continue

                level, peak = _mic_level_from_rms(measure, peak)
                with self._mic_meter_lock:
                    self._mic_drawn_level = level
        except Exception as e:
            # Unexpected crash in the capture loop must surface as a toast,
            # not leave Test stuck "on" with a dead thread and a zero bar.
            log(f"[SETTINGS] mic meter crashed: {e}")
            with self._mic_meter_lock:
                self._mic_meter_error = (
                    f"Microphone test failed: {_format_error(e)}")
        finally:
            if stream is not None:
                _close_meter_stream(stream)
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass

    # -------------------------------------------------------------- values
    def _load(self):
        """Fill every row from the running config."""
        self._current = {}
        for field in settings_def.FIELDS:
            value = getattr(self.config, field.key, None)
            row = self._rows[field.key]
            if field.kind == "bool":
                row.set_active(bool(value))
                self._current[field.key] = bool(value)
                continue
            if field.kind == "choice":
                raw = "" if value is None else str(value)
                self._choice_values[field.key] = raw
                model = row.get_model()
                for i in range(model.get_n_items()):
                    display = model.get_string(i)
                    candidate = (self._mic_display.get(display, display)
                                 if field.key == "mic_device_index"
                                 else settings_def.choice_raw(field.key,
                                                              display))
                    if candidate == raw:
                        row.set_selected(i)
                        break
                self._current[field.key] = raw
                continue
            if field.kind in ("int", "float") and field.key in _SPIN:
                row.set_value(float(value if value is not None
                                    else field.minimum or 0))
                self._current[field.key] = str(value)
                continue
            row.set_text("" if value is None else str(value))
            self._current[field.key] = "" if value is None else str(value)

    def _refresh_dirty(self) -> bool:
        """Keep Save honest about whether there is anything to save.

        An always-enabled Save button on a page with nothing pending says
        nothing, and the only way to find out was to press it and read a
        "Nothing changed" toast. Polled rather than wired to every widget:
        four kinds of row each announce a change differently, and reading
        two dozen widgets four times a second costs nothing measurable.
        """
        self._refresh_reset_hotkeys()
        if self._working:
            return True
        # Nothing to keep honest while nobody can see it. A window built at
        # login and not yet asked for would otherwise diff every row against
        # the config twice a second for as long as it waits, which is the
        # kind of cost that makes prewarming not worth having.
        if not self.get_visible():
            return True
        try:
            changed = dict(settings_def.updates_from(self._values(),
                                                     self._current))
            model = self._selected_model()
            if model and model != self._current_model:
                changed["WHISPER_FLOW_MODEL_NAME"] = model
        except Exception:
            return True         # a half-built row must not stop the timer

        # The banner is the whole state: revealed means there is something to
        # save and says what, hidden means there is not and takes its own
        # space back with it. No disabled control to explain, and no strip of
        # empty furniture on a page where nothing has been touched.
        if changed:
            self._banner.set_title(
                f"{len(changed)} unsaved change"
                f"{'s' if len(changed) != 1 else ''}")
        self._banner.set_revealed(bool(changed))
        return True

    def _apply_values(self, values: dict) -> None:
        """Put values back into the rows, after a page has been rebuilt.

        The mirror of _values(). _load() reads the running config instead,
        which is right when the window opens and wrong here: a model
        download must not quietly undo edits made before it started.
        """
        for field in settings_def.FIELDS:
            if field.key not in values or field.key not in self._rows:
                continue
            row = self._rows[field.key]
            raw = values[field.key]
            if field.kind == "bool":
                row.set_active(bool(raw))
            elif field.kind == "choice":
                self._choice_values[field.key] = "" if raw is None else str(raw)
                model = row.get_model()
                for i in range(model.get_n_items()):
                    display = model.get_string(i)
                    candidate = (self._mic_display.get(display, display)
                                 if field.key == "mic_device_index"
                                 else settings_def.choice_raw(field.key,
                                                              display))
                    if candidate == str(raw):
                        row.set_selected(i)
                        break
            elif field.kind in ("int", "float") and field.key in _SPIN:
                try:
                    row.set_value(float(raw))
                except (TypeError, ValueError):
                    pass        # leave the row at its own default
            else:
                row.set_text("" if raw is None else str(raw))

    def _values(self) -> dict:
        values = {}
        for field in settings_def.FIELDS:
            row = self._rows[field.key]
            if field.kind == "bool":
                values[field.key] = bool(row.get_active())
            elif field.kind == "choice":
                values[field.key] = self._choice_values.get(field.key, "")
            elif field.kind in ("int", "float") and field.key in _SPIN:
                number = row.get_value()
                values[field.key] = (str(int(number)) if field.kind == "int"
                                     else f"{number:g}")
            else:
                values[field.key] = row.get_text()
        return values

    def _selected_model(self) -> str:
        for name, check in self._model_checks.items():
            if check.get_active():
                return name
        return self._current_model or ""

    # --------------------------------------------------------------- actions
    def _toast(self, message: str, button: str | None = None,
               on_button=None, progress: bool = False):
        """Say something at the foot of the window.

        `progress` is for "Saving…" and its kind: it stays until whatever
        it is waiting on reports, and that report takes its place. Queued
        behind it instead, the result never appeared - libadwaita stops a
        toast's clock while the pointer is over it, and the toast comes up
        exactly where the Save button was, under the pointer that just
        clicked it. "Saving…" then sat there for as long as the mouse did,
        with "Saved" waiting in line behind it.
        """
        self._end_progress_toast()
        toast = Adw.Toast.new(message)
        toast.set_timeout(0 if progress else 8)
        if progress:
            self._progress_toast = toast
        if button and on_button:
            toast.set_button_label(button)
            toast.connect("button-clicked", lambda *_: on_button())
        self._last_toast_title = message
        self._toasts.add_toast(toast)

    def _end_progress_toast(self) -> None:
        """Take down a "…ing" toast: what it was waiting on has answered."""
        toast, self._progress_toast = (
            getattr(self, "_progress_toast", None), None)
        if toast is not None:
            try:
                toast.dismiss()
            except Exception:
                pass

    def _copy_text(self, text: str) -> bool:
        """Put `text` on the system clipboard, best effort.

        Through a content provider rather than Gdk.Clipboard.set(), which is
        a varargs C convenience with no binding: the introspected pair is
        what every GTK4 version here offers (same as _copy_version).
        """
        try:
            display = self.get_display()
            if display is None:
                return False
            provider = Gdk.ContentProvider.new_for_value(
                GObject.Value(str, text))
            display.get_clipboard().set_content(provider)
            return True
        except Exception as e:
            log(f"[SETTINGS] could not copy to clipboard: {e}")
            return False

    def _toast_error(self, title: str, detail: str | None = None,
                     on_retry=None) -> None:
        """Report a failure with Copy error and Retry.

        A toast holds one button, which is never enough for an error somebody
        might need to send to a bug tracker and might need to try again.
        Where libadwaita has a message dialog there is room for both, and the
        clipboard is left alone: this is an app that pastes, and an error
        silently replacing what someone was about to paste is a second
        failure. On a libadwaita too old for MessageDialog the toast keeps
        the single button - Retry when there is something to retry - so the
        details go on the clipboard there, and the "(details copied to
        clipboard)" suffix says where the story went.
        """
        self._end_progress_toast()
        self._last_toast_title = title
        message = detail or title
        self._last_error_dialog = None
        if getattr(Adw, "MessageDialog", None) is not None:
            # What it means first; the raw text is what Copy error copies.
            dialog = Adw.MessageDialog.new(self, title, _plain_error(message))
            # Wide enough for the buttons to sit in a row: narrow, they
            # stacked into three full-width slabs.
            dialog.set_default_size(440, -1)
            # Left to right: the side action, dismiss, then the way forward.
            dialog.add_response("copy", "Copy error")
            dialog.add_response("close", "Close")
            dialog.set_default_response("close")
            if on_retry is not None:
                dialog.add_response("retry", "Retry")
                dialog.set_response_appearance(
                    "retry", Adw.ResponseAppearance.SUGGESTED)
                dialog.set_default_response("retry")

            def on_response(_dialog, response):
                if response == "retry":
                    on_retry()
                elif response == "copy":
                    if self._copy_text(message):
                        self._toast("Error copied")
                _dialog.close()

            dialog.connect("response", on_response)
            self._last_error_dialog = dialog
            dialog.present()
            return
        copied = self._copy_text(message)
        suffix = " (details copied to clipboard)" if copied else ""
        self._toast(f"{title}{suffix}",
                    button="Retry" if on_retry is not None else None,
                    on_button=on_retry)


    def _on_cancel(self):
        """Throw away unsaved edits and put the rows back to the last save.

        Does not write the .env and does not restart. Escape does the same.
        """
        if self._working:
            return
        try:
            changed = dict(settings_def.updates_from(self._values(),
                                                     self._current))
            model = self._selected_model()
            if model and model != self._current_model:
                changed["WHISPER_FLOW_MODEL_NAME"] = model
        except Exception:
            changed = {"_": True}
        if not changed:
            self._banner.set_revealed(False)
            return

        self._apply_values(self._current)
        self._refresh_reset_hotkeys()
        # Model radios are not in _current; restore the saved choice.
        if self._current_model and self._current_model in self._model_checks:
            self._model_checks[self._current_model].set_active(True)
        self._banner.set_revealed(False)
        self._toast("Changes discarded")

    def _on_save(self):
        """Return from the click immediately; write and restart off-thread.

        Disk, PortAudio and systemctl must never run under a button-clicked
        handler, and ComboRow must not be read here either - that freezes
        the device popover on Windows. Values come from the notify cache.
        Write and restart failures are reported separately so a permission
        error does not look like a successful save, and a restart failure
        still offers Retry after the file is on disk.
        """
        if self._working:
            return
        self._working = True
        self._banner.set_revealed(False)
        if self._mic_meter_active:
            self._stop_mic_test()
        # Honest until the write lands - "Saved" only after success.
        self._toast("Saving…", progress=True)
        GLib.idle_add(self._begin_save)

    def _begin_save(self) -> bool:
        """Validate cached values, then write .env and restart off-thread."""
        try:
            values = self._values()
            problem = settings_def.validate(values)
            if problem:
                self._working = False
                self._toast(problem)
                try:
                    self._refresh_dirty()
                except Exception:
                    pass
                return False
            updates = settings_def.updates_from(values, self._current)
            if "MIC_DEVICE_INDEX" in updates:
                # The name goes with the number: see config.mic_device_name.
                index = updates["MIC_DEVICE_INDEX"]
                name = (getattr(self, "_mic_names", {}).get(str(index))
                        if index is not None else None)
                updates["MIC_DEVICE_NAME"] = (_env_quoted(name) if name
                                              else None)
            model = self._selected_model()
            if model and model != self._current_model:
                updates["WHISPER_FLOW_MODEL_NAME"] = model
        except Exception as e:
            log(f"[SETTINGS] save prepare failed: {e}")
            self._working = False
            self._toast(f"Couldn't read your settings: {_format_error(e)}")
            return False
        if not updates:
            self._working = False
            self._toast("Nothing to save")
            return False

        env_path = Path(self.config.config_dir) / ".env"

        def work():
            try:
                envfile.set_values(env_path, updates)
            except OSError as e:
                log(f"[SETTINGS] could not write {env_path}: {e}")
                return ("write_failed", _format_error(e))
            except Exception as e:
                log(f"[SETTINGS] could not write {env_path}: {e}")
                return ("write_failed", _format_error(e))
            log(f"[SETTINGS] saved {sorted(updates)} to {env_path}")
            if not settings_def.needs_restart(updates):
                # The daemon reads these again at its next recording
                # (daemon._take_saved_settings): nothing to take down, so
                # nothing that can fail to come back.
                return ("ok", "taken up at the next recording")
            try:
                restart_ok, detail = restart.restart_daemon()
            except Exception as e:
                log(f"[SETTINGS] restart after save failed: {e}")
                return ("restart_failed", _format_error(e))
            if not restart_ok:
                return ("restart_failed", detail or "restart failed")
            return ("ok", detail)

        def done(ok, result):
            self._working = False
            if not ok:
                self._save_write_failed(_format_error(result))
                return
            try:
                phase, detail = result
            except (TypeError, ValueError):
                self._save_write_failed(_format_error(result))
                return
            if phase == "ok":
                self._current = values
                self._current_model = model or self._current_model
                self._refresh_model_rows()
                self._toast("Saved")
                return
            if phase == "write_failed":
                self._save_write_failed(detail)
                return
            # File is on disk; only the restart failed.
            self._current = values
            self._current_model = model or self._current_model
            self._toast_error(
                "Saved, but Whisper Flow couldn't restart", detail,
                on_retry=lambda: self._restart_daemon(
                    toast_start="Restarting…",
                    toast_ok="Restarted",
                    toast_fail_prefix="Couldn't restart",
                ),
            )

        _run_in_background("save", work, done)
        return False

    def _save_write_failed(self, detail: str) -> None:
        """Write never landed: keep edits dirty and tell the user why."""
        self._toast_error("Couldn't save", detail, on_retry=self._on_save)
        # Banner was hidden for the attempt; dirty poll would re-show it on
        # the next tick, but re-evaluate now so the failure is obvious.
        try:
            self._refresh_dirty()
        except Exception as e:
            log(f"[SETTINGS] dirty refresh after save failure: {e}")

    def _on_restart(self):
        """Manual restart (still available if something else needs one)."""
        self._restart_daemon(toast_start="Restarting…",
                             toast_ok="Restarted",
                             toast_fail_prefix="Couldn't restart")

    def _restart_daemon(self, toast_start: str, toast_ok: str,
                        toast_fail_prefix: str) -> None:
        """Stop and start the daemon off the GTK thread."""
        if self._working:
            return
        self._working = True
        if self._mic_meter_active:
            self._stop_mic_test()
        self._show_daemon_working(True)
        self._toast(toast_start, progress=True)

        def work():
            try:
                return restart.restart_daemon()
            except Exception as e:
                log(f"[SETTINGS] restart_daemon raised: {e}")
                return False, _format_error(e)

        def done(ok, result):
            self._working = False
            self._show_daemon_working(False)
            # Now, not at the next two-second watch: the row said "Not
            # running" while the toast beside it said the app was back.
            try:
                self._daemon_pid = restart.daemon_pid()
                self._apply_daemon_status()
            except Exception as e:
                log(f"[SETTINGS] could not re-read the daemon status: {e}")
            if not ok:
                self._toast_error(
                    f"{toast_fail_prefix}: {_format_error(result)}",
                    on_retry=lambda: self._restart_daemon(
                        toast_start, toast_ok, toast_fail_prefix),
                )
                return
            try:
                restart_ok, detail = result
            except (TypeError, ValueError):
                self._toast_error(
                    f"{toast_fail_prefix}: {_format_error(result)}",
                    on_retry=lambda: self._restart_daemon(
                        toast_start, toast_ok, toast_fail_prefix),
                )
                return
            if restart_ok:
                self._toast(toast_ok)
            else:
                self._toast_error(
                    f"{toast_fail_prefix}: {detail}",
                    on_retry=lambda: self._restart_daemon(
                        toast_start, toast_ok, toast_fail_prefix),
                )

        _run_in_background("restart", work, done)

    def _cancel_download(self, model: str):
        """Stop the download this row's ring belongs to.

        Said on the row at once, rather than by a toast that queues behind
        another for every extra click while the download thread finishes the
        chunk it is in.
        """
        evt = self._download_cancel
        keys = self._downloading_keys or {self._downloading_model}
        if evt is None or model not in keys:
            return
        evt.set()
        for key in keys:
            slot = self._model_slots.get(key)
            stop = slot.get_child_by_name("progress") if slot else None
            if stop is not None:
                stop.set_tooltip_text("Stopping…")
                stop.set_sensitive(False)

    def _start_download(self, model: str):
        if self._working:
            return
        # A GPU model is no use on the CPU engine: fetch the engine with it,
        # in the one download the Use my GPU button runs.
        if model in GPU_MODELS and self.backend.needs_gpu_upgrade():
            self._start_engine_download(model)
            return
        self._working = True
        self._downloading_model = model
        self._downloading_keys = {model}
        self._download_cancel = threading.Event()
        self._sync_model_slots()
        self._show_download_progress(0.0)
        cancel_evt = self._download_cancel

        def work():
            try:
                ok = self.backend.install(model, progress=self._on_progress,
                                          cancel_event=cancel_evt)
                err = None
            except Exception as e:
                log(f"[SETTINGS] download failed: {e}")
                ok, err = False, _format_error(e)
            GLib.idle_add(self._download_done, model, ok, err)

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-model-download").start()

    def _download_done(self, model: str, ok: bool, err: str | None = None):
        self._working = False
        self._download_cancel = None
        self._downloading_model = None
        self._downloading_keys = None
        if ok:
            # The row takes the model in place, and is chosen: the save bar
            # that comes up says what is left to do, so no toast says it a
            # second time from the same corner of the window.
            self._rebuild_speech_page()
            if model in self._model_checks:
                self._model_checks[model].set_active(True)
            return
        self._refresh_model_rows()
        if err and "cancelled" in err.lower():
            return              # the Download button coming back says it
        self._toast_error("Download failed", err or "The download failed.",
                          on_retry=lambda m=model: self._start_download(m))

    def _refresh_model_rows(self) -> bool:
        """Bring the model rows up to date without replacing them.

        Replacing them moved everything: the page scrolled back to the top,
        focus was lost, and every row's slot rebuilt under the pointer. The
        list only changes shape when a model appears or disappears from the
        catalogue (Parakeet's worker arriving), and only then is a rebuild
        the answer. False means the rows no longer match and it is.
        """
        if not self._model_rows:
            return False
        try:
            items = settings_def.by_accuracy(self.backend.model_inventory())
        except Exception as e:
            log(f"[SETTINGS] could not read the models: {e}")
            return True
        if [item["name"] for item in items] != list(self._model_rows):
            return False
        any_gpu = any(item["accelerated"] for item in items)
        for item in items:
            self._update_model_row(item, any_gpu)
        current = self._model_checks.get(self._current_model or "")
        if current is not None and not current.get_active():
            current.set_active(True)
        self._model_group.set_header_suffix(self._model_header())
        for slot in self._model_slots.values():
            stop = slot.get_child_by_name("progress")
            if stop is not None:
                stop.set_sensitive(True)
        self._sync_model_slots()
        return True

    def _rebuild_speech_page(self, focus: bool = True):
        """Bring the Speech page up to date after what is on disk changed.

        In place where the list is the same shape (_refresh_model_rows), which
        is nearly always. Otherwise the page is built again, and then the
        rows on it start empty: the port read 0, "Run the speech engine
        locally" read off, and the server URL blank - none of which the user
        touched. _current still held the real values, so Save saw the
        difference as deliberate and would have written it. What stopped it
        was the port failing validation at 0, which is why this surfaced as a
        confusing complaint about a port nobody had edited rather than as
        local transcription silently turning itself off.

        Carried across rather than reloaded from config, because a download
        does not discard edits made before it started.

        `focus` is for the callers this follows a click on. The daemon
        changing model underneath is not a click, and yanking someone off the
        Hotkeys page to show them a model they did not ask about is not an
        improvement.

        Speech lives inside a host box that never leaves the ViewStack, so
        rebuilding swaps only that page's contents. The old approach removed
        and re-added stack pages to fix tab order (add_* always appends), and
        reparenting pages that had already been shown access-violated the
        view switcher on Windows.
        """
        keep = self._values()
        if self._refresh_model_rows():
            return
        # The old page's widgets are about to be dropped; holding references
        # to them means a later download writes progress into a ring nobody
        # can see.
        self._model_checks = {}

        host = self._page_hosts.get("model")
        if host is None:
            return
        old = host.get_first_child()
        if old is not None:
            host.remove(old)
        host.append(self._build_speech_page("Model"))

        if focus:
            self._stack.set_visible_child_name("model")
        self._apply_values(keep)

    def _on_progress(self, stage: str, fraction: float):
        # One redraw per main-loop turn, however often the download reports.
        pending = self._progress_pending
        self._progress_pending = (stage, fraction)
        if pending is None:
            GLib.idle_add(self._flush_progress)

    def _flush_progress(self) -> bool:
        latest, self._progress_pending = self._progress_pending, None
        if latest is not None and self._working:
            stage, fraction = latest
            self._show_download_progress(fraction, stage)
        return False

    def _apply_progress(self, fraction: float):
        self._show_download_progress(fraction)

    def _open_config_folder(self):
        """Open the config dir without blocking the UI on a hung file manager."""
        path = str(self.config.config_dir)

        def work():
            try:
                if sys.platform == "win32":
                    os.startfile(path)  # type: ignore[attr-defined]
                else:
                    subprocess.Popen(
                        ["xdg-open", path],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
            except Exception:
                GLib.idle_add(self._toast, f"Config folder: {path}")

        _run_in_background("open-config", work)

    # ------------------------------------------------------------------ blur
    def _frost(self):
        """Switch to the translucent stylesheet, once there is blur behind it.

        Only ever called after a backdrop is confirmed: these surfaces are
        see-through, and over an opaque window they would show the desktop
        grey of nothing at all rather than frosted glass.
        """
        provider = Gtk.CssProvider()
        _load_css(provider, CSS_BLUR)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1)
        self.add_css_class("blurred")

    def _frost_win32(self):
        """Wayland frost, then Windows overrides that un-slab the acrylic.

        CSS_BLUR alone paints @window_bg_color at 0.66 and the window fill
        the same way - correct on Wayland, fatal on Windows where acrylic is
        already the material. CSS_WIN_BACKDROP clears those and every
        intermediate node so the blur is what the eye sees.
        """
        if self._win_frosted:
            self.add_css_class("blurred")
            return
        self._frost()
        provider = Gtk.CssProvider()
        _load_css(provider, CSS_WIN_BACKDROP)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 2)
        self._win_frosted = True

    def _on_realize(self, *_):
        """Frost the window where the platform offers a backdrop."""
        if sys.platform == "win32":
            self._ensure_win32_backdrop(set_icon=True)
            return
        if not (os.environ.get("WAYLAND_DISPLAY")
                or os.environ.get("XDG_SESSION_TYPE") == "wayland"):
            return
        if wayland_blur.gtk_claims_background_effects():
            # As in hud_app: asking for a second effect object answers
            # background_effect_exists, and the compositor kills the whole
            # connection over it. A plain window is worth more than no
            # window.
            log("[SETTINGS] backdrop blur: GTK owns this surface's effect; "
                "blur request skipped")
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
            self._blur = wayland_blur.enable_window_blur(
                wl_display, wl_surface, WIDTH, self._height, CORNER_RADIUS,
                inset=1, active=True)
            if not self._blur:
                return
            self._frost()
            log("[SETTINGS] backdrop blur enabled")
        except Exception as e:
            log(f"[SETTINGS] blur unavailable: {e}")

    def _on_map_win32(self, *_):
        """Re-apply acrylic when the window actually appears.

        Prewarm builds the HWND at login with no pixels on screen. DWM is
        free to drop composition attributes on an unmapped window, and even
        when it keeps them the first map is when the material has to be
        right. Cheap, and the path that makes tray → Settings glass.
        """
        self._ensure_win32_backdrop()
        return False

    def _ensure_win32_backdrop(self, set_icon: bool = False) -> bool:
        """Acrylic behind the window, through DWM. Safe to call more than once.

        The pill could not use this - the backdrop is the window's rectangle
        and ignores any attempt to shape it - but a settings window is a
        rectangle, so it is precisely the intended case. GTK's transparent
        pixels let it through; nothing else is needed.

        Only accent acrylic is useful under GTK: the documented
        DWMWA_SYSTEMBACKDROP_TYPE paints the frame, which a toolkit that
        owns its client area never shows. apply_backdrop still tries that
        fallback, but we only frost when the client-area material landed.

        Worth knowing when this looks flat: Windows drops every acrylic and
        Mica surface to a solid fallback colour under battery saver, and
        again in a remote session. Nothing here is wrong when that happens.
        """
        try:
            from . import blur_win
        except Exception as e:                  # not a Windows build
            log(f"[SETTINGS] no Windows backdrop support: {e}")
            return False
        try:
            surface = self.get_surface()
            if surface is None:
                return False
            hwnd = blur_win.surface_handle(_gobject_pointer(surface))
            if not hwnd:
                log("[SETTINGS] no HWND; window stays opaque")
                return False
            # Icon is independent of the material: set once on first realize.
            if set_icon:
                self._set_window_icon(hwnd)
            applied = blur_win.apply_backdrop(hwnd, transient=True)
            if applied != "accent-acrylic":
                # Documented backdrop alone is invisible through GTK's client
                # area - the commit that added this called that out. Do not
                # frost as if glass is there; the user would get a clear
                # (or slab) window and no blur.
                if applied:
                    log(f"[SETTINGS] backdrop {applied} is not client acrylic; "
                        f"window stays unfrosted")
                else:
                    log("[SETTINGS] backdrop unavailable; window stays opaque")
                return False
            self._frost_win32()
            if applied != self._win_backdrop:
                log(f"[SETTINGS] backdrop blur enabled ({applied})")
            self._win_backdrop = applied
            return False                    # idle_add: run once
        except Exception as e:
            log(f"[SETTINGS] blur unavailable: {e}")
            return False

    @staticmethod
    def _set_window_icon(hwnd: int) -> None:
        """Put the app's mark on the taskbar button.

        GTK sets a window's icon by name, out of the icon theme, and the
        theme shipped with this build is Adwaita's symbolic set - which has
        no entry for this application. So the window carried no icon at all
        and the taskbar drew a blank sheet beside a tray showing a
        microphone.

        Drawn here rather than shipped as a file, from the same code as the
        tray and the executable, which is the only arrangement in which the
        three cannot drift apart. It is the small sizes only and it costs a
        few milliseconds; the file goes as soon as Windows has read it.
        """
        import tempfile

        try:
            from . import blur_win, icon
        except Exception as e:                  # not a Windows build
            log(f"[SETTINGS] no window icon: {e}")
            return
        path = None
        try:
            fd, path = tempfile.mkstemp(suffix=".ico", prefix="whisper-flow-")
            os.close(fd)
            icon.write_ico(path, sizes=icon.WINDOW_ICO_SIZES)
            if not blur_win.set_window_icon(hwnd, path):
                log("[SETTINGS] the window icon was refused")
        except Exception as e:
            log(f"[SETTINGS] could not set the window icon: {e}")
        finally:
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass


def _retire_if_unseen(window: "SettingsWindow") -> bool:
    """Leave, unless there is a window on screen that someone is using.

    End of stream means the daemon has gone, and a window nobody has asked
    for goes with it - that is what stops a prewarmed one, which has no tray
    icon and nothing on screen, from being stranded as an invisible process
    after the app it belongs to has quit.

    A window that is up is a different thing entirely. Save restarts the
    daemon from this very window; taking the window away mid-toast would
    look like a freeze. So EOF alone keeps a visible window until the user
    closes it. Tray Exit is not EOF: it writes the ``quit`` command first.
    """
    if window.get_visible():
        log("[SETTINGS] the daemon has gone; this window stays until closed")
        return False
    os._exit(0)


def _quit_settings(window: "SettingsWindow") -> bool:
    """Exit because the tray (or parent) asked, even if the window is open."""
    log("[SETTINGS] quit requested")
    try:
        window.release_single()
    except Exception:
        pass
    try:
        app = window.get_application()
        if app is not None:
            app.quit()
    except Exception:
        pass
    os._exit(0)


def _command_loop(window: "SettingsWindow") -> None:
    """Read the daemon's orders from stdin, for a window built in advance."""
    try:
        for line in sys.stdin:
            command = line.strip()
            if command == "show":
                # Stamped here rather than in the callback: the click is what
                # the user is timing, and idle_add may not run for a frame.
                at = time.time()
                GLib.idle_add(window.show_for_click, at)
            elif command == "quit":
                GLib.idle_add(_quit_settings, window)
                return
    except Exception:
        pass
    # Asked on the main loop, because that is the thread that knows whether
    # anything is on screen.
    GLib.idle_add(_retire_if_unseen, window)


def main() -> int:
    # This window runs as its own process and never turned logging on, so
    # every log() in it went to the ring buffer and nowhere else - including
    # the line saying whether backdrop blur was applied, and the one saying
    # why it was not. Diagnosing "the blur is missing" meant re-running it by
    # hand with the flag forced; the daemon's own setting answers it now.
    #
    # Soft renderer on Windows: GSK's GL/Vulkan path has been seen to paint
    # CSS alpha as opaque, which covers accent acrylic completely - the
    # material is applied and the window still looks solid. Cairo honours
    # the transparent fills CSS_WIN_BACKDROP depends on.
    if sys.platform == "win32":
        os.environ.setdefault("GSK_RENDERER", "cairo")

    config = None
    try:
        config = Config()
        # Always print here: this process's stdout is piped to the daemon,
        # which drains it into the tray log. Backend downloads (engine/model)
        # run in this process, so without this their progress and failures
        # are invisible — a failed "Install GPU engine" click leaves no trace
        # in the log the tray offers. The daemon's own print setting is
        # untouched; this only affects this tool process.
        set_logging_enabled(True)
    except Exception:
        try:
            set_logging_enabled(True)
        except Exception:
            pass                # a bad config must not cost us the window

    # Started before the click, to be shown when it comes. Only when the
    # daemon says so: run by hand, stdin is inherited and reaches end of
    # stream at once, which would close the window as soon as it opened.
    resident = os.environ.get("WHISPER_FLOW_SETTINGS_RESIDENT") == "1"

    # A background prewarm must not activate an existing instance. Service
    # registration declines a duplicate without sending it an activate call.
    flags = (Gio.ApplicationFlags.IS_SERVICE if resident
             else Gio.ApplicationFlags.FLAGS_NONE)
    app = Adw.Application(application_id="dev.whisperflow.settings", flags=flags)
    # A raise inside activate is not an error anyone sees. GObject catches
    # whatever a Python signal handler throws, prints it to a stderr nobody
    # is reading, and returns; the application then runs its main loop with
    # no window, forever. That is precisely how this failed on Windows - the
    # daemon watches the exit code, saw a process still running, and reported
    # a window it had opened. Take the process down with a code instead, so
    # the daemon's "no window was shown" path can do its job.
    failure = []

    def build(app):
        try:
            # One window only. activate runs again when a second process
            # (or a second tray click via D-Bus / app unique name) reaches
            # this one - building another SettingsWindow each time stacked
            # copies on the desktop. Raise the existing one instead.
            for existing in app.get_windows():
                if isinstance(existing, SettingsWindow):
                    GLib.idle_add(existing.show_for_click, time.time())
                    return

            # A window is already on screen in another process (this
            # daemon's earlier one, one left open across a restart, one
            # started by hand): ask it to come forward and leave, rather than
            # build a second. A prewarmed window is exempt here - it is
            # hidden, and claims the lock only when it is actually shown.
            if not resident and config is not None:
                if settings_single.owner(config.config_dir) is not None:
                    settings_single.request_raise(config.config_dir)
                    log("[SETTINGS] another settings window is open; asked "
                        "it to come forward")
                    app.quit()
                    return

            window = SettingsWindow(application=app, config=config)
            window.connect("close-request",
                           lambda *_: (window.release_single(), False)[1])
            _mark("window constructed")
            # present() only queues the window. The frame clock is what says
            # something is actually on screen, which is the number that
            # matches what the user is waiting for.
            window.connect(
                "map", lambda *_: _mark("window mapped", window._show_t0))
            if resident:
                # No window on screen and none wanted yet. hold() is what
                # keeps the process alive meanwhile: GtkApplication ends its
                # main loop when the last window goes, and a window that has
                # never been shown is close enough to none for that to bite.
                app.hold()
                # And released when the window is closed, or the process
                # would go on running with nothing on screen: the daemon
                # adopts a newly downloaded model when this process exits,
                # so one that never exits is one that never hands anything
                # over. False lets the close proceed as it normally would.
                window.connect("close-request",
                               lambda *_: (app.release(), False)[1])
                # Realized now, so the surface, its HWND, the CSS and the
                # first style pass are all done before the click. What is
                # left for the click is a map.
                # Realize creates the surface but must not show it: on some
                # compositors a realized-but-not-hidden window flashes on
                # screen at startup, which reads as a "settings prompt"
                # popping up unasked.
                window.set_visible(False)
                window.realize()
                window.hide()
                _mark("built and waiting for the click")
                threading.Thread(
                    target=_command_loop, args=(window,), daemon=True,
                    name="whisper-flow-settings-commands").start()
                return
            if not window.claim_single():
                app.quit()          # lost the race to another window
                return
            window.present()
        except Exception:
            import traceback
            failure.append(traceback.format_exc())
            log(f"[SETTINGS] the window could not be built:\n{failure[0]}")
            app.quit()

    if resident:
        app.connect("startup", build)
    app.connect("activate", build)
    status = app.run(sys.argv[:1])
    if failure:
        print(failure[0], file=sys.stderr, flush=True)
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())

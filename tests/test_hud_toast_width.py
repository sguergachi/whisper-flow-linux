"""A label on the pill is read whole: the capsule grows to carry it."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

cairo = pytest.importorskip("cairo")
gi = pytest.importorskip("gi")

import whisper_flow.hud_app as hud_app_module

H = hud_app_module


def _window(text=None, monitor_width=None):
    win = H.HudWindow.__new__(H.HudWindow)
    win.toast_text = text
    win._toast_w = H.WIDTH
    win._monitor = None
    if monitor_width:
        win._monitor = SimpleNamespace(get_geometry=lambda: SimpleNamespace(
            x=0, y=0, width=monitor_width, height=1080))
    if text:
        win._toast_w = win._toast_width(text)
    return win


def _layout(width):
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1, 1)
    win = _window()
    return win._toast_layout(cairo.Context(surface), width)


def test_a_recording_keeps_the_pill_width():
    assert _window()._window_width() == H.WIDTH


def test_a_short_label_never_shrinks_the_pill():
    assert _window("Hi")._window_width() == H.WIDTH


def test_a_device_name_grows_the_capsule_to_fit_it_whole():
    text = "Mic: Microphone Array (Realtek(R) Audio)"
    win = _window(text, monitor_width=1920)
    width = win._window_width()
    assert H.WIDTH < width < H.TOAST_MAX_W
    layout = _layout(width)
    assert H._fit_toast(layout, text) == H._toast_markup(text)
    assert not layout.is_ellipsized()


def test_the_capsule_stops_at_its_cap_and_at_the_screen():
    text = "Mic: " + "Very Long Device Name " * 12
    assert _window(text, monitor_width=1920)._window_width() == H.TOAST_MAX_W
    assert _window(text, monitor_width=400)._window_width() == 400 - 48


def test_past_the_cap_the_name_gives_way_and_the_label_stays():
    name = "Microphone Array (Intel Smart Sound Technology for Digital Microphones) x" * 2
    text = f"Mic: {name}"
    layout = _layout(H.TOAST_MAX_W)
    markup = H._fit_toast(layout, text)
    assert ">Mic</span>" in markup
    assert "…" in markup
    assert markup.rstrip().endswith("x")          # the name's end survives
    assert not layout.is_ellipsized()


def test_a_wide_label_grows_about_the_dragged_pills_centre():
    win = _window("Mic: Microphone Array (Realtek(R) Audio)",
                  monitor_width=1920)
    extra = win._window_width() - H.WIDTH
    assert win._centred((500, 40)) == (500 - extra // 2, 40)


def test_a_label_is_refitted_when_the_monitor_changes():
    """Unplugging a screen must not leave the label capped by the old one."""
    text = "Mic: " + "Very Long Device Name " * 12
    win = _window(text, monitor_width=1920)
    assert win._window_width() == H.TOAST_MAX_W
    resized, placed = [], []
    win._window_resize = lambda force=False: resized.append(force)
    win._apply_position = lambda: placed.append(True)
    win._monitor = SimpleNamespace(get_geometry=lambda: SimpleNamespace(
        x=0, y=0, width=400, height=1080))
    win._reflow_for_monitor()
    assert win._window_width() == 400 - 48
    assert resized == [True]
    assert placed == [True]


def test_the_pill_is_refitted_and_repositioned_when_the_monitor_changes():
    win = _window()
    events = []
    win._window_resize = lambda force=False: events.append(("resize", force))
    win._apply_position = lambda: events.append(("place",))
    win._reflow_for_monitor()
    assert win._window_width() == H.WIDTH
    assert events == [("resize", True), ("place",)]


def test_screen_changes_refit_even_when_the_monitor_object_stays():
    win = _window()
    win._monitor_still_there = lambda: True
    refitted = []
    win._reflow_for_monitor = lambda: refitted.append(True)
    win._on_monitors_changed()
    assert refitted == [True]


def test_a_surface_scale_change_refits_the_capsule():
    win = _window()
    refitted = []
    win._reflow_for_monitor = lambda: refitted.append(True)
    win._on_monitor_changed()
    assert refitted == [True]


def test_a_toast_is_measured_against_the_monitor_it_lands_on():
    """A toast after a disconnect must not keep the old screen's cap.

    The mic-switch toast is exactly what a monitor unplug produces, and
    begin_toast measured it against whatever monitor the pill last
    adopted - the disconnected one's width - and resized without
    forcing, so a stale physical size survived too.
    """
    text = "Mic: " + "Very Long Device Name " * 12
    win = _window(text, monitor_width=1920)
    win._toast_token = 0
    win._quit_gen = 0
    win._resident = True
    win._quitting = False

    def adopt_current(point):
        win._monitor = SimpleNamespace(
            get_geometry=lambda: SimpleNamespace(
                x=0, y=0, width=400, height=1080))

    win._move_to_monitor = adopt_current
    win.get_mapped = lambda: True      # an uninitialised window cannot say
    resized = []
    win._window_resize = lambda force=False: resized.append(force)
    win._apply_position = lambda: None
    win._start_fade_in = lambda: None
    win._put_up = lambda: None
    win.begin_toast(text)
    assert win._window_width() == 400 - 48
    assert resized == [True]


def test_every_show_reissues_the_window_size():
    """The pill's logical width never changes, so an unforced resize is
    always a no-op - and a physical size left over from a disconnected
    monitor's scale factor rides into the next recording. Each show
    forces it, against whatever output the pill is on by then."""
    import threading
    from collections import deque

    win = _window()
    win.waiting = False
    win._quitting = False
    win.level_file = ""
    win._quit_gen = 0
    win._toast_token = 0
    win._levels_lock = threading.Lock()
    win._rms_history = deque()
    win._move_to_monitor = lambda point: None
    win.get_mapped = lambda: True      # an uninitialised window cannot say
    resized = []
    win._window_resize = lambda force=False: resized.append(force)
    win._apply_position = lambda: None
    win._start_fade_in = lambda: None
    win._put_up = lambda: None
    win._begin_show("levels", "", False, False)
    assert resized == [True]


def test_the_capsule_is_not_stretched_by_a_window_left_too_wide():
    """A display change can leave the window wider than the pill. The pill
    was drawn across whatever width it was given."""
    win = _window()
    win._draws = 0
    win.alpha = win.grow = 1.0
    win._quitting = False
    win.stop_button = False
    painted = []

    class Stop(Exception):
        pass

    def chrome(w, h):
        painted.append(w)
        raise Stop

    win._chrome_surface = chrome
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 700, H.HEIGHT)
    with pytest.raises(Stop):
        win._draw(None, cairo.Context(surface), 700, H.HEIGHT)
    assert painted == [H.WIDTH]


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 3.0])
@pytest.mark.parametrize("fractions", [False, True])
def test_gdk_never_reads_back_less_than_gtk_asked_for(
        monkeypatch, scale, fractions):
    """GDK reads the window's size back rounded up, in its own units, and
    grows any window smaller than GTK's request - at every layout, for ever,
    against the size held by the window procedure."""
    import math
    monkeypatch.setattr(H, "IS_WINDOWS", True)
    win = _window("Mic: Microphone Array (Realtek(R) Audio)",
                  monitor_width=1920)
    win.stop_button = win.processing = False
    win._monitor.now = lambda: None
    win._monitor.get_scale = lambda: scale
    drawn = scale if fractions else max(1, int(scale))
    win.get_surface = lambda: SimpleNamespace(get_scale=lambda: drawn)
    physical, asked = win._physical_size(), win._gtk_size()
    assert abs(physical[0] - win._window_width() * scale) < 1
    for real, gtk in zip(physical, asked):
        assert gtk <= math.ceil(real / drawn) <= gtk + 1
    # And GTK's units times the zoom fill the window.
    assert abs(asked[0] / win._zoom_win32() - win._window_width()) < 1.5


def test_a_scaled_pill_is_drawn_large_not_in_a_corner():
    win = _window()
    win._draws, win.alpha, win.grow = 0, 1.0, 1.0
    win._quitting = win.stop_button = win.processing = False
    win._zoom = 1.5
    seen = []

    class Stop(Exception):
        pass

    def chrome(w, h):
        seen.append((w, h, context.get_matrix().xx))
        raise Stop

    win._chrome_surface = chrome
    size = (int(H.WIDTH * 1.5), int(H.HEIGHT * 1.5))
    context = cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, *size))
    with pytest.raises(Stop):
        win._draw(None, context, *size)
    assert seen == [(H.WIDTH, pytest.approx(H.HEIGHT, abs=1), 1.5)]


def test_the_windows_capsule_is_small_and_can_still_be_used():
    """"It's a little bit too big. Can we reduce the size down by 0.5x".
    Half was then "a little bit too small": up 30%."""
    import json
    import os
    import subprocess
    code = ("import sys, json; sys.path.insert(0, 'src');"
            "import whisper_flow.hud_app as H;"
            "print('SIZES' + json.dumps([H.WIDTH, H.HEIGHT, H.CLOSE_HIT_W,"
            " H.CLOSE_R, H.STOP_BTN_W, H.STOP_BTN_H - H.STOP_OVERLAP,"
            " H.STOP_BTN_X]))")
    env = {**os.environ, "WHISPER_FLOW_HUD_HEIGHT": "25"}
    out = subprocess.run([sys.executable, "-c", code], env=env, timeout=60,
                         capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1]).stdout
    width, height, close_w, close_r, stop_w, stop_h, stop_x = json.loads(
        out.split("SIZES")[1])
    assert (width, height) == (124, 25)
    assert close_w >= 20 and close_r >= 2.4         # seen, and hit
    assert stop_w >= 30 and stop_h >= 14
    assert stop_x * 2 + stop_w == width             # centred under the pill
    if sys.platform == "win32" and "WHISPER_FLOW_HUD_HEIGHT" not in os.environ:
        assert H.HEIGHT == 25

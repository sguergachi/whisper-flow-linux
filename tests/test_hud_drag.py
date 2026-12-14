"""The pill must track the cursor while dragging, not trail it.

Gesture offsets are local to the moving surface, so they cannot measure
cursor travel on Wayland. Relative pointer motion must track independently
of those offsets. Position changes stay coalesced, with anchors set only on
the transition between docked and dragged.
"""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

cairo = pytest.importorskip("cairo")
gi = pytest.importorskip("gi")

import whisper_flow.hud_app as hud_app_module


def _drag_window(pos):
    win = hud_app_module.HudWindow.__new__(hud_app_module.HudWindow)
    win._pos = pos
    win._layer_top_left = False
    win._monitor = None
    return win


def _fake_layer_shell():
    calls = {"anchor": [], "margin": []}
    fake = Mock()
    fake.Edge.LEFT = "L"
    fake.Edge.TOP = "T"
    fake.Edge.BOTTOM = "B"
    fake.set_anchor.side_effect = lambda w, e, v: calls["anchor"].append((e, v))
    fake.set_margin.side_effect = lambda w, e, v: calls["margin"].append((e, v))
    return fake, calls


def test_repeated_moves_set_anchors_once(monkeypatch):
    fake, calls = _fake_layer_shell()
    monkeypatch.setattr(hud_app_module, "LayerShell", fake)
    win = _drag_window((100, 200))
    for x in range(100, 110):
        win._pos = (x, 200)
        win._apply_position()
    anchors = [c for c in calls["anchor"] if c[1] is True]
    # One transition to top-left anchoring, then margins only.
    assert anchors.count(("L", True)) == 1
    assert anchors.count(("T", True)) == 1
    assert len([m for m in calls["margin"] if m[0] == "L"]) == 10


def test_docking_resets_the_anchor_state(monkeypatch):
    fake, calls = _fake_layer_shell()
    monkeypatch.setattr(hud_app_module, "LayerShell", fake)
    win = _drag_window((100, 200))
    win._apply_position()
    assert win._layer_top_left is True
    win._pos = None
    win._apply_position()
    assert win._layer_top_left is False
    # Next drag re-asserts anchors exactly once more.
    win._pos = (50, 60)
    win._apply_position()
    assert win._layer_top_left is True
    assert calls["anchor"].count(("L", True)) == 2


# ------------------------------------------------- coalesced drag applies
def _dragging_window(monkeypatch, pos=(100, 200)):
    """A window mid-drag, with position writes recorded, never executed."""
    fake, calls = _fake_layer_shell()
    monkeypatch.setattr(hud_app_module, "LayerShell", fake)
    monkeypatch.setattr(hud_app_module.GLib, "idle_add",
                        lambda *a, **k: calls.setdefault("idle", []).append(a) or 1)
    monkeypatch.setattr(hud_app_module, "_save_position",
                        lambda *a: calls.setdefault("saved", []).append(a))
    win = _drag_window(pos)
    win._connector = "test"
    win._dragging = False
    win._pos_flush_queued = False
    win._drag_origin = None
    return win, calls


def test_updates_retarget_without_applying(monkeypatch):
    """Ten motion events: one queued flush, zero compositor commits."""
    win, calls = _dragging_window(monkeypatch)
    win._on_drag_begin(None, 10, 10)
    for dx in range(1, 11):
        win._on_drag_update(None, dx * 5, 0)
    assert win._pos == (100 + 50, 200)
    assert len(calls.get("idle", [])) == 1
    assert calls["margin"] == []
    # The flush lands the latest target, anchors still set only once.
    win._flush_pos()
    left = [m for m in calls["margin"] if m[0] == "L"]
    assert left == [("L", 150)]
    assert calls["anchor"].count(("L", True)) == 1


def test_stale_flush_after_show_never_moves(monkeypatch):
    """A drag ended by a new recording must not move the fresh pill."""
    win, calls = _dragging_window(monkeypatch)
    win._on_drag_begin(None, 10, 10)
    win._on_drag_update(None, 50, 0)
    # begin_show's part: the recording owns the pill now.
    win._dragging = False
    win._drag_origin = None
    assert win._flush_pos() is False
    assert calls["margin"] == []


def test_drag_end_lands_the_final_target(monkeypatch):
    win, calls = _dragging_window(monkeypatch)
    win._on_drag_begin(None, 10, 10)
    win._on_drag_update(None, 50, 30)
    win._on_drag_end(None, 50, 30)
    assert win._dragging is False
    left = [m for m in calls["margin"] if m[0] == "L"]
    top = [m for m in calls["margin"] if m[0] == "T"]
    assert left == [("L", 150)]
    assert top == [("T", 230)]
    assert ("test", 150, 230) in calls["saved"]


def test_dragged_branch_clears_the_bottom_margin(monkeypatch):
    fake, calls = _fake_layer_shell()
    monkeypatch.setattr(hud_app_module, "LayerShell", fake)
    win = _drag_window((100, 200))
    win._apply_position()
    bottoms = [m for m in calls["margin"] if m[0] == "B"]
    assert bottoms == [("B", 0)]


def test_win32_pin_recorded_before_any_window(monkeypatch):
    """A target recorded with no HWND yet still governs the next move."""
    win = hud_app_module.HudWindow.__new__(hud_app_module.HudWindow)
    win._hwnd = None
    win._pin = None
    win._apply_position_win32(300, 400)
    assert win._pin == (300, 400)


def test_relative_motion_tracks_cursor_across_surface_moves(monkeypatch):
    win, calls = _dragging_window(monkeypatch)
    win._relative_pointer = Mock(available=True)
    gesture = Mock()
    gesture.get_current_sequence.return_value = None
    win._on_drag_begin(gesture, 10, 10)
    # First physical movement; the compositor has not moved the pill yet.
    win._on_relative_motion(30, 12)
    win._on_drag_update(gesture, 30, 12)
    win._flush_pos()
    assert win._pos == (130, 212)
    # Another identical movement after the surface follows the pointer:
    # widget-local offset is still 30,12, not cumulative cursor travel.
    win._on_relative_motion(30, 12)
    win._on_drag_update(gesture, 30, 12)
    win._flush_pos()
    assert win._pos == (160, 224)
    # At release, local coordinates return to the original grab point.
    # This must still save a drag, rather than trigger a tap/close action.
    win._on_drag_end(gesture, 0, 0)
    assert calls["saved"] == [("test", 160, 224)]


def test_relative_motion_coalesces_and_preserves_fractional_deltas(monkeypatch):
    win, calls = _dragging_window(monkeypatch)
    win._relative_pointer = Mock(available=True)
    gesture = Mock()
    gesture.get_current_sequence.return_value = None
    win._on_drag_begin(gesture, 10, 10)
    for _ in range(20):
        win._on_relative_motion(0.25, -0.5)
    assert len(calls["idle"]) == 1
    assert win._pos == (105, 190)
    win._flush_pos()
    assert ("L", 105) in calls["margin"]
    win._on_drag_end(gesture, 0, 0)
    win._on_relative_motion(100, 100)
    assert win._pos == (105, 190)


def test_touch_keeps_using_gesture_offsets(monkeypatch):
    win, _ = _dragging_window(monkeypatch)
    win._relative_pointer = Mock(available=True)
    gesture = Mock()  # non-null sequence denotes touch
    win._on_drag_begin(gesture, 10, 10)
    win._on_relative_motion(90, 90)
    win._on_drag_update(gesture, 20, 30)
    assert win._pos == (120, 230)


def test_wayland_motion_uses_accelerated_signed_fixed_deltas():
    module = hud_app_module._load_sibling("wayland_pointer")
    pointer = module.RelativePointer.__new__(module.RelativePointer)
    pointer._on_motion = Mock()
    pointer._motion(None, None, 0, 0, -128, 320, -1000, 1000)
    pointer._on_motion.assert_called_once_with(-0.5, 1.25)


def test_wayland_pointer_close_releases_only_owned_proxies():
    module = hud_app_module._load_sibling("wayland_pointer")
    pointer = module.RelativePointer.__new__(module.RelativePointer)
    pointer._wl = Mock()
    pointer._relative, pointer._manager, pointer._registry = 11, 12, 13
    pointer._pointer = 99  # borrowed from GDK; must never destroy this proxy
    pointer.close()
    pointer.close()
    destroyed = [c.args[0].value for c in pointer._wl.wl_proxy_marshal_flags.call_args_list]
    assert destroyed == [11, 12]
    assert pointer._wl.wl_proxy_destroy.call_args.args[0].value == 13
    assert pointer._wl.wl_proxy_destroy.call_count == 1


# ------------------------------------------------------- taps on the pill
def _tap_window(monkeypatch, sx, sy, stop_button=False, processing=False):
    """A window mid-tap at the given widget-local point."""
    win = _dragging_window(monkeypatch)[0]
    win.stop_button = stop_button
    win.processing = processing
    win.level_file = "/tmp/irrelevant.levels"
    win._drag_origin = (100, 200)
    win._drag_start_xy = (sx, sy)
    win._drag_relative = False
    win._drag_delta = (0.0, 0.0)
    win._dragging = True
    quit_calls = []
    stop_calls = []
    monkeypatch.setattr(win, "quit", lambda: quit_calls.append(True))
    monkeypatch.setattr(win, "_request_stop",
                        lambda: stop_calls.append(True))
    win.cancel_calls = []
    monkeypatch.setattr(win, "_request_cancel",
                        lambda: win.cancel_calls.append(True))
    return win, quit_calls, stop_calls


def test_tapping_the_close_x_dismisses_the_pill(monkeypatch):
    """The X is the top-right corner; a tap there must close the overlay.

    This is the whole point of the affordance: the HUD is a separate process
    the daemon cannot reach, so a tap is the only way to dismiss it without
    a recording to stop.
    """
    import whisper_flow.hud_app as m

    win, quit_calls, stop_calls = _tap_window(monkeypatch, m.WIDTH - 8, 10)

    win._on_drag_end(None, 0, 0)          # no movement: a tap, not a drag

    assert quit_calls == [True]
    assert stop_calls == []


def test_tapping_the_close_x_cancels_the_dictation(monkeypatch):
    """Closing the pill cancels: no stop, which would finish and paste."""
    import whisper_flow.hud_app as m

    for stop_button, processing in ((True, False), (False, False), (False, True)):
        win, quit_calls, stop_calls = _tap_window(
            monkeypatch, m.WIDTH - 8, 10, stop_button=stop_button,
            processing=processing)

        win._on_drag_end(None, 0, 0)

        assert quit_calls == [True]
        assert win.cancel_calls == [True]
        assert stop_calls == []


def test_tapping_the_pill_body_does_nothing(monkeypatch):
    """A short drag must not vanish or stop the pill; only the two do."""
    import whisper_flow.hud_app as m

    win, quit_calls, stop_calls = _tap_window(monkeypatch, m.WIDTH // 2, 10)

    win._on_drag_end(None, 0, 0)

    assert quit_calls == []
    assert stop_calls == []


def test_tapping_the_stop_tab_stops_without_closing(monkeypatch):
    """The hanging tab ends the recording; it must not also dismiss the pill."""
    import whisper_flow.hud_app as m

    probe = _dragging_window(monkeypatch)[0]
    x0, y0, x1, y1 = probe._stop_rect()
    sx, sy = (x0 + x1) // 2, (y0 + y1) // 2
    win, quit_calls, stop_calls = _tap_window(
        monkeypatch, sx, sy, stop_button=True)
    assert 0 < y0 < m.HEIGHT          # the tab really does hang below

    win._on_drag_end(None, 0, 0)

    assert stop_calls == [True]
    assert quit_calls == []


# ------------------------------------------- Windows: follow the screen
def test_a_windows_drag_follows_the_cursor_not_the_moving_pill(monkeypatch):
    """The gesture's offsets are measured inside the pill, which is moving.

    Fed the offsets a moving window really reports - the travel so far,
    minus however far the pill has already been carried - the old code put
    the pill back and forth between its start and the cursor. Following the
    cursor's screen position it lands where the cursor went, every step.
    """
    calls = {}
    monkeypatch.setattr(hud_app_module.sys, "platform", "win32")
    monkeypatch.setattr(hud_app_module, "LayerShell", None)
    monkeypatch.setattr(hud_app_module.GLib, "idle_add",
                        lambda *a, **k: calls.setdefault("idle", []).append(a) or 1)
    win = _drag_window((100, 200))
    win._relative_pointer = None
    win._monitor_scale = lambda monitor=None: 1.5      # 150% display
    cursor = [(1000, 900)]                              # physical pixels
    win._cursor_win32 = lambda: cursor[0]
    win._on_drag_begin(None, 40, 10)

    seen = []
    for step in range(1, 11):
        # The cursor moves 15 physical pixels (10 logical) right per step...
        cursor[0] = (1000 + 15 * step, 900)
        travelled = 10 * step
        # ...while the pill has already been carried most of that way, so
        # the in-pill offset GTK reports is nearly nothing.
        carried = win._pos[0] - 100
        win._on_drag_update(None, travelled - carried, 0)
        seen.append(win._pos)
    assert seen == [(100 + 10 * s, 200) for s in range(1, 11)], seen

    # And a press that never moved the cursor is a tap, whatever the
    # gesture says.
    win._dragging = True
    win._drag_origin = (200, 200)
    win._drag_cursor0 = cursor[0]
    win._drag_start_xy = (40, 10)
    win.stop_button = False
    win._on_drag_end(None, 7, 0)
    assert "saved" not in calls


# ------------------------------------------------------- bottom-centre home
class _Screen:
    """A monitor: 1920x1080 at the origin, at a scale of one."""

    def __init__(self, scale=1.0):
        self._scale = scale

    def get_geometry(self):
        from types import SimpleNamespace
        return SimpleNamespace(x=0, y=0, width=1920, height=1080)

    def get_scale(self):
        return self._scale


def _homed_window(monkeypatch, pos):
    win, calls = _dragging_window(monkeypatch, pos)
    monkeypatch.setattr(hud_app_module, "_forget_position",
                        lambda *a: calls.setdefault("forgot", []).append(a))
    monkeypatch.setattr(hud_app_module, "IS_WINDOWS", False)
    win._monitor = _Screen()
    win.stop_button = False
    win.processing = False
    win.toast_text = None
    return win, calls


def test_the_pill_starts_at_bottom_centre(monkeypatch):
    win, _ = _homed_window(monkeypatch, None)
    x, y = win._default_pos()
    assert x == (1920 - hud_app_module.WIDTH) // 2
    assert y == 1080 - hud_app_module.HEIGHT - hud_app_module.BOTTOM_MARGIN


def test_a_spot_dragged_under_an_older_version_is_let_go():
    """The old file kept a dragged spot for good, which made it the default."""
    import os
    assert os.path.basename(hud_app_module.POSITION_FILE) != "hud-position.json"


def test_a_drag_back_near_bottom_centre_docks_and_forgets(monkeypatch):
    win, calls = _homed_window(monkeypatch, (300, 300))
    home_x, home_y = win._default_pos()
    win._on_drag_begin(None, 10, 10)
    # Ends 20px left of and 10px above home: close enough.
    win._on_drag_update(None, home_x - 20 - 300, home_y - 10 - 300)
    win._on_drag_end(None, home_x - 20 - 300, home_y - 10 - 300)
    assert win._pos is None
    assert win._layer_top_left is False
    assert ("B", True) in calls["anchor"]
    assert calls["forgot"] == [("test",)]
    assert "saved" not in calls


def test_a_drag_elsewhere_is_still_remembered(monkeypatch):
    win, calls = _homed_window(monkeypatch, (300, 300))
    win._on_drag_begin(None, 10, 10)
    win._on_drag_update(None, 100, 0)
    win._on_drag_end(None, 100, 0)
    assert win._pos == (400, 300)
    assert calls["saved"] == [("test", 400, 300)]
    assert "forgot" not in calls


def test_on_windows_bottom_centre_is_above_the_taskbar(monkeypatch):
    """BOTTOM_MARGIN from the screen's edge put the pill on the taskbar."""
    win, _ = _homed_window(monkeypatch, None)
    monkeypatch.setattr(hud_app_module, "IS_WINDOWS", True)
    win._monitor = _Screen(scale=1.5)
    asked = []

    def work_area(x, y):
        asked.append((x, y))
        # Physical pixels: a 72px (48 logical) taskbar along the bottom.
        return ((0, 0, 2880, 1620), (0, 0, 2880, 1548))

    monkeypatch.setattr(hud_app_module, "_work_area_win32", work_area)
    x, y = win._default_pos()
    assert asked == [(1440, 810)]          # the monitor's own centre
    assert x == (1920 - hud_app_module.WIDTH) // 2
    assert y == 1080 - 48 - hud_app_module.HEIGHT - hud_app_module.BOTTOM_MARGIN


def test_a_taskbar_down_the_side_centres_the_pill_in_what_is_left(monkeypatch):
    win, _ = _homed_window(monkeypatch, None)
    monkeypatch.setattr(hud_app_module, "IS_WINDOWS", True)
    monkeypatch.setattr(hud_app_module, "_work_area_win32",
                        lambda x, y: ((0, 0, 1920, 1080), (60, 0, 1920, 1080)))
    x, y = win._default_pos()
    assert x == 60 + (1860 - hud_app_module.WIDTH) // 2
    assert y == 1080 - hud_app_module.HEIGHT - hud_app_module.BOTTOM_MARGIN


def test_a_taskbar_windows_will_not_describe_leaves_the_screen_edge(monkeypatch):
    win, _ = _homed_window(monkeypatch, None)
    monkeypatch.setattr(hud_app_module, "IS_WINDOWS", True)
    monkeypatch.setattr(hud_app_module, "_work_area_win32", lambda x, y: None)
    assert win._default_pos()[1] == (
        1080 - hud_app_module.HEIGHT - hud_app_module.BOTTOM_MARGIN)


def test_forgetting_a_spot_keeps_the_other_screens(monkeypatch, tmp_path):
    import json
    path = tmp_path / "hud-spot.json"
    path.write_text(json.dumps({"DP-1": [1, 2], "HDMI-A-1": [3, 4]}))
    monkeypatch.setattr(hud_app_module, "POSITION_FILE", str(path))
    hud_app_module._forget_position("DP-1")
    assert json.loads(path.read_text()) == {"HDMI-A-1": [3, 4]}
    hud_app_module._forget_position("DP-1")     # nothing there: no error
    assert json.loads(path.read_text()) == {"HDMI-A-1": [3, 4]}

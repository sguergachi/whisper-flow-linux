"""Choosing a Windows screen and placing the pill on it, in real pixels."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whisper_flow import screens_win as W


def _info(name, bounds, scale=1.0, primary=False, taskbar=48):
    left, top, right, bottom = bounds
    return SimpleNamespace(name=name, bounds=bounds, scale=scale,
                           primary=primary,
                           work=(left, top, right,
                                 bottom - round(taskbar * scale)))


LAPTOP = _info("L", (0, 0, 2880, 1800), 1.5, primary=True)
RIGHT = _info("R", (2880, 0, 4800, 1080))
LEFT = _info("F", (-1920, 200, 0, 1280))


def test_the_screen_under_the_point_wins():
    screens = [LAPTOP, RIGHT, LEFT]
    assert W.choose(screens, (100, 100)) is LAPTOP
    assert W.choose(screens, (2880, 5)) is RIGHT
    assert W.choose(screens, (-1, 300)) is LEFT


def test_a_point_on_no_screen_goes_to_the_nearest_not_the_first():
    assert W.choose([LAPTOP, RIGHT], (4900, 2000)) is RIGHT


def test_no_point_is_the_primary_and_no_screens_is_none():
    assert W.choose([RIGHT, LAPTOP]) is LAPTOP
    assert W.choose([]) is None


def test_a_screen_answers_from_windows_every_time(monkeypatch):
    screen = W.Screen(RIGHT)
    monkeypatch.setattr(W, "snapshot", lambda: [LAPTOP, _info(
        "R", (1920, 0, 5760, 2160), 2.0)])
    g = screen.get_geometry()
    assert (g.width, g.height, screen.get_scale()) == (1920, 1080, 2.0)
    assert screen.insets() == (0, 0, 0, 48)
    monkeypatch.setattr(W, "snapshot", lambda: [LAPTOP])
    assert not screen.is_there()
    assert screen.get_scale() == 2.0        # the last it was known to be
    monkeypatch.setattr(W, "snapshot", lambda: [])
    assert screen.is_there()                # Windows mid-change: stay put


@pytest.mark.parametrize("info", [LAPTOP, RIGHT, LEFT])
def test_the_pill_lands_at_the_bottom_centre_of_any_screen(monkeypatch, info):
    pytest.importorskip("cairo")
    pytest.importorskip("gi")
    import whisper_flow.hud_app as H
    monkeypatch.setattr(W, "snapshot", lambda: [LAPTOP, RIGHT, LEFT])
    monkeypatch.setattr(H, "IS_WINDOWS", True)
    win = H.HudWindow.__new__(H.HudWindow)
    win._monitor, win._pos = W.Screen(info), None
    win.stop_button = win.processing = False
    win.toast_text = None
    x, y = win._target_win32()
    left, top, right, bottom = info.work
    width, height = H.WIDTH * info.scale, H.HEIGHT * info.scale
    assert abs((x + width / 2) - (left + right) / 2) <= 2 * info.scale
    assert abs((y + height + H.BOTTOM_MARGIN * info.scale) - bottom) <= 3

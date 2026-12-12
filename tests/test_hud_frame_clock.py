"""The pill animates on GTK's frame clock and rests while parked.

It ran on a 16ms GLib timer: about sixty wakeups a second for the life of the
resident overlay, parked or not, and an animation pinned to 60Hz with eases
written per frame - so on a faster display it would have run faster. The
level reader polled every 20ms with nothing to read in the same way.
"""

from pathlib import Path

import pytest

SOURCE = (Path(__file__).resolve().parents[1]
          / "src/whisper_flow/hud_app.py").read_text(encoding="utf-8")


def _per_frame():
    # Defined at module level in hud_app; exec it alone so this runs with no
    # GTK at all. The function ends at the first line back at column zero.
    lines = SOURCE.split("def _per_frame(", 1)[1].splitlines()
    body = [lines[0]]
    for line in lines[1:]:
        if line and not line[0].isspace():
            break
        body.append(line)
    scope: dict = {}
    exec("def _per_frame(" + "\n".join(body), scope)
    return scope["_per_frame"]


def test_the_animation_is_driven_by_the_frame_clock():
    assert "add_tick_callback(self._on_tick)" in SOURCE
    assert "timeout_add(16" not in SOURCE


@pytest.mark.parametrize("ease", [0.12, 0.22, 0.25, 0.30])
def test_an_ease_covers_the_same_ground_at_any_refresh_rate(ease):
    per_frame = _per_frame()
    # One 60Hz frame is the ease as written.
    assert per_frame(ease, 1 / 60) == pytest.approx(ease)
    # A second of frames leaves the same distance to go at any rate.
    at_60 = (1 - per_frame(ease, 1 / 60)) ** 60
    for hz in (120, 144, 240):
        assert (1 - per_frame(ease, 1 / hz)) ** hz == pytest.approx(at_60)


def test_a_frame_that_raises_does_not_stop_the_animation():
    tick = SOURCE.split("def _on_tick(", 1)[1].split("\n    def ", 1)[0]
    assert "except Exception" in tick
    assert "return GLib.SOURCE_CONTINUE" in tick


def test_a_parked_reader_sleeps_until_a_recording_names_a_file():
    loop = SOURCE.split("def _levels_loop(", 1)[1].split("\n    def ", 1)[0]
    assert "self._level_wake.wait(" in loop
    setter = SOURCE.split("@level_file.setter", 1)[1].split("\n    def _", 1)[0]
    assert "wake.set()" in setter

"""What echo cancelling took out, drawn in dark grey behind the bars."""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

cairo = pytest.importorskip("cairo")
pytest.importorskip("gi")

import whisper_flow.hud_app as H  # noqa: E402

Z = 3


def _render(shown, echo, lift=0.0):
    win = H.HudWindow.__new__(H.HudWindow)
    for key, value in dict(
            _draws=0, _drew=True, alpha=1.0, grow=1.0, _quitting=False,
            toast_text=None, ready_mix=1.0, process_mix=0.0,
            processing=False, shown_risk=0.0, shown_lift=lift, start=0.0,
            hover=0.0, shown=shown, echo_shown=echo, stop_button=False,
            stop_hover=0.0, waiting=False, _chrome=None, _chrome_size=None,
            _blur=None, _style=None).items():
        setattr(win, key, value)
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, H.WIDTH * Z, H.HEIGHT * Z)
    cr = cairo.Context(surface)
    cr.scale(Z, Z)
    win._draw(None, cr, H.WIDTH, H.HEIGHT)
    surface.flush()
    return surface


def _grey_pixels(surface):
    """Pixels in the cancelled grey, within the waveform's slot."""
    want = [round(c * 255) for c in H.CANCELLED_RGB]
    data = bytes(surface.get_data())
    stride = surface.get_stride()
    count = 0
    for y in range(0, H.HEIGHT * Z):
        for x in range(int(H.WAVE_L * Z), int(H.WAVE_R * Z)):
            b, g, r, a = data[y * stride + 4 * x: y * stride + 4 * x + 4]
            if a > 250 and all(abs(c - w) <= 6 for c, w in zip((r, g, b), want)):
                count += 1
    return count


VOICE = [0.2 + 0.4 * (i % 3) / 2 for i in range(H.BARS)]


def test_nothing_cancelled_draws_no_grey():
    assert _grey_pixels(_render(VOICE, VOICE)) == 0
    assert _grey_pixels(_render(VOICE, [0.0] * H.BARS)) == 0


def test_what_was_cancelled_shows_behind_the_bars():
    louder = [min(1.0, v + 0.4) for v in VOICE]
    assert _grey_pixels(_render(VOICE, louder)) > 200


def test_the_grey_stays_clear_of_the_voice_in_front():
    """The bars are partly see-through: grey under them muddied the voice.
    Down the middle of a bar - its own height - there is no grey."""
    louder = [1.0] * H.BARS
    surface = _render([0.5] * H.BARS, louder)
    want = [round(c * 255) for c in H.CANCELLED_RGB]
    data = bytes(surface.get_data())
    stride = surface.get_stride()
    step = (H.WAVE_R - H.WAVE_L - H.BAR_W) / float(H.BARS - 1)
    x = int((H.WAVE_L + H.BAR_W / 2 + 3 * step) * Z)
    y = int(H.HEIGHT / 2 * Z)
    b, g, r, _ = data[y * stride + 4 * x: y * stride + 4 * x + 4]
    assert not all(abs(c - w) <= 6 for c, w in zip((r, g, b), want))


def test_the_levels_before_cancelling_are_read_as_they_arrive(tmp_path):
    level = tmp_path / "rec.levels"
    echo = Path(str(level) + H.ECHO_SUFFIX)
    echo.write_bytes(struct.pack("<3i", 100, 200, 300))
    win = H.HudWindow.__new__(H.HudWindow)
    win.echo_pos = 0
    assert win._read_echo(str(level)) == (100, 200, 300)
    assert win._read_echo(str(level)) == ()
    with open(echo, "ab") as handle:
        handle.write(struct.pack("<i", 400))
    assert win._read_echo(str(level)) == (400,)
    # No canceller running: no file, nothing to draw.
    win.echo_pos = 0
    assert win._read_echo(str(tmp_path / "other.levels")) == ()


def test_the_suffix_is_the_one_the_recorder_and_daemon_use():
    from whisper_flow import audio, hud
    assert H.ECHO_SUFFIX == audio.ECHO_SUFFIX == hud.ECHO_SUFFIX

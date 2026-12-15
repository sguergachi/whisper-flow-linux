"""The waveform glides at a steady pace, whatever rhythm its levels arrive in.

The recorder writes a level every 30ms, but the pill's reader gets them in
clumps - none, one, two, a dozen after a hiccup - and each one used to shift
the whole row a slot at once. hud_anim.Scroll buffers them and lets them out
on the display's frame clock, so these run with no GTK at all.
"""

import random

import pytest

from whisper_flow import hud_anim
from whisper_flow.hud_anim import Scroll

FRAME = 1 / 60
SAMPLE = hud_anim.SCROLL_SAMPLE_S


def _run(arrivals, seconds, hz=60, bars=26):
    """Drive a Scroll for `seconds` of display frames. `arrivals(t)` is how
    many levels have reached the reader by time t. Returns, per frame, where
    each bar stands (by the index of the level it carries)."""
    scroll = Scroll(bars)
    given = 0
    frames = []
    t = 0.0
    while t < seconds:
        due = arrivals(t)
        if due > given:
            scroll.push([0.5] * (due - given))
            given = due
        scroll.advance(1 / hz)
        frames.append({index: slot for index, (slot, *_)
                       in zip(scroll._row_index, scroll.placed())
                       if index >= 0})
        t += 1 / hz
    return scroll, frames


def _steps(frames):
    """How far each bar moved from one frame to the next, in slots."""
    moves = []
    for before, after in zip(frames, frames[1:]):
        for index, slot in after.items():
            if index in before:
                moves.append(before[index] - slot)
    return moves


def _clumped(seed=7):
    """Levels made every 30ms, seen by a reader that wakes every ~31ms
    (Windows' timer) and now and then late: how many it has seen by t."""
    rng = random.Random(seed)
    seen = [0, 0.0]

    def arrivals(t):
        if t >= seen[1]:
            seen[0] = int(t / SAMPLE)
            seen[1] = t + 0.031 + (0.06 if rng.random() < 0.05 else 0.0)
        return seen[0]
    return arrivals


def test_bars_glide_by_a_steady_amount_every_frame_under_clumped_arrival():
    _, frames = _run(_clumped(), 6.0)
    moves = _steps(frames[60:])          # once it has settled in
    steady = FRAME / SAMPLE              # a slot per 30ms, at 60Hz
    assert moves, "nothing moved"
    assert max(moves) <= steady * 1.8
    assert min(moves) >= 0.0, "a bar went backwards"
    # Nearly every frame moves close to the steady amount: no jerks.
    near = [m for m in moves if abs(m - steady) < steady * 0.5]
    assert len(near) / len(moves) > 0.9


def test_the_old_way_would_have_jerked():
    """The same clumps, a slot per level as they land: the comparison that
    makes the test above mean something. A clump of two shifts every bar
    two slots in one frame, and many frames move nothing at all."""
    arrivals = _clumped()
    seen = [arrivals(f * FRAME) for f in range(360)]
    moves = [b - a for a, b in zip(seen, seen[1:])]
    assert max(moves) >= 2 and moves.count(0) > len(moves) / 3


def test_positions_are_continuous_across_a_shift():
    scroll = Scroll(4)
    scroll.push([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    where = {}
    for _ in range(200):
        scroll.advance(FRAME)
        for index, (slot, *_) in zip(scroll._row_index, scroll.placed()):
            if index < 0:
                continue                    # the blank row it starts with
            if index in where:
                # Never more than the fastest catch-up pace in one frame.
                assert (where[index] - slot
                        <= FRAME / SAMPLE * hud_anim.SCROLL_MAX_RATE + 1e-9), (
                    "a bar jumped")
            where[index] = slot


def test_nothing_moves_before_the_first_level():
    scroll = Scroll(4)
    for _ in range(60):
        scroll.advance(FRAME)
    assert scroll.phase == 0.0 and scroll.filled == 0
    scroll.push([0.5])
    scroll.advance(FRAME)
    assert scroll.phase > 0.0


def test_running_dry_never_stops_the_row():
    """"It shouldn't ever stop": a level that is late does not hold the row
    up. Every frame moves, the gap comes in as bars falling away, and the
    pace is never below the slowest it eases to."""
    _, frames = _run(lambda t: int(t / SAMPLE) if not 1.0 <= t < 1.8
                     else int(1.0 / SAMPLE), 3.0)
    moves = _steps(frames[30:])
    slowest = FRAME / SAMPLE * hud_anim.SCROLL_MIN_RATE
    assert min(moves) >= slowest * 0.99, "the row stopped"


def test_a_placeholder_falls_away_and_its_level_replaces_it():
    scroll = Scroll(16)
    scroll.push([0.8])
    for _ in range(6):                      # 100ms: three slots of no data
        scroll.advance(FRAME)
    held = dict(zip(scroll._row_index, scroll.row))
    assert held[1][2] == pytest.approx(0.8 * hud_anim.SCROLL_FILL_DECAY)
    assert held[2][2] < held[1][2]
    scroll.push([0.3, 0.9])                 # frames 1 and 2, late
    for _ in range(15):
        scroll.advance(FRAME)
    by_index = {i: bar[0] for i, bar in zip(scroll._row_index, scroll.row)}
    assert by_index[1] == pytest.approx(0.3, abs=1e-2)
    assert by_index[2] == pytest.approx(0.9, abs=1e-2)


def test_a_late_level_grows_into_place_rather_than_popping():
    scroll = Scroll(8)
    scroll.push([0.0])
    for _ in range(6):
        scroll.advance(FRAME)
    late = scroll._next - 1                 # the newest placeholder
    scroll.push([0.0] * (late - 1) + [1.0])
    scroll.advance(FRAME)
    by_index = {i: bar[0] for i, bar in zip(scroll._row_index, scroll.row)}
    assert 0.0 < by_index[late] < 1.0


def test_audio_lost_in_a_stall_does_not_leave_the_row_behind():
    """The capture dropped a second while it was held up: the frames that
    follow are what is being said now and come in at the right edge, not a
    second's worth of slots back - or, past the row's length, nowhere."""
    scroll = Scroll(26)
    scroll.push([0.1] * 10)
    for _ in range(90):                     # 1.5s, the recorder silent
        scroll.advance(FRAME)
    scroll.push([0.9] * 3)                  # frames 10-12 by the file
    for _ in range(3):
        scroll.advance(FRAME)
    tall = [slot for slot, level, _, _ in scroll.placed() if level > 0.5]
    assert tall, "the new levels never came on screen"
    assert min(tall) > 26 - 4 - hud_anim.SCROLL_RESYNC_SLOTS


def test_a_stall_that_loses_nothing_puts_each_level_on_its_own_bar():
    scroll = Scroll(26)
    scroll.push([0.1] * 4)
    for _ in range(18):                     # 300ms held up
        scroll.advance(FRAME)
    shown = scroll._next
    scroll.push([0.1 + 0.02 * i for i in range(shown - 4 + 2)])
    for _ in range(20):                     # long enough to grow into place
        scroll.advance(FRAME)
    for i, bar in zip(scroll._row_index, scroll.row):
        if 4 <= i < shown:
            assert bar[0] == pytest.approx(0.1 + 0.02 * (i - 4), abs=2e-3)


def test_a_backlog_is_dropped_not_raced_through():
    scroll = Scroll(4)
    scroll.push([0.5] * 50)
    assert len(scroll.pending) <= hud_anim.SCROLL_MAX_DEPTH
    for _ in range(3):
        scroll.advance(FRAME)
    assert scroll.rate <= hud_anim.SCROLL_MAX_RATE


def test_a_shadow_lands_behind_its_own_bar_even_read_late():
    scroll = Scroll(6)
    scroll.push([0.1, 0.2, 0.3])
    scroll.push(echoes=[0.4])               # level 0's shadow, a poll late
    for _ in range(8):
        scroll.advance(FRAME)
    scroll.push(echoes=[0.5, 0.6])          # 1 and 2: those bars are in now
    by_index = {index: (level, shadow) for index, (_, level, shadow, _)
                in zip(scroll._row_index, scroll.placed())}
    assert by_index[0] == (pytest.approx(0.1), pytest.approx(0.4))
    assert by_index[1] == (pytest.approx(0.2), pytest.approx(0.5))
    assert by_index[2] == (pytest.approx(0.3), pytest.approx(0.6))


def test_the_ends_fade_and_the_middle_does_not():
    scroll = Scroll(6)
    scroll.push([0.5] * 8)
    for _ in range(4):
        scroll.advance(FRAME / 2)
    placed = scroll.placed()
    assert 0.0 < placed[0][3] < 1.0 and 0.0 < placed[-1][3] < 1.0
    assert all(p[3] == 1.0 for p in placed[1:-1])
    # The two ends always add up to one bar's worth: the row neither swells
    # nor thins as it moves.
    assert placed[0][3] + placed[-1][3] == pytest.approx(1.0)


def test_processing_takes_over_from_where_the_bars_stand():
    scroll = Scroll(4)
    scroll.push([0.1, 0.2, 0.3, 0.4, 0.5])
    for _ in range(12):
        scroll.advance(FRAME)
    levels, shift = scroll.levels()
    assert len(levels) == 4
    assert -0.5 <= shift <= 0.5
    on_screen = {round(slot, 6): level for slot, level, _, _
                 in scroll.placed()}
    for i, level in enumerate(levels):
        assert on_screen[round(i + shift, 6)] == level


@pytest.mark.parametrize("hz", [60, 144])
def test_the_pace_follows_the_recorder_not_the_display(hz):
    scroll, _ = _run(lambda t: int(t / SAMPLE), 5.0, hz=hz)
    # Five seconds of levels, all but a few in hand let out.
    shown = max(scroll._row_index)
    assert shown >= int(5.0 / SAMPLE) - hud_anim.SCROLL_DEPTH - 2
    # Nor ahead of it, filling in for levels that were on their way.
    assert shown <= int(5.0 / SAMPLE) + 1
    assert scroll.filled <= 2

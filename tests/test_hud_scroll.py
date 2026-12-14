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


def test_running_dry_rests_rather_than_jumping():
    scroll = Scroll(4)
    scroll.push([0.5])
    for _ in range(120):
        scroll.advance(FRAME)
    assert scroll.phase == 1.0
    newest = scroll.placed()[-1]
    assert newest[0] == pytest.approx(3.0)        # rests in the last slot
    assert newest[3] == pytest.approx(1.0)        # fully grown in
    scroll.push([0.7])
    scroll.advance(FRAME)
    assert scroll.placed()[-2][0] == pytest.approx(3.0, abs=0.6)


def test_a_backlog_is_dropped_not_raced_through():
    scroll = Scroll(4)
    scroll.push([0.5] * 50)
    assert len(scroll.pending) <= hud_anim.SCROLL_MAX_DEPTH
    for _ in range(3):
        scroll.advance(FRAME)
    assert scroll.rate <= hud_anim.SCROLL_MAX_RATE


def test_a_shadow_lands_behind_its_own_bar_even_read_late():
    scroll = Scroll(4)
    scroll.push([0.1, 0.2, 0.3])
    scroll.push(echoes=[0.4])               # level 0's shadow, a poll late
    for _ in range(40):
        scroll.advance(FRAME)
    scroll.push(echoes=[0.5, 0.6])          # 1 and 2: those bars are in now
    by_level = {round(level, 1): shadow for _, level, shadow, _
                in scroll.placed()}
    assert by_level[0.1] == pytest.approx(0.4)
    assert by_level[0.2] == pytest.approx(0.5)
    assert by_level[0.3] == pytest.approx(0.6)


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

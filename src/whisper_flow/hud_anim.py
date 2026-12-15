"""The processing animation's arithmetic, kept out of the overlay.

The overlay is a GTK 4 layer-shell surface: importing hud_app needs gi, GTK 4
and - off Windows - gtk4-layer-shell, so nothing inside it can be exercised
on a machine that has no desktop. That is most machines this is developed and
tested on, and it is why the pill's behaviour has historically been checked by
reading its source rather than by running it.

Numbers need none of that. What the bars do while a transcript is being worked
out is arithmetic over elapsed time, so it lives here, where a test can call it.
The live hearing score that tints the waveform is the same kind of pure
number work: the HUD only has RMS levels, not the full audio pipeline.

Loaded by hud_app through _load_sibling, for the same reason blur_win and
wayland_blur are: importing it through the package would pull in the daemon,
and with it pystray's GTK 3, which cannot share a process with GTK 4.
"""

import math

# One sweep of the bump along the pill, per second.
SWEEP_HZ = 0.75
# Width of the bump, as a fraction of the pill. Wide enough to read as one
# moving thing rather than a single bar flicking on and off.
WIDTH = 0.16
PEAK = 0.80
# A slow swell under the bump. Without it the bars away from the bump sit at
# zero, and a row of flat bars reads as a stalled overlay rather than a
# working one.
FLOOR = 0.14
# Turns per second of the spinner, and how much of the ring is lit.
SPIN_HZ = 0.9
ARC = 1.9

# --- Live hearing tint ------------------------------------------------------
# Built from the same RMS stream that drives the bars: how well the
# microphone is hearing the speaker, as a colour. Aligns with denoise's
# LOW_SNR_DB (~11) so yellow/red on the HUD matches when the café rescue path
# is likely to engage.
RMS_HISTORY = 80          # 2.4s at one level per 30ms frame
# The room's floor: the quiet end of the window. Low enough that the gaps
# between words reach it even when the window is mostly speech.
FLOOR_PERCENTILE = 10
# Absolute room floors (int16 RMS). Above these the room itself is hostile.
NOISY_ROOM_RMS = 450.0
LOUD_ROOM_RMS = 1200.0
# SNR bands (dB): the voiced frames over the quiet floor.
SNR_GOOD_DB = 16.0
SNR_BAD_DB = 9.0
# What counts as someone speaking: frames this far over the room's floor,
# for about a syllable's worth of them. A breath or one key click is a frame
# or two; a word is several. Without this, two seconds of not talking in a
# quiet room scored as the worst SNR there is, and the pill went red for
# the speaker's silence.
VOICE_OVER_FLOOR = 2.5
VOICE_MIN_RMS = 45.0
VOICE_MIN_FRAMES = 5
# How loud a voice arrives, in frame RMS. A headset in front of the
# speaker puts speech at about 150-350 on Windows (a USB headset over
# WASAPI, measured in issue #26) and higher on most desk mics; the
# microphone across the room - the webcam picked instead of the headset -
# delivers a fraction of that, over a quiet floor that keeps the SNR
# looking fine. Captures whisper came back blank on peaked at 40-170.
FAINT_GOOD_RMS = 160.0
FAINT_BAD_RMS = 70.0
# With Boost voice on, a whisper is what the pill is there to see, and a
# whisper is under VOICE_MIN_RMS: real ones measured 22-40 RMS over a room of
# 9-16, so the pill never once counted one as a voice and never went green
# for it. Boost listens down to this much over the room instead, by the
# median of those frames, so a key click among a few syllables is not taken
# for how loud the voice is. A whisper is close to its room, so in a quiet
# one - under QUIET_ROOM_RMS, the microphone's own steady hiss rather than
# voices or music - the boost's words are judged risky only at a lower SNR.
WHISPER_OVER_FLOOR = 1.8
WHISPER_MIN_RMS = 12.0
QUIET_ROOM_RMS = 40.0
BOOST_SNR_GOOD_DB = 12.0
BOOST_SNR_BAD_DB = 5.0
# Risk score 0..1: white → yellow → red.
RISK_YELLOW_AT = 0.40
RISK_RED_AT = 0.78
# The settings window's own inks, so a warning on the pill is the same
# warning colour as one in the window.
GOOD_RGB = (0.980, 0.980, 0.980)  # #fafafa, primary text (recording, clean)
WARN_RGB = (0.984, 0.749, 0.141)  # #fbbf24 — elevated noise / soft voice
BAD_RGB = (0.973, 0.443, 0.443)   # #f87171 — poor transcription likely
# Boost voice lifting a quiet voice: the settings' running green. Not a
# warning - the boost is there for exactly this voice - so it is never
# yellow or red; those are kept for when the words may come back wrong.
BOOST_RGB = (0.290, 0.871, 0.502)  # #4ade80


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _band(value: float, good: float, bad: float) -> float:
    """0 at ``good`` or better, 1 at ``bad`` or worse, linear between."""
    if good == bad:
        return 0.0 if value >= good else 1.0
    t = (good - value) / (good - bad)
    return float(min(1.0, max(0.0, t)))


def noise_risk(rms_history: list[float] | tuple[float, ...],
               boost: bool = False) -> float | None:
    """0..1 risk that the microphone is not hearing the speaker well.

    `boost`: Boost voice is on, and levels a quiet voice before Whisper
    hears it - so a faint voice is not a risk, it is the boost at work
    (see boost_lift), and only the rest of what is below counts.

    None means "nothing to judge": the speaker is quiet and the room is
    calm, so the pill keeps whatever colour the last words earned rather
    than reading a pause as a problem. Four things raise it:

    * a voice that arrives faint - the wrong or a distant microphone;
    * a voice barely over the room (low SNR);
    * a loud room, or a flat bed of noise such as music;
    * a microphone handing back exact digital silence for the whole
      window - muted, or a dead device - which no speaker can fix by
      talking louder.

    Needs a few samples before it says anything, so the pill does not
    flash on open.
    """
    return hearing(rms_history, boost)[0]


def boost_lift(rms_history: list[float] | tuple[float, ...]) -> float | None:
    """0..1 how much Boost voice is lifting the speaker: how faint the voice
    arrives, over the same band that would otherwise have read as a risk.
    None while there is no voice to judge."""
    return hearing(rms_history, True)[1]


# The bars' scale: an adaptive peak, so quiet speech still reads.
PEAK_DECAY = 0.95
PEAK_FLOOR = 150.0   # below this the gain stops opening up, or idle noise dances
# With Boost voice the scale lets go of a loud moment faster - the key's click
# as the pill opens pinned it for a second over the whisper that followed -
# and has no floor, the room being taken off below it (bar_level).
BOOST_PEAK_DECAY = 0.90
LEVEL_GAMMA = 0.65   # loudness is perceptual; linear RMS leaves speech near flat

# With Boost voice on, the bars show what stands above the room rather than
# the room itself: a whisper of 25-40 RMS over a room of 16 was drawn at 0.4
# of full height under a peak floored at 150, the room at 0.2, and nothing
# about the pill said the boost could hear it. Everything up to this much of
# the room's floor is drawn as nothing ...
BOOST_ROOM_CUT = 1.3
# ... and the scale above that is never narrower than this, nor than this
# many times the floor: a room that wavers must not fill the bars.
BOOST_MIN_SPAN = 16.0
BOOST_SPAN_OF_FLOOR = 1.5


def room_floor(rms_history) -> float:
    """The quiet end of the recent levels: what the room alone gives."""
    values = [float(v) for v in rms_history if v >= 0]
    return _percentile(values, FLOOR_PERCENTILE) if len(values) >= 4 else 0.0


def bar_level(value: float, peak: float, floor: float, boost: bool,
              gamma: float) -> float:
    """A bar's height, 0..1, for one level against the adaptive peak.

    Without the boost, the level against the peak. With it, the part of the
    level above the room against the part of the peak above it: the room
    sits flat and a whisper reaches most of the way up, which is the boost
    saying it hears you.
    """
    if not boost:
        return min(1.0, (max(0.0, value) / max(peak, 1e-6)) ** gamma)
    base = floor * BOOST_ROOM_CUT
    span = max(peak - base, BOOST_MIN_SPAN, floor * BOOST_SPAN_OF_FLOOR)
    above = value - base
    if above <= 0.0:
        return 0.0
    return min(1.0, (above / span) ** gamma)


def hearing(rms_history, boost: bool = False):
    """(risk, lift): noise_risk and boost_lift from one pass. Either is None
    when there is nothing to judge. Without boost the lift is always 0."""
    if len(rms_history) < 4:
        return 0.0, 0.0
    values = [float(v) for v in rms_history if v >= 0]
    if len(values) < 4:
        return 0.0, 0.0

    # A full window of exact zeros is no microphone at all. A cold WASAPI
    # open hands back ~0.5s of zeros, so only the whole window counts.
    if len(values) >= RMS_HISTORY and max(values) <= 0.0:
        return 1.0, 0.0

    floor = _percentile(values, FLOOR_PERCENTILE)
    # p90 of all samples: continuous café bed raises floor and peak together.
    p90 = _percentile(values, 90)

    # Absolute room energy: high floor even with "ok" ratio is still hard.
    room_risk = _band(-floor, -NOISY_ROOM_RMS, -LOUD_ROOM_RMS)

    # Flat loud signal (music bed) — peak barely above floor.
    flatness = 0.0
    if p90 > NOISY_ROOM_RMS and floor > 1:
        ratio = p90 / floor
        if ratio < 1.8:
            flatness = min(1.0, (1.8 - ratio) / 0.8)

    # The room is judged by its quiet moments, and in the first second there
    # may not have been one: someone who starts talking as the pill opens
    # fills the window with voice, and that is not a loud room.
    settled = len(values) >= RMS_HISTORY // 2
    room = max(room_risk * 0.85, flatness * 0.9) if settled else 0.0

    if boost:
        gate = max(floor * WHISPER_OVER_FLOOR, WHISPER_MIN_RMS)
    else:
        gate = max(floor * VOICE_OVER_FLOOR, VOICE_MIN_RMS)
    voiced = [v for v in values if v > gate]
    if len(voiced) < VOICE_MIN_FRAMES:
        return (room if room > 0.0 else None), None

    # How loud the words themselves are: the upper quartile of the voiced
    # frames - a syllable's body, not one click's spike. With the boost, the
    # median: a whisper gives few frames, and a click is a larger share.
    voice = _percentile(voiced, 50 if boost else 75)

    # SNR of those words over the room. Not of the last half-second: just
    # after a sentence that is silence, and silence over silence is 0 dB.
    # And not before there is a pause to measure the room by: speaking the
    # moment the pill opens fills the window with voice, the "floor" is a
    # vowel, and clean speech used to score as drowned.
    snr_risk = 0.0
    if settled:
        if floor <= 1e-3:
            snr_db = 40.0
        else:
            snr_db = 20.0 * math.log10(max(voice, 1e-3) / floor)
        if boost and floor < QUIET_ROOM_RMS:
            snr_risk = _band(snr_db, BOOST_SNR_GOOD_DB, BOOST_SNR_BAD_DB)
        else:
            snr_risk = _band(snr_db, SNR_GOOD_DB, SNR_BAD_DB)

    # In dB, so the band is even to the ear.
    faint_risk = _band(20.0 * math.log10(max(voice, 1.0)),
                       20.0 * math.log10(FAINT_GOOD_RMS),
                       20.0 * math.log10(FAINT_BAD_RMS))

    if boost:
        return float(min(1.0, max(0.0, max(snr_risk, room)))), faint_risk
    risk = max(snr_risk, faint_risk, room)
    return float(min(1.0, max(0.0, risk))), 0.0


def risk_rgb(risk: float) -> tuple[float, float, float]:
    """Lerp good → yellow → red for a 0..1 risk score."""
    r = float(min(1.0, max(0.0, risk)))
    if r <= RISK_YELLOW_AT:
        t = r / RISK_YELLOW_AT if RISK_YELLOW_AT > 0 else 0.0
        return _lerp_rgb(GOOD_RGB, WARN_RGB, t)
    t = (r - RISK_YELLOW_AT) / max(1e-6, RISK_RED_AT - RISK_YELLOW_AT)
    t = min(1.0, t)
    return _lerp_rgb(WARN_RGB, BAD_RGB, t)


def hearing_rgb(risk: float, lift: float = 0.0) -> tuple[float, float, float]:
    """The pill's colour: green as far as the boost is lifting the voice,
    then yellow and red as the risk of a wrong transcript rises.

    Risk wins: a lifted voice in a room too loud to hear it over is a
    warning, and the green would hide it.
    """
    r = float(min(1.0, max(0.0, risk)))
    base = _lerp_rgb(GOOD_RGB, BOOST_RGB, lift)
    if r <= RISK_YELLOW_AT:
        t = r / RISK_YELLOW_AT if RISK_YELLOW_AT > 0 else 0.0
        return _lerp_rgb(base, WARN_RGB, t)
    return risk_rgb(r)


def _lerp_rgb(a, b, t: float) -> tuple[float, float, float]:
    t = min(1.0, max(0.0, t))
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def sweep(elapsed: float, bars: int) -> list[float]:
    """Bar heights at `elapsed` seconds into processing, each 0..1.

    A gaussian bump crossing the pill and coming round again, over a swell.
    It is driven by the clock and by nothing else, because there is nothing
    else to drive it with: whisper.cpp reports no progress, it simply answers
    when it is done. So this says "still working", which is true, rather than
    miming a percentage that would have to be invented.
    """
    if bars <= 0:
        return []
    if bars == 1:
        return [min(1.0, FLOOR + PEAK)]

    span = 1.0 + 2.0 * WIDTH
    centre = -WIDTH + (elapsed * SWEEP_HZ % 1.0) * span
    levels = []
    for index in range(bars):
        position = index / float(bars - 1)
        # Wrapped, so the bump re-enters at the left as it leaves at the
        # right. Measured straight, the pill empties out for a moment at the
        # end of every pass and the animation reads as having stopped -
        # which is the one thing it exists not to say.
        offset = position - centre
        distance = min(abs(offset), abs(offset - span), abs(offset + span))
        swell = 0.5 + 0.5 * math.sin(elapsed * 2.2 + position * 3.0)
        levels.append(min(1.0, FLOOR * swell
                          + PEAK * math.exp(-(distance / WIDTH) ** 2)))
    return levels


def spinner_angle(elapsed: float) -> float:
    """Where the lit arc starts, in radians, at `elapsed` seconds."""
    return elapsed * SPIN_HZ * 2.0 * math.pi


# --- The pill's own motion --------------------------------------------------
# Its size moves on a spring, not on a curve from a clock. A curve knows
# where it started and when; interrupted - a press while the pill is still
# leaving - it can only restart, and the pill blinks. A spring knows only
# where it is and how fast it is going, so a new target bends the motion
# already under way. Critically damped: it settles as fast as a spring can
# without passing its target, because a bounce on a pill that answers a key
# press is a toy, and passing full size would also clip it against the edge
# of its own window.
GROW_OMEGA = 26.0        # rad/s: about 95% of the way in 180ms
SHRINK_OMEGA = 34.0      # leaving is quicker than arriving
SPRING_STEP_S = 1 / 240  # sub-step, so a slow frame cannot destabilise it


def spring_step(position: float, velocity: float, target: float,
                omega: float, dt: float) -> tuple[float, float]:
    """Advance a critically damped spring by `dt` seconds.

    Semi-implicit Euler in sub-steps of at most SPRING_STEP_S: stable for
    any frame length, and close enough to the closed form that the motion
    does not depend on the display's refresh rate.
    """
    remaining = max(0.0, float(dt))
    while remaining > 1e-9:
        step = min(SPRING_STEP_S, remaining)
        accel = omega * omega * (target - position) - 2.0 * omega * velocity
        velocity += accel * step
        position += velocity * step
        remaining -= step
    return position, velocity


def fade_in_alpha(start: float, t: float) -> float:
    """Opacity `t` of the way into a fade-in that began at `start`.

    Ease-out (quadratic), from wherever it was: a pill caught halfway out
    comes back from halfway, not from nothing.
    """
    t = min(1.0, max(0.0, t))
    return start + (1.0 - start) * (1.0 - (1.0 - t) ** 2)


def fade_out_alpha(start: float, t: float) -> float:
    """Opacity `t` of the way into a fade-out that began at `start`.

    Ease-in (quadratic): it starts leaving gently, then is gone.
    """
    t = min(1.0, max(0.0, t))
    return start * (1.0 - t * t)


# --- The waveform's scroll ----------------------------------------------------
# The recorder writes one level per 30ms frame, but they do not reach the pill
# one every 30ms: the reader polls, Windows' timer rounds a 20ms wait up to
# 31ms, and the capture delivers in packets, so they land in clumps of none,
# one or two - and after a hiccup, a dozen. Each one used to shift the whole
# row a slot at once, so the waveform moved in jerks at whatever rhythm the
# clumps had. Now the levels go into a small buffer and come out at a steady
# pace, and the row glides between slots on the display's own frame clock:
# a bar is always somewhere between two slots, never jumping from one to the
# next.
#
# And it never stops. When the buffer ran dry the row used to rest until the
# next level came, and a recorder held up by a live transcription pass - or a
# reader held up by anything - froze the waveform mid-sentence, then started
# it again: "it shouldn't ever stop, the waveform should be on a continuous
# time." Time goes on whether or not its level has arrived, so the row does
# too: a slot whose level is late comes in as a placeholder, the last bar
# falling away, and the level takes its place when it lands.
SCROLL_SAMPLE_S = 0.03     # one bar per recorder frame
SCROLL_DEPTH = 3.0         # levels kept in hand against the clumping (90ms)
SCROLL_GAIN = 0.35         # how hard the pace leans on how many are in hand
SCROLL_MIN_RATE = 0.8      # running low: ease off a little, never stop
SCROLL_MAX_RATE = 1.6      # behind: catch up, but as a quicker glide, not a lurch
SCROLL_RATE_EASE_S = 0.12  # the pace itself changes smoothly, never in a step
# More than this in hand is a stall's backlog: the oldest are dropped rather
# than raced through, which would read as the waveform lurching forward.
SCROLL_MAX_DEPTH = 10
# A placeholder is the bar before it, this much smaller: a voice cut off
# falls away to nothing over a tenth of a second rather than holding flat.
SCROLL_FILL_DECAY = 0.6
# Levels that land this many slots behind the row have not been held up but
# lost (the capture dropped audio while it was stalled), and the frames still
# coming would always be that far behind: they are taken as the newest again.
SCROLL_RESYNC_SLOTS = 4
# A late level grows to its height over this long, not in one frame.
SCROLL_PATCH_EASE_S = 0.05


def _smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


class Scroll:
    """The waveform as it slides left, one bar per recorder frame.

    `push` is called by the reader thread and `advance` and `placed` by the
    render loop, both under the caller's lock. `row` holds bars + 1 entries,
    oldest first: the first is leaving on the left while the last comes in on
    the right, and `phase` is how far through that one step the row is.
    Each entry is [height drawn, shadow, height it is growing to] and carries
    the index of the recorder frame it stands for, so the echo-cancelling
    shadow written for that frame lands behind it even when read a poll
    later, and a level that arrives after its slot came in as a placeholder
    replaces the placeholder.
    """

    def __init__(self, bars: int):
        self.bars = max(1, int(bars))
        self.row = [[0.0, 0.0, 0.0] for _ in range(self.bars + 1)]
        self.phase = 0.0
        self.rate = 1.0
        self.pending: list = []        # [index, level] waiting their turn
        self.echo: dict = {}           # index -> shadow, until its bar is in
        self.filled = 0                # placeholders shown, for the log
        self._levels = 0               # file position of the next level
        self._echoes = 0
        self._offset = 0               # file position -> frame index
        self._next = 0                 # frame index the next bar stands for
        self._row_index = [-1] * (self.bars + 1)

    def push(self, levels=(), echoes=()) -> None:
        levels = [float(value) for value in levels]
        if levels:
            newest = self._levels + self._offset + len(levels) - 1
            if newest < self._next - SCROLL_RESYNC_SLOTS:
                # Lost, not late: what comes now is what is being said now.
                self._offset += self._next - newest
        for value in levels:
            index = self._levels + self._offset
            self._levels += 1
            if index < self._next:
                self._patch(index, value, 0)
            else:
                self.pending.append([index, value])
        for value in echoes:
            self._place_echo(self._echoes + self._offset, float(value))
            self._echoes += 1
        if len(self.pending) > SCROLL_MAX_DEPTH:
            del self.pending[:len(self.pending) - int(SCROLL_DEPTH)]

    def _patch(self, index: int, value: float, field: int) -> bool:
        """Put a value on the bar on screen for frame `index`, if there is
        one: a level grows to its height, a shadow is set."""
        for slot, at in enumerate(self._row_index):
            if at == index:
                self.row[slot][2 if field == 0 else 1] = value
                return True
        return False

    def _place_echo(self, index: int, value: float) -> None:
        # Its bar may already be on screen: the shadow is written after the
        # level, so a poll can fall between the two.
        if not self._patch(index, value, 1) and index >= self._next:
            self.echo[index] = value

    def advance(self, dt: float) -> None:
        """Move the row on by `dt` seconds of display time."""
        dt = min(max(float(dt), 0.0), 0.25)
        grow = 1.0 - math.exp(-dt / SCROLL_PATCH_EASE_S)
        for bar in self.row:
            bar[0] += (bar[2] - bar[0]) * grow
        if not self.pending and self._levels == 0:
            # Nothing has come yet: there is no time to keep until the
            # recorder starts, and the first level comes in at the edge.
            return
        want = 1.0 + SCROLL_GAIN * (len(self.pending) - SCROLL_DEPTH)
        want = min(SCROLL_MAX_RATE, max(SCROLL_MIN_RATE, want))
        self.rate += (want - self.rate) * min(1.0, dt / SCROLL_RATE_EASE_S)
        self.phase += dt / SCROLL_SAMPLE_S * self.rate
        while self.phase >= 1.0:
            if self.pending:
                index, level = self.pending.pop(0)
                entry = [level, self.echo.pop(index, 0.0), level]
            else:
                # Its level is late. Time does not wait for it.
                index = self._next
                level = self.row[-1][2] * SCROLL_FILL_DECAY
                entry = [level, self.echo.pop(index, 0.0), level]
                self.filled += 1
            self.row.pop(0)
            self._row_index.pop(0)
            self.row.append(entry)
            self._row_index.append(index)
            self._next = index + 1
            self.phase -= 1.0
        if len(self.echo) > 4 * SCROLL_MAX_DEPTH:
            # Shadows whose bars were dropped with a backlog.
            self.echo = {k: v for k, v in self.echo.items() if k >= self._next}

    def placed(self) -> list:
        """(slot, level, shadow, weight) for each bar to draw. `slot` is in
        bar steps from the first slot and may be fractional; the bar leaving
        on the left and the one coming in on the right are faded and shrunk
        by `weight`, so the row's ends are as steady as its middle."""
        ease = _smoothstep(self.phase)
        out = []
        last = len(self.row) - 1
        for i, (level, shadow, _) in enumerate(self.row):
            weight = (1.0 - ease if i == 0 else ease if i == last else 1.0)
            out.append((i - self.phase, level, shadow, weight))
        return out

    def levels(self) -> tuple[list, float]:
        """The bars nearest each slot, and how far off their slots they
        stand (-0.5 to 0.5 of a step): where the processing sweep takes over
        from, so the bars ease into it rather than snapping into place."""
        at = 1 if self.phase >= 0.5 else 0
        return ([self.row[i + at][0] for i in range(self.bars)],
                at - self.phase)

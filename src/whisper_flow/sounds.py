"""The sounds dictation makes when it starts and when it stops.

Synthesised here rather than shipped: a recording is a licence to track, a
lossy copy of somebody else's master, and a level we would have to adjust
after the fact. These are drawn to measure, and each is written once to the
config directory and played from there.

What they are, and why. The first pair, a bright pluck at D5-A5
(590-880Hz), was "too high pitched ... not satisfying"; the second, a soft
bubble at 260-430Hz, "still a little too high pitched"; and a third, lower
pop "needs a little bit more depth, a little bit more detail. I just want
to feel satisfied like pressing this button ... I'm starting something and
I'm stopping something and I'm getting that feedback." So each sound is
now what pressing a good physical button is: two events, the press and
then the thing it did.

- The press: a low thump, 120Hz with its pitch dropping from 200Hz in the
  first few milliseconds the way a struck body's does, gone in 22ms, with
  a 1ms click of contact on top (band-limited, 0.9-3.2kHz). This is the
  weight - the "I did something". It is the same press for start and stop.
- The result: a small struck object, rung twice - once with the press,
  quietly, and 55ms later, fully, at its answer. A fifth up for start,
  196 then 294Hz (G3, D4), "it's on"; back down for stop, 294 then 196Hz,
  "it's off", landing where start began. Each strike has detail: a struck
  bar's inharmonic modes (1, 2, 2.76, 5.4 times the note), each dying at
  its own rate, so the sound changes colour as it rings instead of being
  one tone that fades.
- Depth without a tail: three early reflections at 6.5, 11 and 17.5ms,
  darker each time, the way a hard surface close by answers - a sense of
  a real object in a real place, and nothing after it.
- Low and warm. Tones are liked most under about 500-750Hz (Vitz 1972,
  and its reanalysis), and a keyboard's prized "thock" lives at 200-600Hz;
  sharpness - weight up high - is what Zwicker's pleasantness model
  punishes most. Everything here is under 1kHz but the click, which is
  under a tenth of a percent of the energy and low-passed at 3.5kHz.
- Short and quiet: about 240ms, peaks 6-7dB under full scale, set by
  A-weighted loudness rather than peak, because a low tone needs more
  level to be heard as loud as a high one.
"""

from __future__ import annotations

import math
import subprocess
import sys
import threading
import wave
from pathlib import Path

from .logging import log

RATE = 48000
# Part of the file name: changing how either sound is drawn changes this, and
# the next play writes the new one instead of reusing the old file.
VERSION = 4

# kind -> (first strike Hz, answer Hz, peak dBFS)
VOICES = {
    "start": (196.0, 293.66, -6.5),    # G3 then D4: up a fifth, "on"
    "stop": (293.66, 196.0, -7.0),     # D4 then G3: back down, "off"
}
LENGTH_MS = 280
ANSWER_MS = 55         # the answer, after the press
# The press: a thump that drops into its pitch, and a click of contact.
THUMP_HZ, THUMP_BEND, THUMP_MS = 120.0, 0.7, 22.0
CLICK, CLICK_MS, CLICK_BAND = 0.35, 1.0, (900.0, 3200.0)
# A struck bar's modes: (ratio to the note, level, decay as a share of the
# strike's own).
MODES = ((1.0, 1.0, 1.0), (2.0, 0.30, 0.5), (2.76, 0.18, 0.3),
         (5.40, 0.06, 0.12))
FIRST = (0.55, 45.0)   # the strike with the press: (level, decay ms)
ANSWER = (0.85, 60.0)  # the answer
# Early reflections: (delay ms, gain), each low-passed darker.
REFLECTIONS = ((6.5, 0.22), (11.0, 0.14), (17.5, 0.08))
LOWPASS_HZ = 3500.0


def render(kind: str):
    """The sound as float samples at RATE, mono."""
    import numpy as np

    first, answer, peak_db = VOICES[kind]
    n = int(RATE * LENGTH_MS / 1000)
    x = (_press(n)
         + _strike(n, first, 2.0, *FIRST, seed=1)
         + _strike(n, answer, ANSWER_MS, *ANSWER, seed=2))
    y = x.copy()
    for ms, gain in REFLECTIONS:
        d = int(RATE * ms / 1000)
        y += gain * _lowpass(np.concatenate([np.zeros(d), x[:-d]]), 2500.0)
    fade = int(RATE * 0.02)
    y[-fade:] *= np.linspace(1.0, 0.0, fade) ** 2
    y = _lowpass(y, LOWPASS_HZ)
    return y / np.max(np.abs(y)) * 10 ** (peak_db / 20)


def _band_noise(n: int, low: float, high: float, seed: int):
    """Noise between two frequencies, seeded: every file is the same."""
    import numpy as np

    s = _lowpass(np.random.default_rng(seed).standard_normal(n), high)
    return s - _lowpass(s, low)


def _burst(n: int, at_ms: float, ms: float, band, seed: int):
    """A band of noise under a short Hann window: a click with no step."""
    import numpy as np

    window = np.zeros(n)
    start, length = int(RATE * at_ms / 1000), int(RATE * ms / 1000)
    window[start:start + length] = np.hanning(length)[: n - start]
    burst = _band_noise(n, *band, seed) * window
    return burst / (np.max(np.abs(burst)) + 1e-12)


def _press(n: int):
    import numpy as np

    t = np.arange(n) / RATE
    freq = THUMP_HZ * (1 + THUMP_BEND * np.exp(-t / 0.006))
    thump = np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.exp(
        -t / (THUMP_MS / 1000))
    a = int(RATE * 0.002)
    thump[:a] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    return 0.9 * thump + CLICK * _burst(n, 0.0, CLICK_MS, CLICK_BAND, 11)


def _strike(n: int, note: float, at_ms: float, level: float, decay_ms: float,
            seed: int):
    import numpy as np

    t = np.arange(n) / RATE
    since = np.clip(t - at_ms / 1000, 0.0, None)
    on = t >= at_ms / 1000
    tau = decay_ms / 1000
    x = np.zeros(n)
    for ratio, amp, share in MODES:
        x += amp * np.sin(2 * np.pi * note * ratio * since + seed) * np.exp(
            -since / (tau * share))
    x *= on
    start, a = int(RATE * at_ms / 1000), int(RATE * 0.0025)
    x[start:start + a] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    return level * (x + 0.15 * _burst(n, at_ms, 0.8, (1200.0, 3000.0),
                                      seed + 20))


def _lowpass(x, cutoff: float):
    """A second-order Butterworth low-pass (the RBJ biquad), run in place of
    scipy, which the app does not otherwise need."""
    w = 2 * math.pi * cutoff / RATE
    alpha = math.sin(w) / math.sqrt(2)
    cos = math.cos(w)
    a0 = 1 + alpha
    b0 = b2 = (1 - cos) / 2 / a0
    b1 = (1 - cos) / a0
    a1 = -2 * cos / a0
    a2 = (1 - alpha) / a0
    out = x.copy()
    x1 = x2 = y1 = y2 = 0.0
    for i, s in enumerate(x.tolist()):
        y = b0 * s + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, s, y1, y
        out[i] = y
    return out


def write_wav(path: Path, samples) -> None:
    import numpy as np

    pcm = np.clip(np.round(samples * 32767), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    with wave.open(str(partial), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.tobytes())
    partial.replace(path)


class Sounds:
    """Plays the start and stop sounds, from files drawn on first use.

    Never raises and never blocks the caller: a sound is feedback, and a
    machine with no audio output, or a player that is missing, loses the
    sound and nothing else.
    """

    def __init__(self, directory: Path, enabled=lambda: True):
        self.directory = Path(directory)
        self._enabled = enabled
        self._lock = threading.Lock()
        self._player = None

    def path(self, kind: str) -> Path:
        return self.directory / f"{kind}-v{VERSION}.wav"

    def prepare(self) -> None:
        """Draw both files now, so the first dictation plays at once."""
        for kind in VOICES:
            self._ensure(kind)

    def _ensure(self, kind: str) -> Path | None:
        path = self.path(kind)
        with self._lock:
            if path.exists():
                return path
            try:
                write_wav(path, render(kind))
                return path
            except Exception as e:
                log(f"[SOUND] could not write the {kind} sound: {e}")
                return None

    def play(self, kind: str) -> None:
        try:
            if not self._enabled():
                return
        except Exception:
            return
        threading.Thread(target=self._play, args=(kind,), daemon=True,
                         name=f"sound-{kind}").start()

    def _play(self, kind: str) -> None:
        path = self._ensure(kind)
        if path is None:
            return
        try:
            if sys.platform == "win32":
                import winsound

                # Asynchronous, and never the system's default beep in
                # place of a file it cannot play.
                winsound.PlaySound(str(path), winsound.SND_FILENAME
                                   | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
                return
            command = self._linux_player()
            if command is None:
                return
            subprocess.Popen(command + [str(path)], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        except Exception as e:
            log(f"[SOUND] could not play the {kind} sound: {e}")

    def _linux_player(self) -> list[str] | None:
        """PipeWire's player, then PulseAudio's, then ALSA's."""
        if self._player is None:
            import shutil

            for name in ("pw-play", "paplay", "aplay"):
                if shutil.which(name):
                    self._player = [name] + (["-q"] if name == "aplay" else [])
                    break
            else:
                self._player = []
                log("[SOUND] no audio player found (pw-play, paplay, aplay)")
        return self._player or None

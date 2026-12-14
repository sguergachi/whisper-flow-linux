"""The sounds dictation makes when it starts and when it stops.

Synthesised here rather than shipped: a recording is a licence to track, a
lossy copy of somebody else's master, and a level we would have to adjust
after the fact. These are drawn to measure, and each is written once to the
config directory and played from there.

What they are, and why. The pair was chosen against 120-odd UI sounds from
the free libraries (Kenney's interface sounds, Android's system effects,
Freesound's CC0 interface packs), measured for length, attack, loudness,
brightness and how much of their energy sits at 2-5kHz, where the ear is
most sensitive and a sound starts to grate. The ones that bear hearing a
hundred times a day shared a shape: one tone, no click at the front, a
natural fast decay - struck, not switched on - and nothing bright. The
best of them was a rising and a falling "bloop" (Qvantor's UI pack). These
are that shape, made cleaner than any recording of it could be:

- A pluck: a sine with two soft harmonics, fading exponentially, so it is
  heard as one gentle event of about 150ms and then is simply gone.
- A wooden knock under the onset: the bar's first overtone (3.93x, as on a
  marimba), gone within a few milliseconds. It gives the attack a soft
  tactile tap instead of the click of a waveform switched on.
- A glide: start rises a fifth (D5 to A5), "listening"; stop falls (G5 to
  C5), lands lower than start began, and is a little quieter - "done", not
  "attention".
- No click anywhere: a 2.5ms raised-cosine onset and a faded tail, and a
  low-pass at 3.8kHz so nothing reaches the harsh band.
- Quiet: about 11dB below full scale at its peak, beside the desktop's
  own sounds rather than over them.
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
VERSION = 1

# kind -> (glide from Hz, glide to Hz, glide ms, peak dBFS)
VOICES = {
    "start": (587.33, 880.0, 55, -11.0),     # D5 -> A5
    "stop": (783.99, 523.25, 60, -12.5),     # G5 -> C5
}
LENGTH_MS = 260
DECAY_MS = 55          # the pluck's time constant: -27dB by 200ms
ATTACK_MS = 2.5
KNOCK = 0.18           # the wooden overtone's level against the tone
KNOCK_MS = 6.0
H2, H3 = 0.22, 0.07    # second and third harmonics
LOWPASS_HZ = 3800.0


def render(kind: str):
    """The sound as float samples at RATE, mono."""
    import numpy as np

    f0, f1, glide_ms, peak_db = VOICES[kind]
    n = int(RATE * LENGTH_MS / 1000)
    t = np.arange(n) / RATE
    k = np.clip(t / (glide_ms / 1000), 0.0, 1.0)
    ease = 1.0 - (1.0 - k) ** 3            # moves at once, then settles
    freq = f0 * (f1 / f0) ** ease
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    tau = DECAY_MS / 1000
    tone = (np.sin(phase)
            + H2 * np.sin(2 * phase) * np.exp(-t / (tau * 0.55))
            + H3 * np.sin(3 * phase) * np.exp(-t / (tau * 0.35)))
    knock = KNOCK * np.sin(3.93 * phase) * np.exp(-t / (KNOCK_MS / 1000))
    x = (tone + knock) * np.exp(-t / tau)
    a = int(RATE * ATTACK_MS / 1000)
    x[:a] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    fade = int(RATE * 0.012)
    x[-fade:] *= np.linspace(1.0, 0.0, fade) ** 2
    x = _lowpass(x, LOWPASS_HZ)
    return x / np.max(np.abs(x)) * 10 ** (peak_db / 20)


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

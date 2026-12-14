"""The sounds dictation makes when it starts and when it stops.

Synthesised here rather than shipped: a recording is a licence to track, a
lossy copy of somebody else's master, and a level we would have to adjust
after the fact. These are drawn to measure, and each is written once to the
config directory and played from there.

What they are, and why. The first pair was a bright pluck at D5-A5
(590-880Hz), and it was "too high pitched ... not satisfying". What the
research says a satisfying UI sound is, and what this pair is drawn to:

- Low. Single tones are liked most from about 100 to 750Hz, and least
  above it (Vitz 1972, and its reanalysis: flat to 500Hz, falling after);
  a keyboard's "thock", the sound enthusiasts chase, has its energy at
  200-600Hz where a "clack" sits above 2kHz. These sit at 260-430Hz, about
  an octave under the first pair.
- Not sharp. Zwicker's sensory pleasantness falls with loudness, roughness
  and above all sharpness - high-frequency weight - and rises with
  tonality. One clean tone, one soft second harmonic for laptop speakers
  that cannot play the fundamental, nothing inharmonic, and a low-pass at
  2kHz: about half the sharpness of the first pair.
- Physical. The sounds people call satisfying - a bubble, a drop, a key
  bottoming out - are something touching something. A bubble's pitch
  chirps upward as it rings (Minnaert resonance), which is the start: a
  "bloop" rising 290 to 430Hz in 30ms. Under it, the contact: 4ms of
  noise, low-passed to a soft thock, and a sub-octave for weight. Stop is
  the same drop falling, 400 to 270Hz - it lands lower than start began.
- Short and soft. Under 100ms of body (practitioners' rule for anything
  heard hundreds of times a session), 4ms raised-cosine onset, no reverb
  and no tail: about 150ms from first sound to silence.
- Quiet. Set by A-weighted loudness, not peak: a low tone needs more
  level to be heard as loud as a high one. Both sit a little under the
  first pair as heard.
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
VERSION = 2

# kind -> (glide from Hz, glide to Hz, peak dBFS)
VOICES = {
    "start": (290.0, 430.0, -8.0),     # a drop, rising
    "stop": (400.0, 270.0, -8.5),      # the same drop, falling
}
LENGTH_MS = 200
GLIDE_MS = 30
DECAY_MS = 45          # the body's time constant: -30dB by 150ms
ATTACK_MS = 4.0
H2 = 0.25              # second harmonic, for speakers too small for the tone
SUB = 0.2              # an octave under, for weight on ones that are not
THOCK = 0.35           # the contact: noise, low-passed, 4ms
THOCK_MS = 4.0
THOCK_HZ = 1400.0
LOWPASS_HZ = 2000.0
SEED = 7               # the thock's noise, fixed, so every file is the same


def render(kind: str):
    """The sound as float samples at RATE, mono."""
    import numpy as np

    f0, f1, peak_db = VOICES[kind]
    n = int(RATE * LENGTH_MS / 1000)
    t = np.arange(n) / RATE
    k = np.clip(t / (GLIDE_MS / 1000), 0.0, 1.0)
    ease = 1.0 - (1.0 - k) ** 3            # moves at once, then settles
    freq = f0 * (f1 / f0) ** ease
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    tau = DECAY_MS / 1000
    body = ((np.sin(phase) + H2 * np.sin(2 * phase) * np.exp(-t / (tau * 0.5)))
            * np.exp(-t / tau))
    sub = SUB * np.sin(phase / 2) * np.exp(-t / (tau * 0.6))
    noise = np.random.default_rng(SEED).standard_normal(n)
    noise = _lowpass(_lowpass(noise, THOCK_HZ), THOCK_HZ)
    noise /= np.max(np.abs(noise[: RATE // 100]))
    thock = THOCK * noise * np.exp(-t / (THOCK_MS / 1000))
    x = body + sub + thock
    a = int(RATE * ATTACK_MS / 1000)
    x[:a] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    fade = int(RATE * 0.015)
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

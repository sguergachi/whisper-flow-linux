"""Rescuing a recording that was too quiet - or too buried - to transcribe.

Two cases look the same to Whisper (blank text) and different on the meter:

  * A whisper in a quiet room: peak ~100/32767. Amplify the whole clip.
  * A whisper in a café: peak can be thousands (music) while the voice is
    still small. Whole-clip gain does nothing useful; speech-band rescue
    from denoise does.

Nothing here invents signal. It only re-scales and re-filters what was
captured.
"""

import wave
from pathlib import Path

import numpy as np

from . import denoise
from .logging import log

# Peak of a recording that has no useful signal at all - a muted input or a
# dead device. Below this, amplifying only produces louder noise.
DEAD_PEAK = 30

# Amplify towards this fraction of full scale. Short of 1.0 so that a
# transient does not clip flat.
TARGET_PEAK = 0.89

# Ceiling on the gain. A recording whose peak is 100 needs about 290x to
# reach the target; beyond this the noise floor arrives with the speech.
MAX_GAIN = 300.0

# Speech that matters starts well above this. Removing what is below it
# takes out mains hum, desk rumble and any DC offset, all of which would
# otherwise be amplified alongside the voice.
HIGHPASS_HZ = 80.0


# The press and the release of the push-to-talk key land in the microphone as
# clicks, often the loudest thing in a whispered clip: one at 8946 over a
# voice whose loud syllables reached ~150 held the gain to 3x, and also read
# as "loud enough" so every louder retry refused. The ends are left out of
# the peak, and so is anything louder than the clip's own loud speech can
# account for.
EDGE_MS = 120
PEAK_PERCENTILE = 99.9
PEAK_OVER_PERCENTILE = 2.0


def peak_of(samples: np.ndarray) -> int:
    """The true peak, 0-32767. int32 first: abs(-32768) is -32768 in int16."""
    if samples.size == 0:
        return 0
    return int(min(32767, np.abs(samples.astype(np.int32)).max()))


def speech_peak(samples: np.ndarray, rate: int) -> float:
    """The peak a gain should be set from: the speech's, not a click's.

    The key's clicks at either end are skipped, and the result is held to
    PEAK_OVER_PERCENTILE x the 99.9th percentile, which a click a few
    milliseconds long does not move and a voice's own peaks sit well inside.
    """
    x = np.abs(np.asarray(samples, dtype=np.float64))
    if x.size == 0:
        return 0.0
    edge = int(rate * EDGE_MS / 1000)
    if x.size > 4 * edge:
        x = x[edge:-edge]
    top = float(x.max())
    typical = float(np.percentile(x, PEAK_PERCENTILE))
    return min(top, PEAK_OVER_PERCENTILE * typical) if typical > 0 else top


def soft_limit(samples: np.ndarray, ceiling: float = 32767.0,
               knee: float = TARGET_PEAK) -> np.ndarray:
    """int16 samples, with anything over `knee` x ceiling rounded off rather
    than clipped flat - what a gain set from the speech does to a click."""
    x = np.asarray(samples, dtype=np.float64)
    start = knee * ceiling
    room = ceiling - start
    over = np.abs(x) > start
    if np.any(over):
        excess = (np.abs(x[over]) - start) / room
        x[over] = np.sign(x[over]) * (start + room * np.tanh(excess))
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def needs_boost(peak: int) -> bool:
    """Whether a recording is quiet enough to be worth retrying louder."""
    return DEAD_PEAK <= peak < int(TARGET_PEAK * 32767 * 0.25)


def _highpass(samples: np.ndarray, rate: int) -> np.ndarray:
    """One-pole high-pass, to stop gain amplifying offset and rumble."""
    filtered, _ = denoise.high_pass(samples, rate, cutoff_hz=HIGHPASS_HZ)
    return filtered


def _write_wav(path: str, samples: np.ndarray, rate: int,
               channels: int = 1, width: int = 2) -> None:
    with wave.open(path, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(np.asarray(samples, dtype=np.int16).tobytes())


def boost_wav(path: str, out_path: str) -> float | None:
    """Write an amplified copy of a wav. Returns the gain, or None.

    None means there was nothing worth doing: no signal to amplify, or the
    recording was already loud enough that being quiet is not the reason
    transcription failed.
    """
    try:
        with wave.open(path, "rb") as source:
            channels = source.getnchannels()
            width = source.getsampwidth()
            rate = source.getframerate()
            frames = source.readframes(source.getnframes())

        if width != 2:
            return None                      # only 16-bit is ever recorded here
        samples = np.frombuffer(frames, dtype=np.int16)
        if samples.size == 0:
            return None

        peak = int(speech_peak(samples, rate))
        if peak < DEAD_PEAK:
            log(f"[BOOST] peak {peak} is below the noise floor; nothing to lift")
            return None
        # Café music can already be loud while the whisper is buried. Peak
        # boost would only turn the music up; speech-band rescue handles that.
        if not needs_boost(peak):
            return None

        filtered = _highpass(samples, rate)
        filtered_peak = speech_peak(filtered, rate)
        if filtered_peak < 1.0:
            return None

        gain = min(MAX_GAIN, TARGET_PEAK * 32767.0 / filtered_peak)
        if gain <= 1.05:
            return None                      # already as loud as it needs to be

        louder = soft_limit(filtered * gain)
        _write_wav(out_path, louder, rate, channels=channels, width=width)

        log(f"[BOOST] amplified {gain:.0f}x (peak {peak} -> "
            f"{peak_of(louder)})")
        return gain
    except Exception as e:
        log(f"[BOOST] could not amplify: {e}")
        return None


def rescue_wav(path: str, out_path: str,
               noise_ref_path: str | None = None,
               floor: float | None = None,
               gate_threshold: float | None = None) -> float | None:
    """Café/whisper rescue: speech-band clean + speech-energy normalise.

    Used when a blank transcript came back and simple peak boost either
    refused (music already loud) or still failed. Returns a pseudo-gain
    (speech-frame lift) for logging, or None if nothing changed.
    """
    try:
        with wave.open(path, "rb") as source:
            channels = source.getnchannels()
            width = source.getsampwidth()
            rate = source.getframerate()
            frames = source.readframes(source.getnframes())

        if width != 2:
            return None
        samples = np.frombuffer(frames, dtype=np.int16)
        if samples.size == 0:
            return None

        peak_before = peak_of(samples)
        if peak_before < DEAD_PEAK:
            log(f"[RESCUE] peak {peak_before} is dead; nothing to lift")
            return None

        noise_ref = None
        if noise_ref_path and Path(noise_ref_path).is_file():
            try:
                with wave.open(noise_ref_path, "rb") as nf:
                    ref = np.frombuffer(
                        nf.readframes(nf.getnframes()), dtype=np.int16)
                # The quiet frames of the whole capture, not its opening:
                # people start speaking as soon as the pill appears, and a
                # profile taken from the voice had spectral subtraction take
                # up to 12dB of the voice's own spectrum out of the clip.
                hp, _ = denoise.high_pass(ref, rate)
                noise_ref = denoise.noise_reference(
                    hp, rate,
                    floor=floor if floor else denoise.measure_floor(hp, rate))
            except Exception as e:
                log(f"[RESCUE] noise ref skipped: {e}")

        rescued = denoise.rescue_samples(
            samples, rate,
            floor=floor,
            noise_ref=noise_ref,
            gate_threshold=gate_threshold,
        )
        peak_after = peak_of(rescued)
        # Report speech lift relative to input peak (can be <1 if we cut bass).
        gain = (peak_after / peak_before) if peak_before else 1.0
        _write_wav(out_path, rescued, rate, channels=channels, width=width)
        log(f"[RESCUE] speech-band path "
            f"(peak {peak_before} -> {peak_after}, ratio {gain:.2f})")
        return max(gain, 1.0)
    except Exception as e:
        log(f"[RESCUE] could not process: {e}")
        return None

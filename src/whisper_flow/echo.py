"""Cancelling what the computer is playing out of the microphone.

"Sometimes the audio from the headphones can interfere" - with a whisper
especially: headphones leak, a microphone near them hears it, and Boost
voice then levels that leak up along with the voice. This takes a copy of
what the computer is sending to its speakers or headphones - the reference -
and an adaptive filter learns how that sound arrives at the microphone
(the leak, its delay, its colouring) and subtracts its prediction, frame by
frame, as the recording is made.

Three parts:

- The reference. Windows: a WASAPI loopback capture of the default output,
  through COM by ctypes, which is what loopback is in every Windows audio
  API. Linux: the default output's monitor, through `parec`, which both
  PulseAudio and PipeWire's pulse server provide. Either one runs on its own
  thread for the length of the recording and fills a ring buffer, placed by
  the time each packet arrived. Nothing playing is silence, and silence is
  nothing subtracted: with no reference the microphone passes untouched.
- Alignment. The microphone and the reference arrive on two clocks and two
  threads. Each microphone frame's capture time is estimated from when its
  read returned (the earliest a frame can arrive is when it ends, so the
  minimum over recent frames of arrival - index * frame length places the
  whole run), and the reference is read contiguously from the matching
  place. One frame is held back, so the reference has arrived for the
  whole span the filter needs, with a margin either side of zero delay.
- The filter: a partitioned-block frequency-domain adaptive filter
  (overlap-save, normalised LMS with the gradient constraint), the linear
  stage of every practical echo canceller. It covers 360ms of echo path,
  which spans Bluetooth headphones' output latency. Adaptation stops when
  the reference is silent and is clipped when the near end speaks, so a
  voice does not train the filter to cancel itself, and a filter that has
  diverged is reset rather than allowed to add sound.

Pure numpy, like the rest of the audio path: the Windows build runs on
MSYS2's Python, where a compiled echo canceller would have no wheel.
"""

from __future__ import annotations

import collections
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from .logging import log

# Partitions of one frame each: 12 x 30ms = 360ms of echo path.
PARTITIONS = 12
# NLMS step. Under 1 for stability; this converges in a second or two of
# music and still tracks a headset being moved.
STEP = 0.4
# How far either side of "the reference arrived when the microphone did" the
# filter is centred, in seconds: the reference is read this much later than
# the microphone frame it is paired with, so an echo up to this much
# *earlier* than the arrival times say - jitter between the two clocks -
# is still in reach.
LOOKAHEAD_S = 0.015
# Reference this quiet is nothing playing: no adaptation on it (int16 RMS).
REF_SILENT_RMS = 4.0
# How long after the reference last had sound in it the speakers still
# count as playing, in seconds: the room's echo tail, and the gap between
# two notes.
PLAYING_HOLD_S = 0.5
# Re-place the reference read if it drifts this far from where the
# microphone's clock says it should be, in seconds.
RESYNC_S = 0.012
# Robustness to the near end speaking: per-bin error clipped to this many
# times its running scale before it drives the update.
CLIP = 2.5
# How fast that running scale follows the error. Fast enough that a filter
# still converging - its error growing as a delayed echo first arrives -
# outruns the clipping in a fraction of a second; slow enough that a word is
# over before the scale has risen to let it through.
SCALE_RATE = 0.1
# Ring buffer length, seconds. Far longer than any delay or hold-back.
RING_S = 8.0
# What the filter learned of the echo path is kept between recordings for
# this long. Fresh from zero it cancels 1-9dB in its first second, which
# is the first words of every dictation; the path - speakers, room,
# headphones on the head - is mostly the same a minute later.
WARM_S = 600.0


class ReferenceRing:
    """The reference, by time: sample n is what played about t0 + n/rate."""

    def __init__(self, rate: int, seconds: float = RING_S):
        self.rate = rate
        self.size = int(rate * seconds)
        self.data = np.zeros(self.size, dtype=np.float32)
        self.t0 = time.monotonic()
        self.write_pos = None     # absolute index of the next sample written
        self.lock = threading.Lock()
        self.resync = int(rate * 0.04)

    def write(self, samples, arrival: float) -> None:
        samples = np.asarray(samples, dtype=np.float32)
        n = len(samples)
        if not n:
            return
        end = int(round((arrival - self.t0) * self.rate))
        with self.lock:
            w = self.write_pos
            if w is None or abs(w + n - end) > self.resync:
                # First packet, or a gap (WASAPI sends nothing while nothing
                # plays): place by arrival, and what was skipped is silence.
                start = end - n
                if w is not None and start > w:
                    self._put(w, np.zeros(min(start - w, self.size),
                                          dtype=np.float32))
                w = start
            self._put(w, samples)
            self.write_pos = w + n

    def _put(self, pos: int, samples) -> None:
        n = len(samples)
        if n >= self.size:
            samples, pos = samples[-self.size:], pos + n - self.size
            n = self.size
        i = pos % self.size
        first = min(n, self.size - i)
        self.data[i:i + first] = samples[:first]
        self.data[:n - first] = samples[first:]

    def read(self, pos: int, n: int):
        """n samples from absolute index pos; silence where none arrived."""
        out = np.zeros(n, dtype=np.float32)
        with self.lock:
            w = self.write_pos
            if w is None:
                return out
            lo, hi = max(pos, w - self.size), min(pos + n, w)
            if lo >= hi:
                return out
            idx = np.arange(lo, hi) % self.size
            out[lo - pos:hi - pos] = self.data[idx]
        return out


class Canceller:
    """Partitioned-block frequency-domain NLMS, one block per frame, in two
    paths.

    The background filter adapts on every block the reference plays. The
    foreground filter is the one whose output is used, and it takes the
    background's weights only once they have proved better - a lower error
    over consecutive blocks. Talking while something plays is what this is
    for: the voice drags the adapting filter off the echo path (error
    clipping slows that but does not stop it; measured, cancelling fell from
    35dB to 13dB once a voice joined), and in the same blocks the voice
    raises the background's error as much as the foreground's, so nothing
    is copied and the foreground goes on cancelling with what it learned
    before. A background that has wandered far worse than the foreground is
    put back to it.
    """

    # The background replaces the foreground when its error energy is under
    # this fraction of the foreground's for COPY_BLOCKS blocks in a row.
    COPY_RATIO = 0.85
    COPY_BLOCKS = 2
    # It is put back to the foreground when its error is this many times
    # worse.
    RESTORE_RATIO = 4.0
    # Smoothing of the two error energies, per block.
    ERR_SMOOTH = 0.5
    # Blocks in a row of output louder than the microphone before the
    # filter is thrown away: longer than the slowest output's delay
    # (Bluetooth, a quarter of a second), so an onset is not a reset.
    RESET_BLOCKS = 12

    def __init__(self, block: int, partitions: int = PARTITIONS,
                 step: float = STEP):
        self.L = block
        self.N = 2 * block
        self.P = partitions
        self.step = step
        bins = block + 1
        self.W = np.zeros((partitions, bins), dtype=np.complex128)
        self.Wf = np.zeros((partitions, bins), dtype=np.complex128)
        self.X = np.zeros((partitions, bins), dtype=np.complex128)
        self.x_prev = np.zeros(block)
        self.err_scale = np.zeros(bins)
        # Regularisation: a reference this quiet in a bin is not trusted.
        self.delta = self.N * REF_SILENT_RMS ** 2
        self.blocks = 0
        self.resets = 0
        self.copies = 0
        self.s_back = self.s_fore = 0.0
        self.better = 0
        self.louder = 0

    def learned(self):
        """The weights, to start a later recording from. None before the
        filter has learned anything worth keeping."""
        if self.copies == 0 or not self.Wf.any():
            return None
        return self.W.copy(), self.Wf.copy(), self.err_scale.copy()

    def resume(self, learned) -> bool:
        """Start from an earlier recording's weights. A path that has
        changed since makes the output louder than the microphone, which
        resets the filter (see process), so a stale start costs a block."""
        W, Wf, err = learned
        if W.shape != self.W.shape or err.shape != self.err_scale.shape:
            return False
        self.W[:] = W
        self.Wf[:] = Wf
        self.err_scale[:] = err
        # Past the first blocks, so a wrong start is noticed at once.
        self.blocks = 11
        return True

    def process(self, mic, ref):
        """Mic and reference blocks (float, int16 scale) -> echo removed."""
        L = self.L
        d = np.asarray(mic, dtype=np.float64)
        x = np.asarray(ref, dtype=np.float64)
        Xf = np.fft.rfft(np.concatenate([self.x_prev, x]))
        self.x_prev = x
        self.X = np.roll(self.X, 1, axis=0)
        self.X[0] = Xf
        yb = np.fft.irfft((self.W * self.X).sum(axis=0), self.N)[L:]
        yf = np.fft.irfft((self.Wf * self.X).sum(axis=0), self.N)[L:]
        eb, e = d - yb, d - yf

        mic_energy = float(np.dot(d, d))
        out_energy = float(np.dot(e, e))
        if self.blocks > 10 and out_energy > 2.0 * mic_energy + L * 4.0:
            # Adding sound, not removing it. The microphone goes through
            # as it was. For a moment that is an onset - music that has
            # started in the reference and not yet reached the microphone,
            # where a filter's smallest weights are louder than the room -
            # and the filter is kept. For longer it is a path that changed
            # under the filter (headphones taken off, output switched), and
            # it starts over.
            self.louder += 1
            if self.louder >= self.RESET_BLOCKS:
                self.W[:] = 0
                self.Wf[:] = 0
                self.err_scale[:] = 0
                self.s_back = self.s_fore = 0.0
                self.better = 0
                self.louder = 0
                self.resets += 1
            return d
        self.louder = 0

        self.blocks += 1
        a = self.ERR_SMOOTH
        self.s_back = (1 - a) * self.s_back + a * float(np.dot(eb, eb))
        self.s_fore = (1 - a) * self.s_fore + a * out_energy
        if np.sqrt(np.mean(x * x)) >= REF_SILENT_RMS:
            if self.s_back < self.COPY_RATIO * self.s_fore:
                self.better += 1
                if self.better >= self.COPY_BLOCKS:
                    self.Wf[:] = self.W
                    self.s_fore = self.s_back
                    self.copies += 1
            else:
                self.better = 0
            if self.s_back > self.RESTORE_RATIO * self.s_fore + L * 16.0:
                self.W[:] = self.Wf
                self.err_scale[:] = 0
                self.s_back = self.s_fore
            self._adapt(eb)
        return e

    def _adapt(self, e) -> None:
        L = self.L
        Ef = np.fft.rfft(np.concatenate([np.zeros(L), e]))
        mag = np.abs(Ef)
        # Clip what the near end adds: an error far past its usual size
        # is a voice, not a misfit, and must not drag the filter.
        if self.err_scale.any():
            limit = CLIP * self.err_scale + 1e-9
            Ef = np.where(mag > limit, Ef * (limit / (mag + 1e-12)), Ef)
            self.err_scale = ((1 - SCALE_RATE) * self.err_scale
                              + SCALE_RATE * np.minimum(mag, limit))
        else:
            self.err_scale = mag.copy()
        norm = (np.abs(self.X) ** 2).sum(axis=0) + self.delta
        G = np.conj(self.X) * (Ef / norm)
        g = np.fft.irfft(G, self.N, axis=1)
        g[:, L:] = 0.0        # the gradient constraint: linear, not circular
        self.W += self.step * np.fft.rfft(g, axis=1)


class EchoSession:
    """One recording's echo cancelling: a reference source and a filter.

    feed() takes each microphone frame as it is read and returns the frames
    that are ready - one behind, see the module notes; flush() returns the
    last. Never raises out: a fault passes the microphone through.
    """

    def __init__(self, source, rate: int, frame_len: int):
        self.source = source
        self.ring = source.ring
        self.rate = rate
        self.L = frame_len
        self.dt = frame_len / rate
        self.filter = Canceller(frame_len)
        self.warm = _resume(self.filter, rate, frame_len)
        self._played = 0
        self._mic_energy = 0.0
        self._out_energy = 0.0
        self.k = 0
        self.recent = collections.deque(maxlen=64)
        self.pending = None
        self.read_pos = None
        self.lookahead = int(round(LOOKAHEAD_S * rate))
        self.resync = int(round(RESYNC_S * rate))
        self.failed = False
        self._heard_at = None
        self._hold = max(1, int(round(PLAYING_HOLD_S / self.dt)))
        # RMS of the microphone frame last handed back, before cancelling:
        # the pill draws it behind the cancelled level, so what was taken
        # out shows. None until a frame has been through.
        self.in_rms = None

    @property
    def playing(self) -> bool:
        """Whether the computer has been playing anything just now.

        What is left of the echo after cancelling is quiet, but it is not
        silence, and it is louder than a whisper's room: a level-based
        "someone is speaking" has to stand down while it is there.
        """
        return self._heard_at is not None and self.k - self._heard_at <= self._hold

    def feed(self, buf: bytes, arrival: float | None = None) -> list[bytes]:
        if arrival is None:
            arrival = time.monotonic()
        k = self.k
        self.k += 1
        self.recent.append(arrival - k * self.dt)
        ready = []
        if self.pending is not None:
            ready.append(self._run(*self.pending))
        self.pending = (k, buf)
        return ready

    def flush(self) -> list[bytes]:
        if self.pending is None:
            return []
        out = [self._run(*self.pending)]
        self.pending = None
        return out

    def _run(self, k: int, buf: bytes) -> bytes:
        self.in_rms = None
        if self.failed:
            return buf
        try:
            mic = np.frombuffer(buf, dtype="<i2").astype(np.float64)
            if mic.size:
                self.in_rms = float(np.sqrt(np.mean(mic * mic)))
            if len(mic) != self.L:
                return buf
            # The frame ended no later than it arrived; the earliest
            # arrival, per frame, of the recent run is the best estimate.
            end = min(self.recent) + k * self.dt
            target = (int(round((end - self.ring.t0) * self.rate))
                      + self.lookahead - self.L)
            if self.read_pos is None or abs(self.read_pos - target) > self.resync:
                self.read_pos = target
            ref = self.ring.read(self.read_pos, self.L).astype(np.float64)
            self.read_pos += self.L
            out = self.filter.process(mic, ref)
            if ref.size and float(np.sqrt(np.mean(ref * ref))) > REF_SILENT_RMS:
                self._heard_at = k
                self._played += 1
                self._mic_energy += float(np.dot(mic, mic))
                self._out_energy += float(np.dot(out, out))
            return np.clip(np.round(out), -32768, 32767).astype("<i2").tobytes()
        except Exception as e:
            log(f"[ECHO] cancelling failed; passing the microphone through: {e}")
            self.failed = True
            return buf

    def close(self) -> None:
        try:
            self.source.close()
        except Exception:
            pass
        if not self.failed:
            try:
                learned = self.filter.learned()
            except Exception:
                learned = None
            if learned is not None:
                _learned[(self.rate, self.L)] = (time.monotonic(), learned)
        self._report()

    def _report(self) -> None:
        """One line per recording: whether anything played, and how much of
        it came out. Without it "the echo is not cancelled" cannot be told
        apart from "nothing reached the reference"."""
        f = self.filter
        if self.k == 0:
            return
        if self._played == 0:
            log(f"[ECHO] nothing played during the recording "
                f"({self.k} frames)")
            return
        taken = (10 * np.log10(self._mic_energy / self._out_energy)
                 if self._out_energy > 0 and self._mic_energy > 0 else 0.0)
        log(f"[ECHO] playing in {self._played}/{self.k} frames; "
            f"{taken:.1f}dB taken out while it played"
            f"{'; started warm' if self.warm else ''}"
            f"{f'; reset {f.resets}x' if f.resets else ''}")


# What earlier recordings' filters learned, by (rate, frame length):
# (when, weights). See WARM_S.
_learned: dict = {}


def _resume(canceller: Canceller, rate: int, frame_len: int) -> bool:
    kept = _learned.get((rate, frame_len))
    if kept is None:
        return False
    when, learned = kept
    if time.monotonic() - when > WARM_S:
        _learned.pop((rate, frame_len), None)
        return False
    try:
        return canceller.resume(learned)
    except Exception:
        return False


# ------------------------------------------------------------------ sources
class MonitorReference:
    """Linux: the default output's monitor, from PulseAudio or PipeWire."""

    CHUNK_S = 0.01

    def __init__(self, rate: int):
        self.ring = ReferenceRing(rate)
        self.rate = rate
        parec = shutil.which("parec")
        if parec is None:
            raise RuntimeError("no parec (pulseaudio-utils) to hear the output")
        self.process = subprocess.Popen(
            [parec, "--device=@DEFAULT_MONITOR@", f"--rate={rate}",
             "--channels=1", "--format=s16le", "--latency-msec=10", "--raw"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._pump, daemon=True,
                                       name="echo-reference")
        self.thread.start()

    def _pump(self) -> None:
        size = int(self.rate * self.CHUNK_S) * 2
        stdout = self.process.stdout
        pending = b""
        while not self._stop.is_set():
            data = stdout.read(size - len(pending))
            if not data:
                break
            pending += data
            if len(pending) < size:
                continue
            arrival = time.monotonic()
            self.ring.write(np.frombuffer(pending, dtype="<i2"), arrival)
            pending = b""

    def close(self) -> None:
        self._stop.set()
        try:
            self.process.terminate()
            self.process.wait(timeout=1.0)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass


class StreamResampler:
    """Any rate to the target rate, in a stream: low-pass, then interpolate."""

    TAPS = 63

    def __init__(self, source_rate: int, target_rate: int):
        self.step = source_rate / target_rate
        cutoff = 0.45 * target_rate / source_rate
        n = np.arange(self.TAPS) - (self.TAPS - 1) / 2
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(self.TAPS)
        self.h = h / h.sum()
        self.history = np.zeros(self.TAPS - 1)
        self.pos = 0.0           # next output position in filtered samples

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        filtered = np.convolve(np.concatenate([self.history, x]), self.h,
                               mode="valid")
        self.history = np.concatenate([self.history, x])[-(self.TAPS - 1):]
        if len(filtered) < 2:
            self.pos -= len(filtered)
            return np.zeros(0)
        positions = np.arange(self.pos, len(filtered) - 1, self.step)
        out = np.interp(positions, np.arange(len(filtered)), filtered)
        self.pos = (positions[-1] + self.step - len(filtered)
                    if len(positions) else self.pos - len(filtered))
        return out


class LoopbackReference:
    """Windows: WASAPI loopback of the default output device.

    Raw COM through ctypes: IMMDeviceEnumerator -> default render endpoint ->
    IAudioClient initialised shared, with AUDCLNT_STREAMFLAGS_LOOPBACK, at
    the engine's mix format -> IAudioCaptureClient, polled every 5ms.

    Opened on its own thread, and the constructor does not wait for it. It
    used to, for up to two seconds, after the microphone had started and the
    pill had said "speak": nothing read the microphone meanwhile, and a slow
    output device (Bluetooth, one waking up) cost the first words. Until the
    loopback is up the ring is silence, which is "pass the microphone
    through" - the same as nothing playing. A device that goes away under it
    (AUDCLNT_E_DEVICE_INVALIDATED: headphones unplugged, the output switched)
    is opened again on the new default.
    """

    REOPENS = 3
    REOPEN_WAIT_S = 0.2

    def __init__(self, rate: int):
        self.ring = ReferenceRing(rate)
        self.rate = rate
        self._stop = threading.Event()
        self.opened = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name="echo-reference")
        self.thread.start()

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set() and failures <= self.REOPENS:
            try:
                capture = _WasapiLoopback()
            except Exception as e:
                log(f"[ECHO] cannot hear what the computer plays: {e}")
                return
            self.opened.set()
            resample = StreamResampler(capture.rate, self.rate)
            try:
                while not self._stop.is_set():
                    got = capture.read()
                    if got is not None and len(got):
                        out = resample(got)
                        if len(out):
                            self.ring.write(out * 32767.0, time.monotonic())
                        continue
                    time.sleep(0.005)
                return
            except Exception as e:
                failures += 1
                log(f"[ECHO] loopback capture stopped ({e}); "
                    f"{'opening it again' if failures <= self.REOPENS else 'giving up'}")
            finally:
                capture.close()
            self._stop.wait(self.REOPEN_WAIT_S)

    def close(self) -> None:
        self._stop.set()
        self.thread.join(timeout=1.0)


class _WasapiLoopback:
    """The COM half of LoopbackReference. Windows only."""

    CLSID_ENUMERATOR = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
    IID_ENUMERATOR = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
    IID_AUDIO_CLIENT = "{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}"
    IID_CAPTURE_CLIENT = "{C8ADBD64-E71E-48A0-A4DE-185C395CD317}"
    LOOPBACK = 0x00020000
    SILENT = 0x2

    def __init__(self):
        import ctypes

        self.ct = ctypes
        ole32 = ctypes.windll.ole32
        self.ole32 = ole32
        # Multithreaded, this thread only. Balanced in close() only when this
        # call is what initialised it (S_OK or S_FALSE, not a mode clash).
        self._uninit = ole32.CoInitializeEx(None, 0) >= 0
        self.objects = []
        self.started = False
        try:
            self._open()
        except Exception:
            # Every recording with no output device came here, and left the
            # enumerator, the device and COM itself behind each time.
            self.close()
            raise

    def _open(self) -> None:
        ctypes = self.ct
        from ctypes import wintypes

        ole32 = self.ole32

        def guid(text):
            g = (ctypes.c_byte * 16)()
            if ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(g)):
                raise OSError(f"bad GUID {text}")
            return g

        enumerator = ctypes.c_void_p()
        self._check(ole32.CoCreateInstance(
            ctypes.byref(guid(self.CLSID_ENUMERATOR)), None, 0x17,
            ctypes.byref(guid(self.IID_ENUMERATOR)), ctypes.byref(enumerator)),
            "CoCreateInstance")
        self.objects.append(enumerator)
        device = ctypes.c_void_p()
        self._call(enumerator, 4, [ctypes.c_int, ctypes.c_int,
                                   ctypes.POINTER(ctypes.c_void_p)],
                   0, 0, ctypes.byref(device))          # eRender, eConsole
        self.objects.append(device)
        client = ctypes.c_void_p()
        self._call(device, 3, [ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                               ctypes.POINTER(ctypes.c_void_p)],
                   ctypes.byref(guid(self.IID_AUDIO_CLIENT)), 0x17, None,
                   ctypes.byref(client))                # Activate
        self.objects.append(client)
        self.client = client
        fmt = ctypes.c_void_p()
        self._call(client, 8, [ctypes.POINTER(ctypes.c_void_p)],
                   ctypes.byref(fmt))                   # GetMixFormat
        # WAVEFORMATEX is 18 bytes; the extensible tail past it exists only
        # when cbSize says so.
        head = ctypes.string_at(fmt, 18)
        extra = int.from_bytes(head[16:18], "little")
        raw = ctypes.string_at(fmt, 18 + min(extra, 22)) if extra else head
        tag = int.from_bytes(raw[0:2], "little")
        self.channels = int.from_bytes(raw[2:4], "little")
        self.rate = int.from_bytes(raw[4:8], "little")
        self.block_align = int.from_bytes(raw[12:14], "little")
        bits = int.from_bytes(raw[14:16], "little")
        if tag == 0xFFFE and len(raw) >= 28:            # WAVEFORMATEXTENSIBLE
            tag = int.from_bytes(raw[24:28], "little")  # SubFormat.Data1
        self.is_float = tag == 3 and bits == 32
        if not self.is_float and not (tag == 1 and bits in (16, 32)):
            ole32.CoTaskMemFree(fmt)
            raise OSError(f"unsupported mix format tag={tag} bits={bits}")
        self.bits = bits
        try:
            self._call(client, 3, [ctypes.c_int, wintypes.DWORD,
                                   ctypes.c_longlong, ctypes.c_longlong,
                                   ctypes.c_void_p, ctypes.c_void_p],
                       0, self.LOOPBACK, 2_000_000, 0, fmt, None)  # Initialize
        finally:
            ole32.CoTaskMemFree(fmt)
        capture = ctypes.c_void_p()
        self._call(client, 14, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
                   ctypes.byref(guid(self.IID_CAPTURE_CLIENT)),
                   ctypes.byref(capture))               # GetService
        self.objects.append(capture)
        self.capture = capture
        self._call(client, 10, [])                      # Start
        self.started = True

    @staticmethod
    def _check(hr, what):
        if hr is not None and hr < 0:
            raise OSError(f"{what} failed: 0x{hr & 0xFFFFFFFF:08X}")

    def _call(self, obj, index, argtypes, *args):
        ct = self.ct
        vtable = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p)))[0]
        proto = ct.WINFUNCTYPE(ct.c_long, ct.c_void_p, *argtypes)
        hr = proto(vtable[index])(obj, *args)
        self._check(hr, f"COM method {index}")
        return hr

    def read(self):
        """Everything captured since the last read, mono float, or None."""
        ct = self.ct
        chunks = []
        while True:
            size = ct.c_uint32()
            self._call(self.capture, 5, [ct.POINTER(ct.c_uint32)],
                       ct.byref(size))                  # GetNextPacketSize
            if size.value == 0:
                break
            data = ct.c_void_p()
            frames = ct.c_uint32()
            flags = ct.c_uint32()
            self._call(self.capture, 3,
                       [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_uint32),
                        ct.POINTER(ct.c_uint32), ct.c_void_p, ct.c_void_p],
                       ct.byref(data), ct.byref(frames), ct.byref(flags),
                       None, None)                      # GetBuffer
            n = frames.value
            try:
                if flags.value & self.SILENT or not data.value:
                    chunks.append(np.zeros(n))
                else:
                    raw = ct.string_at(data, n * self.block_align)
                    if self.is_float:
                        s = np.frombuffer(raw, dtype="<f4").astype(np.float64)
                    elif self.bits == 16:
                        s = np.frombuffer(raw, dtype="<i2") / 32768.0
                    else:
                        s = np.frombuffer(raw, dtype="<i4") / 2147483648.0
                    chunks.append(s.reshape(-1, self.channels).mean(axis=1))
            finally:
                self._call(self.capture, 4, [ct.c_uint32], n)  # ReleaseBuffer
        return np.concatenate(chunks) if chunks else None

    def close(self) -> None:
        ct = self.ct
        try:
            if getattr(self, "started", False):
                self._call(self.client, 11, [])         # Stop
        except Exception:
            pass
        for obj in reversed(self.objects):
            try:
                vtable = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p)))[0]
                ct.WINFUNCTYPE(ct.c_ulong, ct.c_void_p)(vtable[2])(obj)
            except Exception:
                pass
        self.objects = []
        if getattr(self, "_uninit", False):
            self.ole32.CoUninitialize()
            self._uninit = False


def _reference_source(rate: int):
    if sys.platform == "win32":
        return LoopbackReference(rate)
    if sys.platform.startswith("linux"):
        return MonitorReference(rate)
    return None


def start(config, frame_len: int) -> EchoSession | None:
    """An echo session for one recording, or None when it is switched off or
    the output cannot be heard. Never raises."""
    if getattr(config, "echo_cancellation", False) is not True:
        return None
    rate = int(getattr(config, "sample_rate", 16000))
    try:
        source = _reference_source(rate)
    except Exception as e:
        log(f"[ECHO] cannot hear what the computer plays: {e}")
        return None
    if source is None:
        return None
    return EchoSession(source, rate, frame_len)

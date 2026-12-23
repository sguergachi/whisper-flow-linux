"""Audio recording functionality for whisper-flow."""

import contextlib
import os
import re
import sys
import tempfile
import threading
import time
import warnings
import wave

import numpy as np

# Suppress webrtcvad setuptools warning during import
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="pkg_resources is deprecated",
        category=UserWarning,
    )
    import webrtcvad


# Suppress ALSA warnings during PyAudio import and usage
@contextlib.contextmanager
def suppress_alsa_warnings():
    """Context manager to suppress ALSA warnings."""
    with open(os.devnull, "w") as devnull:
        old_stderr = sys.stderr
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stderr = old_stderr


try:
    with suppress_alsa_warnings():
        import pyaudio
except ImportError:
    pyaudio = None

from . import audio_debug, denoise, echo
from .boost import DEAD_PEAK, needs_boost, peak_of, soft_limit, speech_peak
from .config import MAX_RECORDING_SECONDS, Config
from .logging import log
from .system import SystemManager

# Recordings shorter than this are dropped rather than transcribed - whisper
# invents text when handed a fraction of a second of audio.
MIN_RECORDING_SECONDS = 0.35

# The most channels a capture is opened with. A WASAPI endpoint is opened
# with all of its own (see AudioRecorder._native_channels); array
# microphones run four, and a device claiming more is not a microphone
# worth reading every channel of.
MAX_CAPTURE_CHANNELS = 8

# How long the capture stream is held open after a recording. Long enough
# that a run of dictations pays to open the microphone once, short enough
# that the in-use indicator does not simply stay lit.
MIC_KEEP_WARM_SECONDS = 90.0

# Consecutive failed reads before a recording gives up on its stream. A read
# that raises is not retried in a tight loop: the endpoint has usually been
# invalidated (sleep and resume, a driver reset), and spinning on it burned a
# core and filled the log until the key came up. About half a second.
MAX_READ_ERRORS = 25

# Mean amplitude under which a frame is the device's digital silence rather
# than anything it picked up. See _skip_cold_open_silence.
DIGITAL_SILENCE_LEVEL = 0.5
READ_ERROR_PAUSE_S = 0.02
# One channel's energy this many times every other's: it alone is the
# microphone, and the others are an unplugged input (see _to_mono). 10dB.
MONO_PICK_RATIO = 10.0

# Failed reads in a row after which the stream is opened afresh (see
# _reopen_capture), and how often per recording.
REOPEN_AFTER_ERRORS = 3
MAX_REOPENS = 2

# Uninterrupted digital silence this long before the stream is opened
# afresh mid-recording, on the same budget. A stream Windows has stopped
# feeding does not error: WASAPI delivers silent packets, and a
# communications stream hands them on as zeros, so the failed-read reopen
# above never fires and the whole dictation is silence. Twice a cold
# open's 0.3-0.5s of zeros, and a live microphone in a quiet room reads
# its noise floor - above digital silence, see _frame_is_digital_silence
# - so only a dead stream or a muted one reaches it, and a muted one
# spends the budget and carries on.
SILENT_REOPEN_S = 1.0

# How long a pinned microphone that gave only digital silence is passed over
# before it gets another chance. One that is really dead costs a dictation
# each time it is tried.
AVOID_RETRY_S = 600.0

# The longest single recording, whatever ceiling a caller names.
MAX_UTTERANCE_SECONDS = MAX_RECORDING_SECONDS

# The microphone is held ready between recordings only where that is safe to do
# from three recorders at once: Windows (WASAPI shared mode) opens the same
# device as often as asked. Elsewhere a raw ALSA hw: device is exclusive, and
# three held streams would starve the one trying to record.
HOT_MIC_ANYWHERE = False

# A Bluetooth headset's microphone is never held. Windows switches the headset
# into its hands-free profile - mono, call quality - while any app has that
# microphone open, so holding it between dictations would leave music and
# meeting audio at call quality the whole time. Windows 10 names those
# endpoints "Headset (... Hands-Free AG Audio)"; Windows 11 gives a headset
# one plain "Headset (WH-1000XM4)" endpoint for both profiles, and a user can
# rename either. So the name is the quick answer and the bus the device is
# on (aec_win.capture_is_bluetooth) the sure one. A wired or USB headset is
# held as usual.
_BLUETOOTH_MIC = re.compile(r"hands-?free|bluetooth|\bAG Audio\b", re.IGNORECASE)

# When a microphone's own echo cancelling could not be opened, how long
# before it is asked again: the default microphone (which the user may change)
# and a passing failure (busy, not ready after waking), doubling per failure.
NATIVE_ECHO_DEFAULT_RETRY_S = 600.0
NATIVE_ECHO_RETRY_S = 15.0

# Kept either side of the speech when silence is trimmed. A voice detector
# marks the frame a word becomes audible, not the frame it began, so cutting
# flush against it clips the opening consonant - and a whisper's onset and
# its trailing breath are longer than a spoken word's.
TRIM_PAD_MS = 300

# A frame is speech to the trim when it stands this far above the room as
# well as when the voice detector hears it. webrtcvad goes by loudness: on a
# whisper it fires only on the loudest syllables, and a dictation measured at
# a whisper's level kept 0.42s of 4.74s. Energy over the room catches what it
# misses. In runs of at least TRIM_RUN_FRAMES, so the click of the key going
# down or coming up is not mistaken for a word.
TRIM_ENERGY_RATIO = 2.5
TRIM_ENERGY_MIN = 6.0
TRIM_RUN_FRAMES = 3

# A whispered clip is not trimmed at all, up to a whisper window's length.
# Under thirty seconds trimming saves nothing (see trim_silence), and a
# whisper can sit at the room's own level, where no measure of loudness tells
# a word from the silence around it: a real one, 1.5-2.5x its room, kept 0.39s
# of 1.2s. What the trim gains there is nothing; what it risks is the words.
# Whispered means the speech peaks under WHISPER_PEAK - about -24 dBFS, where
# a spoken word on any microphone this has been measured on is louder.
WHISPER_PEAK = 2000
WHISPER_UNTRIMMED_SECONDS = 30.0

# Auto-stop listens for a whisper as well as a voice: webrtcvad goes by
# loudness and hears only a whisper's loudest syllables, so a whispered
# dictation stopped mid-sentence, or was dropped as "no voice heard". With
# Boost voice on, frames that stand clear of the room the way the trim's do
# (TRIM_ENERGY_RATIO, TRIM_RUN_FRAMES) count as speech - judged over the last
# ROOM_WINDOW_S, and only after ROOM_SETTLE_FRAMES of it.
ROOM_WINDOW_S = 3.0
ROOM_SETTLE_FRAMES = 10

# Beside the level file: the same frames' levels before echo cancelling, for
# the pill to draw behind the bars. Kept in step with hud.ECHO_SUFFIX and
# hud_app.ECHO_SUFFIX. UNMEASURED: cancelling, with no reading for a frame.
ECHO_SUFFIX = ".echo"
UNMEASURED = -1.0

# The HUD's level file is a stream of packed int32s, so it has to be opened as
# bytes. os.open on Windows defaults to text mode, where the CRT puts a \r in
# front of every \n it is handed - and one byte of a packed level is 0x0A about
# once in every 256 frames. That extra byte shifted the whole rest of the file
# by one, so from roughly eight seconds into a recording the overlay unpacked
# halves of neighbouring samples as single values: millions instead of
# hundreds. Its gain is adaptive, so one of those flattened the waveform to
# nothing until the peak decayed back down - the bars stopping mid-sentence
# and returning a few seconds later. O_BINARY does not exist off Windows,
# where there is no translation to turn off.
LEVEL_O_BINARY = getattr(os, "O_BINARY", 0)


# MME device names are cut to MAXPNAMELEN, which is 32 bytes including the
# terminator - so 31 characters, and no warning that anything was lost.
MME_NAME_LIMIT = 31


def _same_device(a: str, b: str) -> bool:
    """Whether two PortAudio names refer to the same physical device.

    Not string equality. PortAudio's default input device is reported
    through MME, which truncates, while WASAPI reports the full name - so
    the same microphone has two spellings and matching exactly finds
    neither. It is visible in a real device list:

        [2]  Microphone (2- Realtek(R) Audio     (MME)
        [17] Microphone (2- Realtek(R) Audio)    (WASAPI)

    The closing bracket is the 32nd character. So a name MME cut short -
    one that is the limit's length - matches the full name it begins.

    Only then. Two full names (WASAPI's, neither truncated) are the same
    device only when they are equal: "Microphone Array (Intel Smart Sound
    Technology for Digital Microphones)" and "... for USB Microphones"
    share their first 31 characters and are two microphones, and treating
    them as one dropped one from the list and could pick the wrong one as
    the default.
    """
    if not a or not b:
        return False
    if a == b:
        return True
    short, full = sorted((a, b), key=len)
    return (MME_NAME_LIMIT - 1 <= len(short) <= MME_NAME_LIMIT
            and full.startswith(short))


# Windows host APIs we will not open for capture. PortAudio still lists
# them (one physical mic becomes four rows), but DirectSound hangs the
# settings Test meter and freezes the UI, and WDM-KS is exclusive kernel
# streaming that fails whenever anything else holds the endpoint.
UNSUPPORTED_HOST_APIS = frozenset({
    "directsound",
    "wdm-ks",
    "wdm ks",
    "wdmks",
})

# ALSA lists every PCM plugin as a capture device. Rate converters and
# remixers open but never hear a microphone; pulse/pipewire/default
# duplicate the settings "Default" row. Picking one is why Linux Test
# sat at zero with a working mic on the desktop default source.
VIRTUAL_ALSA_PCMS = frozenset({
    "default", "sysdefault", "pulse", "pipewire", "jack", "oss",
    "lavrate", "samplerate", "speexrate", "speex",
    "upmix", "vdownmix", "dmix", "dsnoop",
    "hdmi", "iec958", "spdif", "a52", "usbstream",
})


def host_api_supported(api: str) -> bool:
    """Whether this PortAudio host API is safe to open for capture.

    Empty/unknown (typical on Linux: ALSA, PulseAudio) is kept. Only the
    known-bad Windows backends are filtered out.
    """
    if not api:
        return True
    key = api.lower().replace("windows ", "").strip()
    if key in UNSUPPORTED_HOST_APIS:
        return False
    if "directsound" in key or "wdm-ks" in key or "wdmks" in key:
        return False
    return True


def capture_name_listed(name: str, api: str = "") -> bool:
    """Whether this PortAudio row should appear as a microphone.

    Hardware devices stay. ALSA plugin PCMs do not: they are not
    interchangeable with the physical mic, and the settings Test on
    Linux did not move when one of them was selected.
    """
    if not name:
        return False
    key = name.strip().lower()
    api_key = (api or "").lower().replace("windows ", "").strip()
    # No host API name is normal on some ALSA builds; still drop plugins.
    if api_key in ("", "alsa") or "alsa" in api_key:
        if key in VIRTUAL_ALSA_PCMS:
            return False
        if key.startswith("surround"):
            return False
    return True


def capture_api_rank(api: str) -> int:
    """How modern a capture API is, for choosing between rows of one mic.

    WASAPI is the current Windows path. MME still works, but it is the
    legacy interface: slower to open, and measurably quieter on the same
    microphone. Anything else supported (ALSA and friends) sits with
    MME; the known-bad backends do not rank at all.
    """
    if not host_api_supported(api):
        return -1
    return 2 if "wasapi" in (api or "").lower() else 1


def physical_capture_devices(
        devices: list[tuple[int, str, str]]) -> list[tuple[int, str, str]]:
    """One row per physical microphone, on its best capture API.

    ``devices`` is ``(index, name, api_name)`` for every input PortAudio
    found. PortAudio lists each microphone once per Windows API, so one
    headset arrives as four rows a person cannot tell apart. This keeps
    the best row of each physical device - WASAPI where it exists - and
    drops the backends that hang or grab the endpoint exclusively, and
    the ALSA plugin PCMs that are not microphones at all. Order follows
    first sight of each device, so the list does not jump around.
    """
    physical: list[tuple[int, str, str]] = []
    for index, name, api in devices:
        if capture_api_rank(api) < 0:
            continue
        if not capture_name_listed(name, api):
            continue
        # Windows' mapper rows are not microphones either: they are the
        # system default under another name, which the first row of the
        # list already says in words a person can act on.
        if name.strip().lower().startswith(
                ("microsoft sound mapper", "primary sound capture")):
            continue
        for position, (kept, kept_name, kept_api) in enumerate(physical):
            if not _same_device(kept_name, name):
                continue
            if capture_api_rank(api) > capture_api_rank(kept_api):
                physical[position] = (index, name, api)
            break
        else:
            physical.append((index, name, api))
    return physical


def default_capture_index(
        devices: list[tuple[int, str, str]],
        default_name: str) -> int | None:
    """The physical device the OS calls its default, on its best API.

    ``default_name`` is the name the OS reports for its default input -
    on Windows that arrives through MME, truncated, so it is matched
    the way ``_same_device`` matches. None when it names nothing on
    offer, so the caller can fall back rather than guess.
    """
    if not default_name:
        return None
    for index, name, _api in physical_capture_devices(devices):
        if _same_device(name, default_name):
            return index
    return None


def pinned_index(index: int, name: str | None,
                 devices: list[tuple[int, str, str]]) -> int | None:
    """Where the microphone chosen as `name` at `index` is now.

    Its own index while that still names it. Moved - another device plugged
    in ahead of it, and Windows renumbered - it is found by name on its best
    API. Gone, None: the system default is used rather than whatever took
    its number. No name (a choice saved before names were): the index.
    """
    if not name:
        return index
    by_index = {i: n for i, n, _api in devices}
    if index in by_index and _same_device(by_index[index], name):
        return index
    for kept, kept_name, _api in physical_capture_devices(devices):
        if _same_device(kept_name, name):
            return kept
    return None


def rematch_capture_index(
        index: int,
        devices: list[tuple[int, str, str]]) -> int | None:
    """The best capture index for ``index``, or None if none exists.

    ``devices`` is ``(index, name, api_name)`` for every input. A row
    already on WASAPI (or with no better twin) keeps its own index.
    Every other row - MME, DirectSound, WDM-KS - is replaced by the
    same physical microphone on its best API, so a choice saved when
    the dropdown still offered those names records the modern way.
    A vanished index, or one with no usable twin, returns None so the
    caller can fall through to the system-default pick rather than
    opening a backend that hangs or takes exclusive access.
    """
    by_index = {i: (name, api) for i, name, api in devices}
    if index not in by_index:
        return None
    name, api = by_index[index]
    if "wasapi" in (api or "").lower():
        return index
    for kept, kept_name, _kept_api in physical_capture_devices(devices):
        if _same_device(kept_name, name):
            return kept
    return None


def trim_silence(frames: list, vad, sample_rate: int, frame_ms: int,
                 pad_ms: int = TRIM_PAD_MS) -> list:
    """Drop leading and trailing frames that hold no speech.

    The microphone is held open between dictations, and a push-to-talk key is
    pressed before the sentence starts and released after it ends, so a clip
    routinely opens and closes on room tone.

    Under thirty seconds this buys nothing - whisper pads every clip out to a
    full window anyway, so the silence was going to be encoded either way.
    Past thirty seconds it stops being free, because the clip is then cut into
    chunks and every chunk is encoded whether anyone spoke in it or not. A
    sixty second recording holding eight seconds of speech took 2133ms
    untrimmed and 918ms trimmed, and the untrimmed pass was the one that
    misheard "ask not" as "asked not": silence is not just slow to encode,
    it is something for the decoder to invent against.

    `frames` comes back untouched when nothing in it is voiced. A recording
    the detector hears nothing in is something to report - the wrong capture
    device, a muted microphone - and truncating it to nothing would turn a
    diagnosable fault into an empty transcript.
    """
    expected = int(sample_rate * frame_ms / 1000) * 2      # 16-bit mono
    first = last = None
    for index, frame in enumerate(frames):
        if len(frame) != expected:      # webrtcvad rejects odd-sized frames
            continue
        try:
            voiced = vad.is_speech(frame, sample_rate)
        except Exception:
            return frames
        if voiced:
            if first is None:
                first = index
            last = index

    if first is None:
        return frames
    above = _above_the_room(frames, expected)
    if above:
        first, last = min(first, above[0]), max(last, above[1])
    pad = int(pad_ms / frame_ms) if frame_ms else 0
    return frames[max(0, first - pad):last + pad + 1]


def _append_level(path: str, value: int) -> None:
    """One packed int32 onto a level file, without creating it.

    The daemon deletes these when the recording stops, and the capture loop
    can run one more iteration after that; opening with "ab" would
    resurrect one as an orphan in the temp folder, and the HUD uses the
    level file's absence to know it has been dropped. A file the daemon did
    not make - no pill to draw it - is simply not written.
    """
    import struct
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | LEVEL_O_BINARY)
    except OSError:
        return
    try:
        os.write(fd, struct.pack("<i", int(value)))
    finally:
        os.close(fd)


class RoomGate:
    """Whether the microphone stands clear of the room, frame by frame.

    The streaming form of _above_the_room: the room is the quietest tenth
    of the last few seconds, and speech is a run of frames well over it.
    """

    def __init__(self, frames_per_second: float):
        import collections
        self.levels = collections.deque(
            maxlen=max(ROOM_SETTLE_FRAMES, int(ROOM_WINDOW_S * frames_per_second)))
        self.run = 0

    def update(self, frame: bytes) -> bool:
        x = np.frombuffer(frame, dtype=np.int16).astype(np.float64)
        if x.size == 0:
            return False
        level = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
        self.levels.append(level)
        if len(self.levels) < ROOM_SETTLE_FRAMES:
            return False
        floor = float(np.percentile(self.levels, 10))
        loud = level > max(floor * TRIM_ENERGY_RATIO, TRIM_ENERGY_MIN)
        self.run = self.run + 1 if loud else 0
        return self.run >= TRIM_RUN_FRAMES


# A capture loop that took this long to come back for the next 30ms frame
# was held up, and says so in the log (_note_stall), a few times a recording.
CAPTURE_STALL_S = 0.25
CAPTURE_STALLS_LOGGED = 3


def _raise_capture_priority() -> None:
    """On Windows, the recording thread above the app's others.

    The transcriber's live passes run beside a recording on every core it
    can have, and a capture loop that waits behind them comes back to the
    microphone late: the frames are not lost - the device buffers them - but
    they reach the pill in a burst, and the bars stall and then jump. A
    thread that reads 30ms of audio and writes a level asks for little; it
    should get it when it asks. Best effort; never raises.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        # Declared, or the pseudo-handle comes back cut to 32 bits and names
        # no thread at all. A loader of its own, so nobody else's is changed.
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentThread.restype = ctypes.c_void_p
        kernel32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        kernel32.SetThreadPriority(kernel32.GetCurrentThread(),
                                   THREAD_PRIORITY_ABOVE_NORMAL)
    except Exception:
        pass


THREAD_PRIORITY_ABOVE_NORMAL = 1


def _above_the_room(frames: list, expected: int):
    """(first, last) frame of the runs that stand clear of the room, or None.

    The room is the quietest tenth of the clip's frames. A whisper is quiet,
    but it is not as quiet as the room it was whispered in.
    """
    try:
        import numpy as np
    except Exception:
        return None
    if not frames:
        return None
    # One array for the whole clip: a Python loop over the frames was a
    # fifth of every live pass at a minute of audio.
    whole = [len(frame) == expected for frame in frames]
    level = np.zeros(len(frames))
    if any(whole):
        x = np.frombuffer(b"".join(f for f, ok in zip(frames, whole) if ok),
                          dtype=np.int16).astype(np.float64)
        x = x.reshape(-1, expected // 2)
        level[np.asarray(whole)] = x.std(axis=1)
    floor = float(np.percentile(level, 10))
    loud = level > max(floor * TRIM_ENERGY_RATIO, TRIM_ENERGY_MIN)
    # Runs of at least TRIM_RUN_FRAMES loud frames: the first one's start
    # and the last one's end.
    run = np.convolve(loud.astype(np.int32), np.ones(TRIM_RUN_FRAMES,
                                                     dtype=np.int32))
    ends = np.flatnonzero(run[:len(loud)] >= TRIM_RUN_FRAMES)
    if ends.size == 0:
        return None
    first = int(ends[0]) - TRIM_RUN_FRAMES + 1
    # The last loud frame of the last run: from its first full window on,
    # every frame to the end of the run counts.
    last = int(ends[-1])
    return first, last


# Where Windows keeps one key per capture endpoint - every microphone it has
# ever seen, plugged in or not.
CAPTURE_ENDPOINTS_KEY = (
    r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture")


def capture_endpoints_fingerprint(winreg=None):
    """What Windows says about its microphones right now, or None.

    PortAudio cannot answer this: it looks at the hardware once, when it is
    initialised, and never again (see ``rescan_capture_hardware``). The
    registry can, for the cost of reading a handful of keys. Each endpoint
    carries ``DeviceState`` - active, disabled, unplugged - and ``Role:*``
    values that move when it becomes a default. Neither is interpreted
    here: this is a tripwire, and any change in them means "look again
    properly". A false alarm costs one rescan that finds nothing new.

    None off Windows, or when the key cannot be read. Never raises.
    """
    if winreg is None:
        if sys.platform != "win32":
            return None
        try:
            import winreg  # noqa: PLC0415 - Windows only
        except ImportError:
            return None
    endpoints = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            CAPTURE_ENDPOINTS_KEY) as root:
            index = 0
            while True:
                try:
                    name = winreg.EnumKey(root, index)
                except OSError:
                    break
                index += 1
                values = []
                try:
                    with winreg.OpenKey(root, name) as key:
                        position = 0
                        while True:
                            try:
                                value, data, _kind = winreg.EnumValue(
                                    key, position)
                            except OSError:
                                break
                            position += 1
                            if value == "DeviceState" or value.startswith(
                                    "Role:"):
                                values.append((value, repr(data)))
                except OSError:
                    continue
                endpoints.append((name, tuple(sorted(values))))
    except Exception:
        return None
    return tuple(sorted(endpoints))


# PortAudio is one per process, so its teardown and rebuild (a rescan) and
# a recording or a priming open deciding to use it must not interleave. The
# rescan used to check "is anyone capturing?" and then spend tens of
# milliseconds closing warm streams before terminating: a press in that gap
# opened on a None (a lost dictation) or on an instance being terminated,
# whose freed streams PyAudio then read.
_AUDIO_SYSTEM_LOCK = threading.RLock()
RESCAN_WAIT_S = 0.5


def rescan_capture_hardware(recorders) -> bool:
    """Make PortAudio look at the microphones again, for the whole process.

    PortAudio scans the hardware in Pa_Initialize, and that initialisation
    is one per process and reference-counted: a second ``PyAudio()`` made
    while any other is alive does not scan anything, it bumps a counter
    and hands back the same frozen device list. A rescan that built a fresh
    instance beside the recorder's own therefore always found the world
    unchanged, which is why unplugging a microphone never moved recording
    (or the pill) to the new default until the app was restarted.

    So every instance goes first, and only then are new ones made, which is
    the one way to get a real scan. Warm streams belong to the old instances
    and are dropped with them. Idle only: if any recorder is capturing,
    nothing is touched and False comes back, to be tried on a later pass.
    True when the audio system was rebuilt. Never raises.
    """
    if pyaudio is None:
        return False
    unique = []
    for recorder in recorders:
        if recorder is not None and all(recorder is not r for r in unique):
            unique.append(recorder)
    if not unique:
        return False
    if not _AUDIO_SYSTEM_LOCK.acquire(timeout=RESCAN_WAIT_S):
        return False                # a recording is starting; next pass
    try:
        return _rescan_locked(unique)
    finally:
        _AUDIO_SYSTEM_LOCK.release()


def _rescan_locked(unique) -> bool:
    if any(getattr(r, "_capturing", False) is True for r in unique):
        return False
    try:
        for recorder in unique:
            recorder.drop_warm_stream()
        for recorder in unique:
            old, recorder.pa = recorder.pa, None
            if old is not None:
                try:
                    old.terminate()
                except Exception:
                    pass
        rebuilt = True
        for recorder in unique:
            # Logged again on the next open: the list it printed is stale.
            recorder._devices_logged = False
            # New numbering, and perhaps the very device plugged back in.
            recorder._avoid_device = None
            try:
                with suppress_alsa_warnings():
                    recorder.pa = pyaudio.PyAudio()
            except Exception as e:
                # Left None: _check_pyaudio retries on the next recording,
                # and says so if it still cannot.
                log(f"[AUDIO] audio rescan could not restart audio: {e}")
                rebuilt = False
        log("[AUDIO] rescanned the capture hardware")
        return rebuilt
    except Exception as e:
        log(f"[AUDIO] audio rescan failed: {e}")
        return False


# The anti-aliasing filter in front of a rate change. Flat to 7kHz, where
# whisper's and Parakeet's mel banks still look, then down by 80dB before
# 9kHz: whatever lies between 8 and 9kHz folds to 7-8kHz, the band's top
# edge, and nothing louder than that folds anywhere at all.
ANTIALIAS_PASS_HZ = 7000.0
ANTIALIAS_STOP_HZ = 9000.0
ANTIALIAS_ATTENUATION_DB = 80.0
_RESAMPLE_PLANS: dict = {}


def _resample_plan(source_rate: int, target_rate: int, samples_in: int,
                   samples_out: int):
    """(indices, weights, history) for converting one chunk, cached.

    A Kaiser-windowed sinc low-pass, evaluated at exactly the source
    position each output sample falls on - a whole sample apart at
    48kHz, a fraction off at 44.1kHz - so the filter that removes what
    would alias is also the interpolator, and there is no straight-line
    guess between samples to add its own distortion. Linear phase: every
    frequency is delayed alike, by half the filter, under 2ms.

    The positions repeat chunk after chunk (each chunk is the same
    length), so the table is built once per device rate. ``history`` is
    how many samples of the previous chunk it reaches back into.
    """
    key = (int(source_rate), int(target_rate), int(samples_in),
           int(samples_out))
    plan = _RESAMPLE_PLANS.get(key)
    if plan is not None:
        return plan
    scale = target_rate / 16000.0
    passband = ANTIALIAS_PASS_HZ * scale
    stopband = min(ANTIALIAS_STOP_HZ * scale, source_rate / 2)
    width = max(stopband - passband, 1.0) / source_rate   # cycles/sample
    attenuation = ANTIALIAS_ATTENUATION_DB
    # Kaiser's design formulas for the length and the window's shape.
    half = int(np.ceil((attenuation - 7.95) / (14.36 * width) / 2))
    beta = 0.1102 * (attenuation - 8.7)
    cutoff = (passband + stopband) / 2 / source_rate
    history = 2 * half + 1

    step = samples_in / samples_out
    centres = (history - half) + np.arange(samples_out) * step
    base = np.floor(centres).astype(np.int64)
    indices = base[:, None] + np.arange(-half, half + 2)[None, :]
    offsets = centres[:, None] - indices
    inside = np.abs(offsets) <= half
    ratio = np.clip(offsets / half, -1.0, 1.0)
    window = np.where(
        inside, np.i0(beta * np.sqrt(1.0 - ratio ** 2)) / np.i0(beta), 0.0)
    weights = np.sinc(2 * cutoff * offsets) * window
    # Unity gain at every position, so silence stays silence and a held
    # level is not modulated by where between samples it is read.
    weights /= weights.sum(axis=1, keepdims=True)
    plan = (indices, weights.astype(np.float32), history)
    _RESAMPLE_PLANS[key] = plan
    return plan


class AudioRecorder:
    """Audio recording with Voice Activity Detection."""

    def __init__(self, config: Config, system_manager: SystemManager):
        """Initialize audio recorder.

        Args:
            config: Configuration object
            system_manager: System manager for notifications

        """
        self.config = config
        self.system_manager = system_manager

        # Initialize PyAudio with ALSA warning suppression.
        #
        # Never fatal. The import above is already guarded, so pyaudio can be
        # None here, and PyAudio() itself raises on a machine whose audio
        # stack will not initialise. Either way this used to abort the
        # recorder's construction and with it the whole daemon, so a sound
        # problem cost the user their tray icon and hotkeys as well as their
        # microphone. _check_pyaudio reports it per recording instead.
        self.pa = None
        self._warm_stream = None
        self._warm_device = None
        self._last_open_device = None
        # A device that proved itself dead: opened fine but delivered exact
        # digital zeros for a whole utterance. Avoided for the rest of the
        # session in favour of the platform default; the pin in Settings is
        # left alone (a muted mic unmutes, a wrong device does not fix
        # itself, and only the user can tell which it was).
        self._avoid_device: int | None = None
        self._avoided_at = float("-inf")
        self._devices_logged = False
        self._warm_chunk = None
        # What the device is actually running at. Equal to the configured
        # rate until a stream opens at something else, which is the usual
        # case on Windows: the arrays run at 48kHz and will not do 16.
        self._capture_rate = config.sample_rate
        self._capture_channels = 1
        self._warm_timer = None
        self._stream_lock = threading.Lock()
        # Another app (a Teams or Zoom call) is using the microphone: hold
        # nothing until it is done. See yield_microphone.
        self._yielded = False
        self._bluetooth_noted = False
        # Live low-SNR latch: once café/whisper conditions are seen mid-
        # dictation, stay on the rescue path for the rest of the utterance
        # (and the final pass re-checks the full clip retroactively).
        self._rescue_latched = False
        if pyaudio is None:
            log("[AUDIO] pyaudio is not installed; recording is unavailable")
            return
        try:
            with suppress_alsa_warnings():
                self.pa = pyaudio.PyAudio()
        except Exception as e:
            log(f"[AUDIO] could not initialise the audio system: {e}")

    def _new_vad(self):
        """A voice detector that has never heard anything before.

        webrtcvad adapts as it goes: each is_speech call folds the frame into
        a running estimate of what the room sounds like, and the answer it
        gives depends on everything it has been handed since it was built. One
        detector kept on the recorder meant every use inherited every earlier
        one - the same audio trimmed to 79 frames the first time a process
        saw it and 54 frames every time after, because by then the estimate
        had settled somewhere else. So the first dictation after launch kept
        noticeably more silence than the rest of the session, and a trim ran
        against whatever the auto-stop detector had made of the last
        recording.

        Everything that needs a detector makes its own here, so a recording
        is judged on its own audio and nothing else.
        """
        return webrtcvad.Vad(self.config.vad_mode)

    def _input_device_index(self):
        """Which input device to open, preferring WASAPI on Windows.

        PortAudio enumerates MME first on Windows, and an open() that names
        no device takes the default host API - so this was recording through
        an interface from 1991, which is slow to open and adds latency of its
        own. WASAPI is the modern path and the lowest one a user-mode
        application can reach; below it is the audio engine and kernel
        streaming, which need a driver.

        A device set explicitly in config wins on its best API: a saved
        MME, DirectSound or WDM-KS index is rematched to the same
        microphone on WASAPI; opening those backends hangs the settings
        meter and fails exclusive capture, and MME is quieter besides.

        No explicit device means the system default, and that means the
        microphone the OS was told to use - matched by name, on WASAPI -
        not whatever a host API happens to call its own default. Those
        two disagree on real machines, and trusting the API's answer is
        how "Default" recorded from something random.
        """
        if self.config.mic_device_index is not None:
            remapped = self._remap_configured_device(
                self.config.mic_device_index)
            if remapped is not None:
                avoided = getattr(self, "_avoid_device", None)
                if avoided is None or remapped != avoided:
                    return remapped
                log(f"[AUDIO] configured device {remapped} gave only "
                    f"digital silence last time; using the system "
                    f"default instead for now")
                # Fall through to the system-default pick below, so the
                # fallback is the modern path too, not MME by accident.
            # Gone, or unsupported with no twin. On Windows fall through
            # to the WASAPI pick; elsewhere the platform default.
            if sys.platform != "win32" or self.pa is None:
                return None
        if sys.platform != "win32" or self.pa is None:
            return None
        try:
            # The OS default first, by name, on its best API. Only when
            # that names nothing on offer do the fallbacks below run.
            by_name = default_capture_index(
                self._capture_devices(), self._os_default_name())
            if (by_name is not None
                    and by_name != getattr(self, "_avoid_device", None)):
                return self._use_device(by_name)
            for index in range(self.pa.get_host_api_count()):
                api = self.pa.get_host_api_info_by_index(index)
                if "wasapi" not in str(api.get("name", "")).lower():
                    continue
                device = api.get("defaultInputDevice", -1)
                # Trust the answer only if the device agrees it belongs to
                # this API, and go looking ourselves when it does not.
                #
                # PortAudio reports defaultInputDevice as a global index, and
                # on at least one machine the WASAPI entry named a WDM-KS
                # device - kernel streaming, exclusive to whatever already
                # holds the endpoint. It failed to open with "Unanticipated
                # host error" and capture fell back to the platform default,
                # which is MME: the same microphone several times quieter.
                #
                # Merely refusing the bad answer lands in that same fallback,
                # so it has to be replaced rather than dropped. The machine
                # that produced this had the right microphone sitting at
                # index 18 on the very API that had just misreported it.
                if device is None or device < 0 or not self._device_belongs_to(
                        device, index):
                    if device is not None and device >= 0:
                        log(f"[AUDIO] host API {api.get('name')} names device "
                            f"{device}, which is not one of its own")
                    replacement = self._first_input_on(index)
                    if replacement is None:
                        continue
                    log(f"[AUDIO] using WASAPI input device {replacement} "
                        f"instead")
                    device = replacement
                # The avoidance binds every path to a device, not just
                # the by-name pick above: handing the avoided device
                # back here would undo it on the very next recording.
                avoided = getattr(self, "_avoid_device", None)
                if avoided is not None and device == avoided:
                    other = self._first_input_on(index)
                    if other is None or other == avoided:
                        continue
                    device = other
                return self._use_device(device)
        except Exception as e:
            log(f"[AUDIO] could not pick a WASAPI device: {e}")
        return None

    def _use_device(self, device: int) -> int:
        """Log the rate a chosen device will run at, and hand it back.

        Its own rate: WASAPI shared mode captures only at the rate the
        device is configured for, and the recorder opens it there and
        converts. This used to ask PortAudio whether the device could do
        16kHz first - which on WASAPI activates an audio client - on every
        device pick, including the idle check every two seconds, to choose
        between two log lines; and the line it chose was wrong whenever the
        answer was yes, because the stream opened at the native rate anyway.
        """
        self._log_device_choice(device, self._native_rate(device))
        return device

    def _capture_devices(self) -> list[tuple[int, str, str]]:
        """(index, name, api_name) for every input on offer, or []."""
        if self.pa is None:
            return []
        devices = []
        try:
            count = self.pa.get_device_count()
            for i in range(count):
                try:
                    info = self.pa.get_device_info_by_index(i)
                    if int(info.get("maxInputChannels", 0)) <= 0:
                        continue
                    api = str(
                        self.pa.get_host_api_info_by_index(
                            info["hostApi"]).get("name", ""))
                    devices.append((i, str(info.get("name", "")), api))
                except Exception:
                    continue
        except Exception:
            return []
        return devices

    def _os_default_name(self) -> str:
        """The name the OS gives its default input, or "" if unreadable."""
        try:
            return str(
                self.pa.get_default_input_device_info().get("name", "")
                or "")
        except Exception:
            return ""

    def _remap_configured_device(self, index: int) -> int | None:
        """The best-API twin of ``index``, or None if it is gone.

        None means the configured row has vanished or has no usable
        twin, so the caller should pick the system default instead.
        Fail open (return ``index``) only when the audio system itself
        cannot be queried - better a saved device than silence.
        """
        if self.pa is None:
            return index
        try:
            devices = self._capture_devices()
            name = getattr(self.config, "mic_device_name", None)
            if not isinstance(name, str):
                name = None
            found = pinned_index(index, name, devices)
            if found is None:
                log(f"[AUDIO] the chosen microphone {name!r} is not connected; "
                    f"using the system default, not what is at index {index} now")
                return None
            if found != index:
                log(f"[AUDIO] the chosen microphone {name!r} moved from index "
                    f"{index} to {found}")
                index = found
            remapped = rematch_capture_index(index, devices)
            if remapped is None:
                log(f"[AUDIO] configured device {index} is unsupported "
                    f"or gone; picking the system default instead")
                return None
            if remapped != index:
                log(f"[AUDIO] configured device {index} has a better "
                    f"capture path; using {remapped}")
            return remapped
        except Exception as e:
            log(f"[AUDIO] could not check configured device {index}: {e}")
            return index

    def _first_input_on(self, host_api: int) -> int | None:
        """An input device served by this host API, or None.

        Prefers the one carrying the same name as the system default input,
        so the microphone Windows was told to use is the one reached - just
        through WASAPI rather than through MME. Falling back to whichever
        input comes first would otherwise be a coin toss between a headset
        and a webcam.
        """
        try:
            default_name = str(
                self.pa.get_default_input_device_info().get("name", ""))
        except Exception:
            default_name = ""

        first = None
        try:
            for index in range(self.pa.get_device_count()):
                try:
                    info = self.pa.get_device_info_by_index(index)
                    if int(info.get("hostApi", -1)) != host_api:
                        continue
                    if int(info.get("maxInputChannels", 0)) <= 0:
                        continue
                except Exception:
                    continue
                if first is None:
                    first = index
                if _same_device(str(info.get("name", "")), default_name):
                    return index
        except Exception:
            return first
        return first

    def _device_belongs_to(self, device: int, host_api: int) -> bool:
        """Whether `device` is really served by `host_api`.

        Fails open: only a device that positively names a different host API
        is rejected. This is a sanity check on one implausible answer, not a
        licence to discard a working microphone because PortAudio declined to
        describe it.
        """
        try:
            reported = int(self.pa.get_device_info_by_index(device)["hostApi"])
        except Exception:
            return True
        return reported == host_api

    def _native_rate(self, device: int | None) -> int:
        """The rate this device actually runs at, for capturing at it.

        Asking a device for 16kHz it does not have meant falling back to the
        platform default through MME, and MME's conversion of the same
        microphone is markedly quieter: measured on an AMD array, 429 peak
        against 1579 at its native 48kHz - the same room, seconds apart.
        That gap is the difference between whisper hearing a sentence and
        returning nothing.
        """
        if device is None:
            return self.config.sample_rate
        try:
            info = self.pa.get_device_info_by_index(device)
            rate = int(info.get("defaultSampleRate") or 0)
            return rate if rate > 0 else self.config.sample_rate
        except Exception:
            return self.config.sample_rate

    def _native_channels(self, device: int | None) -> int:
        """How many channels to open this device with: its own, on WASAPI.

        PortAudio 19.7.0's WASAPI driver cannot give a blocking reader mono
        from a stereo endpoint. Opening one channel on a device Windows runs
        in stereo makes OpenStream install a stereo-to-mono mixer - and
        ReadStream, the blocking path this recorder reads through, never
        calls it. The interleaved left/right samples come back as if they
        were one channel: the voice at half speed, cut up where its
        bookkeeping of what was consumed goes wrong, at a perfectly normal
        level. Every model then transcribes nonsense from a microphone that
        meters fine (issue #26: a USB headset, every model, from the day
        recording moved onto WASAPI).

        So a WASAPI device is opened with the channels it really has and
        mixed down here, where it is tested. Everything else - MME, ALSA,
        the platform default - converts to mono correctly and keeps 1.
        """
        if device is None or self.pa is None:
            return 1
        try:
            info = self.pa.get_device_info_by_index(device)
            api = str(self.pa.get_host_api_info_by_index(
                info["hostApi"]).get("name", ""))
            if "wasapi" not in api.lower():
                return 1
            channels = int(info.get("maxInputChannels") or 1)
        except Exception:
            return 1
        return max(1, min(channels, MAX_CAPTURE_CHANNELS))

    def _to_mono(self, data: bytes, channels: int) -> bytes:
        """Interleaved int16 frames, down to one channel.

        Averaged when the channels carry the voice alike (a stereo array, a
        stereo endpoint duplicating one mic). When one is far quieter - a
        two-input interface with one microphone plugged in, a headset that
        puts the mic on the left only - averaging halved the voice (-6dB)
        and added the dead input's hiss; then the live channel alone is
        used. Decided on the channels' running energy, so it does not flip
        from one chunk to the next.
        """
        if channels <= 1 or not data:
            return data
        samples = np.frombuffer(data, dtype=np.int16)
        usable = samples.size - samples.size % channels
        if usable <= 0:
            return b""
        frames = samples[:usable].reshape(-1, channels).astype(np.int32)
        energy = (frames.astype(np.float64) ** 2).mean(axis=0)
        running = getattr(self, "_channel_energy", None)
        if running is None or len(running) != channels:
            running = energy
        else:
            running = 0.9 * running + 0.1 * energy
        self._channel_energy = running
        loudest = int(np.argmax(running))
        others = np.delete(running, loudest)
        if running[loudest] > MONO_PICK_RATIO * max(float(others.max()), 1.0):
            return frames[:, loudest].astype(np.int16).tobytes()
        mixed = frames.mean(axis=1)
        return np.round(mixed).astype(np.int16).tobytes()

    def _log_device_choice(self, device: int, rate: int) -> None:
        # Idle identity checks run every two seconds. They do not open a
        # stream, and must not evict dictation evidence from the report.
        choice = (device, rate, self.config.sample_rate)
        if choice == getattr(self, "_logged_device_choice", None):
            return
        self._logged_device_choice = choice
        conversion = (f", converting to {self.config.sample_rate}Hz"
                      if rate != self.config.sample_rate else "")
        log(f"[AUDIO] using WASAPI input {self._device_name(device)} "
            f"(index {device}) @ {rate}Hz{conversion}")

    def _resample(self, data: bytes, source_rate: int, samples_out: int) -> bytes:
        """Convert captured audio to the rate whisper is given.

        A real low-pass first, then the rate change. What lies above half
        the target rate (8kHz) cannot survive the change, and anything
        left of it folds back into the speech band as a false tone: a
        sibilant at 12kHz comes out at 4kHz. Averaging three samples, which
        is what this used to do, passed 10kHz through at -6dB - straight
        onto 6kHz - and already dulled 7.5kHz by 3dB, which is where the
        model tells "s" from "f" from "th". Every Windows capture runs
        through here: WASAPI hands over the device's own rate, 48kHz on
        almost every microphone.

        Chunk to chunk the filter carries its history, so a 30ms boundary
        is not a seam (see _resample_plan for the filter itself). The output length is given rather than derived,
        because the frames downstream have to line up: webrtcvad accepts
        only whole 10, 20 or 30ms frames and rejects anything a sample
        short.
        """
        target = self.config.sample_rate
        if source_rate == target or not data:
            return data
        samples = np.frombuffer(data, dtype=np.int16)
        if samples.size == 0:
            return data
        if source_rate < target:
            # Nothing above the target's band to remove: interpolate only -
            # from the previous chunk's last sample, so the step between two
            # chunks is interpolated like any other. Each chunk on its own
            # left that step out and stretched the chunk to cover it: a jump
            # every 30ms, a 33Hz buzz on an 8kHz Bluetooth headset's voice.
            state = getattr(self, "_upsample_state", None)
            previous = (state[1] if state is not None and state[0] == source_rate
                        else float(samples[0]))
            joined = np.concatenate([[previous], samples.astype(np.float32)])
            positions = (np.arange(samples_out) + 1) * (samples.size / samples_out)
            converted = np.interp(positions, np.arange(joined.size), joined)
            self._upsample_state = (source_rate, float(samples[-1]))
            return np.clip(np.round(converted), -32768, 32767).astype(
                np.int16).tobytes()

        indices, weights, reach = _resample_plan(
            source_rate, target, samples.size, samples_out)
        state = getattr(self, "_resample_state", None)
        if state is None or state[0] != source_rate or state[1].size != reach:
            history = np.zeros(reach, dtype=np.float32)
        else:
            history = state[1]
        joined = np.concatenate([history, samples.astype(np.float32)])
        self._resample_state = (source_rate, joined[-reach:])
        converted = (joined[indices] * weights).sum(axis=1)
        return np.clip(converted, -32768, 32767).astype(np.int16).tobytes()

    def _reset_resampler(self) -> None:
        """Forget the last recording's tail: a new one starts from quiet."""
        self._resample_state = None
        self._upsample_state = None

    def _note_capture_result(self, frames: list, duration_s: float) -> None:
        """Learn from a finished capture.

        A pinned device delivering bit-exact zeros for a whole utterance
        is avoided for the rest of the session in favour of the system
        default; the system default itself is never avoided. Avoidance is
        gated on exact silence (peak == 0), never mere quiet: a live mic
        in a silent room still reads noise floor above zero, while a
        muted mic or a device node handing nothing back reads exactly 0.

        The stream that delivered it is dropped on a wider gate, though:
        anything under DEAD_PEAK - what Boost voice already calls a muted
        or dead input - is not held warm for the next press, pinned or
        default, avoided or not. A fresh open of the same device is a
        new WASAPI client, which is what revives a stream Windows
        stopped feeding; a quiet room that merely read low costs one
        cold open, and its device keeps its pin. Short captures (<1s)
        never count - cold opens start with transients. A capture at or
        above DEAD_PEAK forgives: it clears the avoidance, so an unmuted
        mic restores its own pin; a hiss under it does not.
        """
        try:
            if not frames:
                return
            peak, _ = self._loudness(frames)
            if peak >= DEAD_PEAK:
                avoided = getattr(self, "_avoid_device", None)
                if avoided is None:
                    return
                used = (getattr(self, "_last_open_device", None)
                        or (None, "default"))[0]
                # Sound from the stand-in says nothing about the device it
                # stands in for: forgiving on it went back to a dead
                # microphone, and lost that dictation, every other press.
                # Tried again now and then, for one that was only muted.
                if (used == avoided or time.monotonic() - getattr(
                        self, "_avoided_at", float("-inf")) > AVOID_RETRY_S):
                    self._avoid_device = None
                    log("[AUDIO] configured device restored for the next "
                        "recording")
                return
            if duration_s < 1.0:
                return
            device, name = getattr(
                self, "_last_open_device", None) or (None, "default")
            if peak == 0 and (device is None or getattr(
                    self.config, "mic_device_index", None) is None):
                # System default is never avoided. The same silence from
                # a mic the user pinned means that device is dead; from
                # the system default it means a muted mic, and quietly
                # recording from a different one next time is a surprise,
                # not a recovery. Say so and keep the promise.
                log("[AUDIO] the default input delivered only digital "
                    "silence — check the OS default microphone and mute "
                    "switches")
            elif peak == 0:
                if getattr(self, "_avoid_device", None) == device:
                    # Already avoided; still not held ready below.
                    pass
                else:
                    self._avoid_device = device
                    self._avoided_at = time.monotonic()
                    log(f"[AUDIO] {name} (index {device}) delivered "
                        f"{duration_s:.1f}s of digital silence — avoiding "
                        f"it for now, next recording uses the default input")
            else:
                log(f"[AUDIO] {name} delivered only digital silence "
                    f"(peak {peak}) over {duration_s:.1f}s — not holding "
                    f"its stream ready for the next recording")
            # Whatever the device, this stream is not held ready. A warm
            # stream is reused without choosing a device again, so the one
            # that just proved dead would be handed to every later press.
            self.drop_warm_stream()
        except Exception as e:
            log(f"[AUDIO] silence check failed: {e}")

    def _hardware_snapshot(self, pa) -> tuple | None:
        """(default input name, offered input names) from one instance."""
        try:
            default = pa.get_default_input_device_info()
            offered = set()
            for index in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(index)
                if info.get("maxInputChannels"):
                    offered.add(str(info.get("name")))
            return (str(default.get("name")), frozenset(offered))
        except Exception:
            return None

    def input_signature(self):
        """Identity of the capture device we would open right now.

        A (chosen, default, offered) triple: the resolved device index (or
        None for the platform default), the OS default input's name, and
        the names of every input on offer. The daemon fingerprints this to
        notice a plugged-in microphone that became the default. Cheap
        PortAudio queries, no stream opened. None when audio is down.
        """
        if self.pa is None:
            return None
        try:
            snapshot = self._hardware_snapshot(self.pa)
            if snapshot is None:
                return None
            default_name, offered = snapshot
            try:
                chosen = self._input_device_index()
            except Exception:
                chosen = None
            return (chosen, default_name, offered)
        except Exception:
            return None

    def drop_warm_stream(self) -> None:
        """Forget a kept-warm capture stream, releasing the microphone.

        The warm stream is bound to the device it was opened on; after an
        input switch it would keep recording from the old microphone. Only
        called while idle, never mid-recording.
        """
        with self._stream_lock:
            stream, self._warm_stream = self._warm_stream, None
            self._warm_timer = None
            self._warm_device = None
        if stream is not None:
            log("[AUDIO] dropping the warm stream after an input switch")
            self._close_stream(stream)

    def _device_name(self, device: int | None) -> str:
        """Human name for a device index, for log lines. Never raises."""
        if device is None:
            return "default"
        try:
            if self.pa is None:
                return f"device {device}"
            return str(self.pa.get_device_info_by_index(device).get(
                "name", f"device {device}"))
        except Exception:
            return f"device {device}"

    def log_input_devices(self) -> None:
        """List the capture devices once, with the one we would choose marked.

        A recording that returns silence is almost always the wrong device
        rather than a broken microphone, and there was no way to tell which
        device was being used, let alone what else was on offer. Logged once
        per process: it is for reading in a report, not a running commentary.
        """
        if self._devices_logged or self.pa is None:
            return
        self._devices_logged = True
        try:
            chosen = self._input_device_index()
            default = self.pa.get_default_input_device_info()
            log(f"[AUDIO] default input: [{default['index']}] "
                f"{default['name']} @ {int(default['defaultSampleRate'])}Hz")
            for index in range(self.pa.get_device_count()):
                info = self.pa.get_device_info_by_index(index)
                if not info.get("maxInputChannels"):
                    continue
                api = self.pa.get_host_api_info_by_index(info["hostApi"])["name"]
                mark = " <- using" if index == chosen else ""
                log(f"[AUDIO]   [{index}] {info['name']} "
                    f"({api}, {int(info['defaultSampleRate'])}Hz){mark}")
        except Exception as e:
            log(f"[AUDIO] could not list input devices: {e}")

    def _open_input_stream(self, chunk: int):
        """Open a capture stream, reusing a warm one when there is one.

        Opening is the whole delay between pressing the hotkey and the
        microphone being live. Keeping the stream around means a second
        dictation starts immediately; it is released after
        MIC_KEEP_WARM_SECONDS so the microphone-in-use indicator does not
        stay lit, and so nothing else is kept out of the device.
        """
        # Fresh per attempt: a failed open must not leave the previous
        # recording's device behind to take the blame for this one's
        # silence. The warm-reuse path below restores its own.
        self._last_open_device = None
        self._read_failed = False
        with self._stream_lock:
            warm = self._warm_stream
            if (warm is not None and getattr(warm, "native_aec", False) is True
                    and (not self._wants_native_echo()
                         or getattr(warm, "leave_level", None)
                         != (getattr(self.config, "smart_voice_amplification",
                                     True) is True))):
                # Echo cancelling, or Boost voice, was switched since: the
                # communications stream was opened for the old settings.
                self._warm_stream = None
                self._close_stream(warm)
                warm = None
            if warm is not None and self._warm_chunk == chunk:
                self._warm_stream = None
                try:
                    if not warm.is_active():
                        warm.start_stream()
                    self._last_open_device = self._warm_device
                    log(f"[AUDIO] reused a warm capture stream "
                        f"({self._device_name(self._warm_device)})")
                    return warm
                except Exception as e:
                    log(f"[AUDIO] warm stream unusable: {e}")
                    self._close_stream(warm)

        return self._open_fresh_stream(chunk)

    def _open_fresh_stream(self, chunk: int, start: bool = True):
        """Open a capture stream from nothing: choose the device, then open it.

        `start=False` initialises the stream without capturing, which is all
        priming wants - the cost of a cold open is in activating the
        endpoint, and an unstarted stream does not light the microphone-in-use
        indicator.
        """
        extra = {} if start else {"start": False}
        self.log_input_devices()
        device = self._input_device_index()
        capture_rate = self._native_rate(device)
        channels = self._native_channels(device)
        name = self._device_name(device)
        native = self._open_native_echo(device, name, start)
        if native is not None:
            self._tag_stream(native, self.config.sample_rate, 1)
            self._last_open_device = (device, name)
            return native
        log(f"[AUDIO] opening input {name} "
            f"{'' if device is None else f'(index {device}) '}"
            f"@ {capture_rate}Hz"
            f"{f', {channels} channels mixed to mono' if channels > 1 else ''}")
        first_error = None
        for rate, count in self._open_attempts(device, capture_rate, channels):
            try:
                with suppress_alsa_warnings():
                    stream = self.pa.open(
                        format=pyaudio.paInt16,
                        channels=count,
                        rate=rate,
                        input_device_index=device,
                        input=True,
                        frames_per_buffer=self._capture_frames(chunk, rate),
                        **extra,
                    )
            except Exception as e:
                if first_error is None:
                    first_error = e
                    if device is None:
                        raise
                continue
            if (rate, count) != (capture_rate, channels):
                log(f"[AUDIO] {name} would not open at {capture_rate}Hz "
                    f"({first_error}); opened at {rate}Hz, {count} channel(s)")
            self._tag_stream(stream, rate, count)
            if rate != self.config.sample_rate:
                log(f"[AUDIO] capturing at {rate}Hz, converting to "
                    f"{self.config.sample_rate}Hz")
            self._last_open_device = (device, name)
            return stream
        # Whatever the reason, a chosen device must never be the thing that
        # stops a recording. The platform default is what worked before any
        # of this and is always the fallback.
        log(f"[AUDIO] input device {device} would not open ({first_error}); "
            f"falling back to the default device")
        self._last_open_device = (None, self._device_name(None))
        with suppress_alsa_warnings():
            stream = self.pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.config.sample_rate,
                input_device_index=None,
                input=True,
                frames_per_buffer=chunk,
                **extra,
            )
        self._tag_stream(stream, self.config.sample_rate, 1)
        return stream

    def _open_attempts(self, device, rate: int, channels: int):
        """The formats to try a chosen device at, its reported one first.

        PortAudio reads a device's rate once, when it starts. Changing the
        microphone's format in Sound settings (48kHz to 44.1kHz) - or a
        driver update doing it - made the open fail with an invalid sample
        rate, and the fallback was the MME default: possibly another
        microphone, and a quieter path to the same one. The rates a
        microphone runs at, with its own channel count and then one, come
        before giving up on it.
        """
        attempts = [(rate, channels)]
        if device is None:
            return attempts
        for other in (48000, 44100, 32000, 16000, 96000):
            for count in dict.fromkeys((channels, 1)):
                if (other, count) not in attempts:
                    attempts.append((other, count))
        return attempts

    def _tag_stream(self, stream, rate: int, channels: int) -> None:
        """Remember the format a stream was opened at, on the stream.

        On the recorder alone it was whatever the last open on any thread
        wrote: a prime opening a 16kHz mono stream while a recording opened
        48kHz stereo left the recording reading its stereo stream as mono
        16kHz (issue #26's garbage again), and a warm stream reused later
        kept whatever the last fresh open had set.
        """
        self._capture_rate = rate
        self._capture_channels = channels
        try:
            stream.whisper_flow_format = (rate, channels)
        except Exception:
            pass

    def _stream_format(self, stream) -> tuple[int, int]:
        tagged = getattr(stream, "whisper_flow_format", None)
        if (isinstance(tagged, tuple) and len(tagged) == 2
                and all(isinstance(v, int) for v in tagged)):
            return tagged
        return (getattr(self, "_capture_rate", self.config.sample_rate),
                getattr(self, "_capture_channels", 1))

    def _wants_native_echo(self) -> bool:
        return (sys.platform == "win32"
                and getattr(self.config, "echo_cancellation", False) is True)

    def _open_native_echo(self, device, name: str, start: bool = True):
        """On Windows, the microphone as a communications stream, whose echo
        the audio engine cancels (aec_win.py) - or None, and PortAudio with
        echo.py's own canceller. A microphone found without echo cancelling
        of its own is not asked again this session."""
        if not self._wants_native_echo():
            return None
        key = name if device is not None else None
        leave_level = getattr(self.config, "smart_voice_amplification",
                              True) is True
        # And by Boost voice: with it on, a microphone may be refused for
        # suppression it cannot switch off, which is no reason to refuse it
        # once Boost voice is off.
        tried = self.__dict__.setdefault("_no_native_echo", {})
        until = tried.get((key, leave_level))
        if until is not None and time.monotonic() < until:
            return None
        try:
            from . import aec_win
            stream = aec_win.CommsCapture(
                self.config.sample_rate,
                wanted_name=key, same=_same_device, start=start,
                leave_level=leave_level)
        except Exception as e:
            tried[(key, leave_level)] = (
                time.monotonic() + self._native_echo_retry(key, e))
            log(f"[AUDIO] Windows echo cancelling unavailable on {name} "
                f"({e}); using the app's own")
            return None
        tried.pop((key, leave_level), None)
        return stream

    def _native_echo_retry(self, key, error) -> float:
        """How long before a refused microphone is asked again, in seconds.

        A microphone with no echo cancelling of its own will not grow one:
        never, for the one the user picked. The default is a different
        microphone once the user changes it in Windows, so that is asked
        again after a while. Anything else - the device busy in another
        app's exclusive mode, an endpoint not yet ready after waking or
        being plugged in - is passing, and used to switch Windows' echo
        cancelling off for the whole session; it is tried again soon, and
        only a run of failures puts it off for longer.
        """
        from . import aec_win
        if isinstance(error, aec_win.NoNativeEcho):
            return NATIVE_ECHO_DEFAULT_RETRY_S if key is None else float("inf")
        fails = self.__dict__.setdefault("_native_echo_fails", {})
        fails[key] = fails.get(key, 0) + 1
        return NATIVE_ECHO_RETRY_S * (2 ** min(fails[key] - 1, 6))

    def _mic_hot(self) -> bool:
        """Whether the microphone is to be kept initialised between recordings.

        `is True`, not truthiness: a config that is not a real one (a test's
        stand-in) answers every attribute with something truthy, and must not
        turn this on by accident.
        """
        return (getattr(self.config, "keep_mic_hot", False) is True
                and (sys.platform == "win32" or HOT_MIC_ANYWHERE))

    def prime(self) -> None:
        """Do a first open's cold work now, so the first press does not.

        The first capture stream a process opens pays for everything the
        later ones do not: PortAudio's device scan reaching WASAPI, the
        endpoint being activated, the format probes that choose a device.
        On Windows that was the whole wait between the first hotkey press of
        a session and the microphone being live. Doing it once at startup,
        off the hotkey path, leaves the first press with only the cheap part.

        Opened and closed at once, never started: nothing is captured and
        the microphone indicator stays dark. Holds the stream lock, so a
        press that arrives meanwhile waits for the open it would have made
        itself rather than racing it. Never raises.
        """
        with _AUDIO_SYSTEM_LOCK:    # not while a rescan rebuilds the system
            self._prime_locked()

    def _prime_locked(self) -> None:
        if pyaudio is None or self.pa is None:
            return
        if getattr(self, "_capturing", False):
            return                  # a recording is using it; it keeps the stream
        if getattr(self, "_yielded", False):
            return                  # another app has it; see yield_microphone
        try:
            # Not even opened for a moment: that alone flips a Bluetooth
            # headset into hands-free mode.
            if not self._holdable((self._input_device_index(), None)):
                return
        except Exception:
            pass
        started = time.monotonic()
        try:
            chunk = int(self.config.sample_rate * self.config.frame_ms / 1000)
            previous = None
            with self._stream_lock:
                if self._warm_stream is not None:
                    return          # a recording got there first
                stream = self._open_fresh_stream(chunk, start=False)
                if self._mic_hot():
                    # Kept, initialised and stopped: the first press then only
                    # has to start it. Stored before the lock is let go: a
                    # press waiting on it would otherwise find the slot empty
                    # in the gap and open a second, cold, stream itself.
                    previous = self._store_warm_locked(
                        stream, chunk, getattr(self, "_last_open_device", None))
                    stream = None
            self._close_stream(previous)
            self._close_stream(stream)      # not hot: opened only to warm up
            log(f"[AUDIO] primed the capture path in "
                f"{(time.monotonic() - started) * 1000:.0f}ms"
                f"{' and holding it ready' if self._mic_hot() else ''}")
        except Exception as e:
            log(f"[AUDIO] could not prime the capture path: {e}")

    def _keep_stream_warm(self, stream, chunk: int) -> None:
        """Hold a finished stream open briefly, then let the microphone go."""
        if stream is None:
            return
        if getattr(self, "_read_failed", False):
            # It could not be read from. Holding it would hand the same
            # broken stream to every later press.
            self._read_failed = False
            log("[AUDIO] the capture stream failed; not keeping it")
            self._close_stream(stream)
            return
        try:
            stream.stop_stream()
        except Exception:
            self._close_stream(stream)
            return
        self._store_warm(stream, chunk)

    def _store_warm(self, stream, chunk: int) -> None:
        """Hold an initialised, stopped stream for the next recording."""
        with self._stream_lock:
            previous = self._store_warm_locked(
                stream, chunk, getattr(self, "_last_open_device", None))
        self._close_stream(previous)

    def _device_label(self, device) -> str:
        """The real name of an opened device, the default included."""
        index = device[0] if isinstance(device, tuple) else device
        if index is not None:
            return self._device_name(index)
        try:
            return str(self.pa.get_default_input_device_info().get("name", ""))
        except Exception:
            return ""

    def _holdable(self, device) -> bool:
        """Whether a stream on `device` may be kept open between dictations."""
        if getattr(self, "_yielded", False):
            return False
        name = self._device_label(device)
        if self._is_bluetooth(device, name):
            if not getattr(self, "_bluetooth_noted", False):
                self._bluetooth_noted = True
                log(f"[AUDIO] {name} is a Bluetooth headset microphone; not "
                    f"holding it between dictations (it would keep the "
                    f"headset in hands-free mode)")
            return False
        return True

    def _is_bluetooth(self, device, name: str) -> bool:
        """Whether `device` is a Bluetooth microphone: by its name, or on
        Windows by the bus it is on. Asked once per name; Windows' answer
        takes a few COM calls and does not change for a device."""
        if _BLUETOOTH_MIC.search(name):
            return True
        if sys.platform != "win32":
            return False
        known = self.__dict__.setdefault("_bluetooth_by_name", {})
        if name not in known:
            index = device[0] if isinstance(device, tuple) else device
            try:
                from . import aec_win
                found = aec_win.capture_is_bluetooth(
                    name if index is not None else None, _same_device)
            except Exception as e:
                log(f"[AUDIO] could not check whether {name} is Bluetooth: {e}")
                found = None
            known[name] = found is True
        return known[name]

    def yield_microphone(self) -> None:
        """Let go of the held stream while another app uses the microphone.

        Shared-mode capture does not block anyone, but a meeting is no time
        to be holding the microphone for nothing. Dictation still works; it
        opens the microphone fresh. Never raises.
        """
        with self._stream_lock:
            self._yielded = True
            stream, self._warm_stream = self._warm_stream, None
            if self._warm_timer is not None:
                self._warm_timer.cancel()
                self._warm_timer = None
            self._warm_device = None
        self._close_stream(stream)

    def reclaim_microphone(self) -> None:
        """The other app is done: hold the microphone ready again."""
        self._yielded = False
        self.prime()

    def _store_warm_locked(self, stream, chunk: int, device):
        """Store the warm stream; the caller holds _stream_lock and closes
        what this returns, the stream it replaced."""
        if not self._holdable(device):
            self._close_stream(stream)
            return None
        previous, self._warm_stream = self._warm_stream, stream
        self._warm_chunk = chunk
        # Bound to the device it was opened on: reusing it later must
        # record from the same microphone, and a device switch must
        # know what to throw away.
        self._warm_device = device
        if self._warm_timer is not None:
            self._warm_timer.cancel()
            self._warm_timer = None
        # Hot: no timer, held until it is dropped for a device change.
        if not self._mic_hot():
            self._arm_release_timer(stream)
        return previous

    def _arm_release_timer(self, stream) -> None:
        """Let go of the microphone after MIC_KEEP_WARM_SECONDS idle.

        Caller holds _stream_lock.

        The timer carries the stream it was scheduled for. Cancelling a timer
        that has already begun firing does nothing, and without the identity
        check that stale firing would close the stream a newer recording just
        stored here, and clobber the new timer's bookkeeping with it.
        """
        self._warm_timer = threading.Timer(
            MIC_KEEP_WARM_SECONDS, self._release_warm_stream, args=(stream,))
        self._warm_timer.daemon = True
        self._warm_timer.start()

    def _release_warm_stream(self, expected=None) -> None:
        with self._stream_lock:
            if expected is not None and self._warm_stream is not expected:
                return  # a newer recording has already taken the warm slot
            stream, self._warm_stream = self._warm_stream, None
            self._warm_timer = None
            self._warm_device = None
        if stream is not None:
            log("[AUDIO] releasing the microphone after idle")
            self._close_stream(stream)

    def _reopen_capture(self, stream, chunk: int):
        """A fresh stream for one that has stopped reading, mid-recording.

        Sleep and resume, a Bluetooth microphone reconnecting, a USB one
        re-enumerated, a warm stream whose device went away while it was
        held: WASAPI says AUDCLNT_E_DEVICE_INVALIDATED and that stream never
        reads again. The recording used to retry it until it gave up, and
        what was said was lost; a fresh open finds the device again (or the
        new default), and the recording carries on. None when it cannot.
        """
        log("[AUDIO] the microphone stopped delivering; opening it again")
        self._close_stream(stream)
        try:
            fresh = self._open_fresh_stream(chunk)
        except Exception as e:
            log(f"[AUDIO] could not open the microphone again: {e}")
            return None
        self._read_failed = False
        return fresh

    @staticmethod
    def _close_stream(stream) -> None:
        if stream is None:
            return
        try:
            stream.close()
        except Exception:
            pass

    def _capture_frames(self, chunk: int, capture_rate: int) -> int:
        """How many frames to read to yield `chunk` at whisper's rate."""
        if capture_rate == self.config.sample_rate:
            return chunk
        return max(1, int(round(chunk * capture_rate / self.config.sample_rate)))

    def _read_audio_with_timeout(self, stream, chunk):
        """Read one chunk, at whisper's rate whatever the device runs at.

        The conversion belongs here so that everything downstream - the
        voice detector, the level file, the wav - keeps seeing the rate it
        was written for.
        """
        capture_rate, channels = self._stream_format(stream)
        try:
            self._note_stall()
            data = stream.read(self._capture_frames(chunk, capture_rate),
                               exception_on_overflow=False)
            data = self._to_mono(data, channels)
        except Exception as e:
            log(f"Audio read error: {e}")
            # Remembered, so a stream that failed to read is closed instead of
            # being put back as the warm one - and, held hot with no idle
            # timer, reused by every later press.
            self._read_failed = True
            return None
        try:
            return self._resample(data, capture_rate, chunk)
        except Exception as e:
            # Never let conversion be the thing that ends a recording; the
            # raw audio is wrong-rated but present.
            log(f"[AUDIO] could not convert {capture_rate}Hz audio: {e}")
            return data

    def _note_stall(self) -> None:
        """Log when the capture loop came back to the microphone late.

        A read waits for the next frame, 30ms; a loop that took far longer
        to get back to it was held up - by the CPU, the GIL, a slow level
        write - and the pill's bars stop and then jump. "The waveform slows
        down" needs this in the log to be told apart from a slow pill.
        """
        now = time.monotonic()
        last = getattr(self, "_last_read_at", None)
        self._last_read_at = now
        if last is None:
            return
        gap = now - last
        if gap < CAPTURE_STALL_S:
            return
        count = getattr(self, "_stalls", 0) + 1
        self._stalls = count
        if count <= CAPTURE_STALLS_LOGGED:
            log(f"[AUDIO] the capture loop was held up {gap * 1000:.0f}ms "
                f"before a read"
                f"{' (no more of these logged this recording)' if count == CAPTURE_STALLS_LOGGED else ''}")

    @staticmethod
    def _frame_is_digital_silence(buf: bytes) -> bool:
        """Whether one captured frame is digital silence, not a quiet room.

        The mean-absolute test _skip_cold_open_silence already uses: a
        live microphone's noise floor sits above DIGITAL_SILENCE_LEVEL,
        while a stream handing back nothing - exact zeros, or zeros with
        a stray sample of dither in them - sits under it. Counting only
        bit-exact zeros (`any(buf)`) let one stray nonzero sample per
        frame make a dead stream look alive for a whole dictation.
        """
        if not buf:
            return True
        try:
            samples = np.frombuffer(buf, dtype=np.int16)
            if samples.size == 0:
                return True
            return bool(np.abs(samples.astype(np.float64)).mean()
                        < DIGITAL_SILENCE_LEVEL)
        except Exception:
            return not any(buf)

    @staticmethod
    def _loudness(frames: list) -> tuple[int, int]:
        """Peak and mean amplitude of a recording, 0-32767.

        Distinguishes "the user said nothing" from "the microphone handed us
        silence", which look identical once whisper reports blank audio and
        are entirely different problems - the first is nothing to fix, the
        second is the wrong capture device.
        """
        if not frames:
            return 0, 0
        try:
            samples = np.frombuffer(b"".join(frames), dtype=np.int16)
            if samples.size == 0:
                return 0, 0
            return (peak_of(samples),
                    int(np.abs(samples.astype(np.int32)).mean()))
        except Exception:
            return 0, 0

    @staticmethod
    def _before_cancelling(aec, stream):
        """How loud the frame just handed back was before echo cancelling -
        the app's own canceller's input, or the plain meter Windows' stream
        keeps beside it - or None where nothing is cancelling."""
        if getattr(stream, "native_aec", False) is True:
            # Before both cancellers: the meter beside Windows' call.
            value = getattr(stream, "raw_rms", None)
        elif aec is not None:
            value = getattr(aec, "in_rms", None)
        else:
            return None
        # Cancelling, but no reading for this frame: UNMEASURED keeps the
        # two files one value per frame, so the pill's bars stay paired.
        return (float(value) if isinstance(value, (int, float))
                and not isinstance(value, bool) else UNMEASURED)

    def _write_level(self, level_file: str | None, buf: bytes,
                     before: float | None = None):
        """Write audio level to the level file for HUD visualization.

        Args:
            level_file: Path to level file, or None
            buf: Audio frame bytes
            before: The frame's level before echo cancelling, when there was
                any; it goes beside the level file (ECHO_SUFFIX) for the pill
                to draw behind the bars, one value per frame either way.

        """
        if not level_file:
            return
        try:
            samples = np.frombuffer(buf, dtype=np.int16)
            if samples.size < 1:
                return
            rms = int(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
            _append_level(level_file, rms)
            if before is not None and before != UNMEASURED:
                tally = self.__dict__.setdefault("_echo_tally", [0, 0.0, 0.0])
                tally[0] += 1
                tally[1] += float(before) ** 2
                tally[2] += float(rms) ** 2
            if before is not None:
                _append_level(level_file + ECHO_SUFFIX,
                              rms if before == UNMEASURED else
                              max(rms, int(before)))
        except Exception:
            # Level reporting is cosmetic; never let it break a recording.
            pass

    def record_push_to_talk(self, *args, **kwargs):
        """Record until the stop event; see _record_push_to_talk.

        Marks the recorder as capturing for the whole of it, so a device
        rescan or a priming open cannot swap the audio system underneath.
        """
        with _AUDIO_SYSTEM_LOCK:        # never in the middle of a rescan
            self._capturing = True
        self._reset_resampler()
        _raise_capture_priority()
        try:
            return self._record_push_to_talk(*args, **kwargs)
        finally:
            self._capturing = False

    def _record_push_to_talk(
        self,
        stop_key: str,
        stop_event=None,
        level_file: str | None = None,
        on_tick=None,
        tick_seconds: float = 1.0,
        on_ready=None,
        max_duration: float | None = None,
    ) -> str | None:
        """Record audio with push-to-talk functionality.

        Args:
            stop_key: Key combination to stop recording (for display only)
            stop_event: Threading event to stop recording
            level_file: Path to write audio levels for HUD visualization
            on_tick: Called with a snapshot of the frames so far, roughly every
                tick_seconds, so live transcription can run alongside. It must
                return immediately - it is on the capture loop.
            tick_seconds: How often to hand out a snapshot
            on_ready: Called once the microphone is actually capturing. The
                overlay is shown from here rather than before, because the
                user treats it as "speak now" - and opening a capture stream
                on Windows takes long enough that words spoken against the
                old, earlier overlay were simply not recorded.
            max_duration: Hard cap in seconds; defaults to the configured
                maximum recording duration. The recording stops there and
                is transcribed, rather than running on into lengths the
                transcription worker refuses outright.

        Returns:
            Path to the recorded audio file, or None if cancelled

        """
        if not self._check_pyaudio():
            return None

        # Create temporary file
        fd, output_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        frame_len = int(self.config.sample_rate * self.config.frame_ms / 1000)
        chunk = frame_len
        # Fresh SNR state every dictation (HUD = speak now on this clip).
        self._reset_snr_latch()

        try:
            opened_at = time.monotonic()
            stream = self._open_input_stream(chunk)

            log(f"[AUDIO] capture stream open in "
                f"{(time.monotonic() - opened_at) * 1000:.0f}ms")
            self._fire_ready(on_ready)
            aec = self._start_echo(chunk, stream)

            frames = []
            stop_flag = {"stop": False}

            tick_frames = max(1, int(tick_seconds * 1000 / self.config.frame_ms))
            frame_count = 0
            # Push-to-talk had no ceiling of its own: the daemon's watchdog
            # force-stops at the configured maximum, but a recording driven
            # any other way ran until the key came up - past the resident
            # worker's ten-minute limit, where the whole utterance is
            # refused and lost. Stop at the same configured maximum here
            # so whatever was said is transcribed, not discarded.
            if max_duration is None:
                try:
                    max_duration = float(
                        getattr(self.config, "max_recording_duration", 300.0)
                        or 300.0)
                except (TypeError, ValueError):
                    max_duration = 300.0
            max_duration = min(max_duration, MAX_UTTERANCE_SECONDS)
            started_at = time.monotonic()
            read_errors = 0
            reopens = 0
            silent_frames = 0
            silent_limit = max(
                1, int(SILENT_REOPEN_S * 1000 / self.config.frame_ms))
            try:
                while not stop_flag["stop"]:
                    # Check if stop event is set (for daemon control)
                    if stop_event and stop_event.is_set():
                        log(f"[AUDIO] stop_event set after {frame_count} frames")
                        stop_flag["stop"] = True
                        break

                    if time.monotonic() - started_at > max_duration:
                        log(f"[AUDIO] push-to-talk hit max duration "
                            f"({max_duration:g}s); transcribing what was said")
                        stop_flag["stop"] = True
                        break

                    # Read audio with timeout to prevent blocking
                    buf = self._read_audio_with_timeout(stream, chunk)
                    if buf is None:
                        # A read that raises is not retried flat out: see
                        # MAX_READ_ERRORS.
                        read_errors += 1
                        if (read_errors == REOPEN_AFTER_ERRORS
                                and reopens < MAX_REOPENS):
                            reopens += 1
                            fresh = self._reopen_capture(stream, chunk)
                            if fresh is not None:
                                stream = fresh
                                read_errors = 0
                                continue
                        if read_errors >= MAX_READ_ERRORS:
                            log(f"[AUDIO] {read_errors} failed reads in a row; "
                                f"ending this recording with what it has")
                            stop_flag["stop"] = True
                            break
                        time.sleep(READ_ERROR_PAUSE_S)
                        continue
                    read_errors = 0
                    if not self._frame_is_digital_silence(buf):
                        silent_frames = 0
                    else:
                        # No error, only silence: see SILENT_REOPEN_S.
                        silent_frames += 1
                        if (silent_frames >= silent_limit
                                and reopens < MAX_REOPENS):
                            reopens += 1
                            silent_frames = 0
                            log(f"[AUDIO] the microphone has delivered "
                                f"only silence for {SILENT_REOPEN_S:g}s; "
                                f"opening it again")
                            fresh = self._reopen_capture(stream, chunk)
                            if fresh is not None:
                                stream = fresh
                            continue

                    for out in self._cancel_echo(aec, buf):
                        frames.append(out)
                        self._write_level(level_file, out,
                                          self._before_cancelling(aec, stream))
                    frame_count += 1

                    if on_tick and frame_count % tick_frames == 0:
                        try:
                            on_tick(list(frames))
                        except Exception as e:
                            log(f"[AUDIO] on_tick error: {e}")

                if read_errors == 0:
                    self._drain_pending(stream, chunk, frames, level_file, aec)
                self._end_echo(aec, frames, level_file)
            finally:
                self._close_echo(aec)
                # Keep it open briefly rather than closing: reopening is the
                # whole delay between the hotkey and the microphone being live.
                self._keep_stream_warm(stream, chunk)

            if getattr(self, "cancel_requested", False):
                # Escape: discard it. Stopping and then transcribing and typing
                # what was said is the opposite of cancelling.
                log("[AUDIO] recording cancelled; discarding it")
                os.unlink(output_path)
                return None

            # Discard taps too short to contain speech - whisper hallucinates
            # text from a fraction of a second of audio.
            duration = frame_count * self.config.frame_ms / 1000
            if duration < MIN_RECORDING_SECONDS:
                log(f"[AUDIO] discarding {duration:.2f}s recording (too short)")
                os.unlink(output_path)
                return None

            # Save the recorded audio
            if frames:
                self._save_wav_file(output_path, frames)
                peak, mean = self._loudness(frames)
                self._note_capture_result(frames, duration)
                # A whisper peaks around 100, and calling that a dead device
                # was wrong: the microphone was working, the voice was small.
                # Only a genuine noise floor gets the warning now.
                if peak < DEAD_PEAK:
                    quiet = " - SILENT, check the capture device"
                elif needs_boost(peak):
                    quiet = " - very quiet, will retry amplified if it comes back empty"
                else:
                    quiet = ""
                device_label = (getattr(
                    self, "_last_open_device", None) or (None, "default"))[1]
                log(f"[AUDIO] recording stopped after {duration:.2f}s, "
                    f"peak {peak} mean {mean} on {device_label}{quiet}")
                return output_path
            # Zero frames from a stream that opened is the signature of a
            # microphone the OS is refusing to hand over. On Windows 11 that
            # is Settings > Privacy > Microphone > "Let desktop apps access
            # your microphone", which denies audio without failing the open.
            device = self.config.mic_device_index
            log(f"[AUDIO] no frames captured in {duration:.2f}s from device "
                f"{'default' if device is None else device} - the microphone "
                f"gave nothing. Check that the OS allows this app to record.")
            os.unlink(output_path)
            return None

        except Exception as e:
            log(f"Recording error: {e}")
            try:
                os.unlink(output_path)
            except Exception:
                pass
            return None

    def record_until_silence(self, *args, **kwargs):
        """Record until silence; see _record_until_silence."""
        with _AUDIO_SYSTEM_LOCK:        # never in the middle of a rescan
            self._capturing = True
        self._reset_resampler()
        _raise_capture_priority()
        try:
            return self._record_until_silence(*args, **kwargs)
        finally:
            self._capturing = False

    def _record_until_silence(
        self,
        silence_duration: float,
        stop_event=None,
        level_file: str | None = None,
        on_ready=None,
        max_duration: float | None = None,
    ) -> str | None:
        """Record audio until silence is detected for the specified duration.

        Args:
            silence_duration: Duration of silence in seconds before stopping
            stop_event: Threading event to stop recording
            level_file: Path to write audio levels for HUD visualization
            on_ready: Called once the microphone is actually capturing
            max_duration: Hard cap on how long to listen (seconds). Without
                this, a silent room never trips VAD and the loop never ends,
                leaving the daemon "busy" so every later hotkey does nothing.

        Returns:
            Path to the recorded audio file, or None if cancelled

        """
        if not self._check_pyaudio():
            return None

        # Create temporary file
        fd, output_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        frame_len = int(self.config.sample_rate * self.config.frame_ms / 1000)
        chunk = frame_len
        self._reset_snr_latch()
        # Fall back to the configured ceiling so a missing max never means
        # "wait forever", and never past what the speech worker accepts: it
        # refuses a longer clip whole, and every word of it is lost.
        if max_duration is None:
            max_duration = float(
                getattr(self.config, "max_recording_duration", 120.0) or 120.0)
        max_duration = min(max_duration, MAX_UTTERANCE_SECONDS)

        try:
            stream = self._open_input_stream(chunk)
            self._fire_ready(on_ready)
            aec = self._start_echo(chunk, stream)

            frames = []
            # Per recording, not per recorder: this one adapts to the room as
            # it listens, and the room it adapted to last time is not this one.
            vad = self._new_vad()
            # A whisper, which the voice detector does not hear; see
            # ROOM_WINDOW_S. Only with Boost voice: it is the whisper setting.
            room = (RoomGate(1000.0 / self.config.frame_ms)
                    if getattr(self.config, "smart_voice_amplification",
                               True) is True else None)
            started_at = time.monotonic()
            last_voice_time = started_at
            stop_flag = {"stop": False}
            recording_started = False
            read_errors = 0
            reopens = 0
            silent_frames = 0
            silent_limit = max(
                1, int(SILENT_REOPEN_S * 1000 / self.config.frame_ms))

            try:
                while not stop_flag["stop"]:
                    # Check if stop event is set (for daemon control)
                    if stop_event and stop_event.is_set():
                        stop_flag["stop"] = True
                        break

                    if time.monotonic() - started_at > max_duration:
                        log(f"[AUDIO] auto-stop hit max duration "
                            f"({max_duration:g}s)")
                        stop_flag["stop"] = True
                        break

                    # Read audio with timeout to prevent blocking
                    buf = self._read_audio_with_timeout(stream, chunk)
                    if buf is None:
                        # A read that raises is not retried flat out: see
                        # MAX_READ_ERRORS.
                        read_errors += 1
                        if (read_errors == REOPEN_AFTER_ERRORS
                                and reopens < MAX_REOPENS):
                            reopens += 1
                            fresh = self._reopen_capture(stream, chunk)
                            if fresh is not None:
                                stream = fresh
                                read_errors = 0
                                continue
                        if read_errors >= MAX_READ_ERRORS:
                            log(f"[AUDIO] {read_errors} failed reads in a row; "
                                f"ending this recording with what it has")
                            stop_flag["stop"] = True
                            break
                        time.sleep(READ_ERROR_PAUSE_S)
                        continue
                    read_errors = 0
                    if not self._frame_is_digital_silence(buf):
                        silent_frames = 0
                    else:
                        # No error, only silence: see SILENT_REOPEN_S.
                        silent_frames += 1
                        if (silent_frames >= silent_limit
                                and reopens < MAX_REOPENS):
                            reopens += 1
                            silent_frames = 0
                            log(f"[AUDIO] the microphone has delivered "
                                f"only silence for {SILENT_REOPEN_S:g}s; "
                                f"opening it again")
                            fresh = self._reopen_capture(stream, chunk)
                            if fresh is not None:
                                stream = fresh
                            continue

                    ready = self._cancel_echo(aec, buf)
                    for out in ready:
                        frames.append(out)
                        self._write_level(level_file, out,
                                          self._before_cancelling(aec, stream))
                    if not ready:
                        continue        # held back one frame; see echo.py
                    buf = ready[-1]

                    # Check for voice activity. webrtcvad raises on a bad
                    # frame size; that must not kill the whole recording.
                    try:
                        voiced = vad.is_speech(buf, self.config.sample_rate)
                    except Exception as e:
                        log(f"[AUDIO] VAD skipped a frame: {e}")
                        voiced = False
                    if room is not None:
                        whispered = room.update(buf)
                        # What the speakers leave behind after cancelling is
                        # over a whisper's room too; it is not a voice.
                        if (whispered and not voiced
                                and getattr(aec, "playing", False) is not True):
                            voiced = True

                    if voiced:
                        last_voice_time = time.monotonic()
                        if not recording_started:
                            recording_started = True
                            log("Voice detected, recording...")
                    elif recording_started and (
                        time.monotonic() - last_voice_time > silence_duration
                    ):
                        # Stop recording after silence duration
                        log(
                            f"Silence detected for {silence_duration}s, stopping...",
                        )
                        stop_flag["stop"] = True
                        break
                    elif (
                        not recording_started
                        and time.monotonic() - started_at
                        > max(silence_duration + 2.0, 5.0)
                    ):
                        # No speech after the HUD has been up long enough to
                        # speak: stop rather than sit open until max_duration.
                        # Was silence+1s (~3s), which was too short once the
                        # mic open + overlay lag ate a second of the window.
                        log("[AUDIO] auto-stop: no voice heard, giving up")
                        stop_flag["stop"] = True
                        break

                self._end_echo(aec, frames, level_file)
            finally:
                self._close_echo(aec)
                # Same lifecycle as push-to-talk: hold the stream warm briefly
                # rather than paying to reopen the microphone next time.
                self._keep_stream_warm(stream, chunk)

            if getattr(self, "cancel_requested", False):
                log("[AUDIO] recording cancelled; discarding it")
                os.unlink(output_path)
                return None

            # Save the recorded audio
            if frames and recording_started:
                self._save_wav_file(output_path, frames)
                self._note_capture_result(frames, time.monotonic() - started_at)
                return output_path
            self._note_capture_result(frames, time.monotonic() - started_at)
            os.unlink(output_path)
            return None

        except Exception as e:
            log(f"Recording error: {e}")
            try:
                os.unlink(output_path)
            except Exception:
                pass
            return None

    def trim_frames(self, frames: list) -> list:
        """Frames with the silence either side of the speech removed.

        Refuses to hand back anything shorter than the length below which a
        recording is discarded as too short to hold speech: a trim that lands
        there has found almost nothing, and the untrimmed audio is the more
        honest thing to transcribe.
        """
        if not self.config.trim_silence or not frames:
            return frames
        if self._whispered(frames):
            return frames
        trimmed = trim_silence(
            frames, self._new_vad(), self.config.sample_rate,
            self.config.frame_ms)
        if len(trimmed) * self.config.frame_ms / 1000 < MIN_RECORDING_SECONDS:
            return frames
        if len(trimmed) < len(frames):
            log(f"[AUDIO] trimmed {len(frames) - len(trimmed)} silent frames "
                f"({(len(frames) - len(trimmed)) * self.config.frame_ms / 1000:.2f}s)")
        return trimmed

    def _whispered(self, frames: list) -> bool:
        """A clip short enough to leave whole, whose speech is a whisper."""
        seconds = len(frames) * self.config.frame_ms / 1000
        if seconds > WHISPER_UNTRIMMED_SECONDS:
            return False
        try:
            samples = np.frombuffer(b"".join(frames), dtype=np.int16)
            peak = speech_peak(samples, self.config.sample_rate)
        except Exception:
            return False
        if not DEAD_PEAK <= peak < WHISPER_PEAK:
            return False
        if not getattr(self, "_whisper_trim_noted", False):
            self._whisper_trim_noted = True
            log(f"[AUDIO] whispered clip (speech peak {peak:.0f}); "
                f"kept whole rather than trimmed")
        return True

    def _skip_cold_open_silence(self, frames: list) -> list:
        """Drop the digital silence a freshly started capture stream opens with.

        A cold-opened WASAPI capture delivers ~0.3-0.5s of exact zeros (then a
        faint ramp) while the device wakes up. That is not room tone - nothing
        was captured yet - and it made the adaptive floor read as a dead-silent
        room (``floor_rms: 0.0`` in every failed capture, ``> 0`` in every
        successful one). Cut to where the device starts delivering anything.

        Only that. The threshold used to be a mean amplitude of 30, which is
        not digital silence but a quiet voice: it cut every frame before the
        first loud one, and with it the room tone ahead of the words. The floor
        and the SNR were then measured from the speech itself, read as a noisy
        room, and latched the aggressive rescue path for the whole dictation;
        and a soft opening consonant (a fricative, a breathy "h") was cut off
        with the lead-in, past anything the voice detector's pad could restore.
        Real room tone and soft onsets are kept.
        """
        try:
            import numpy as np
            frame = max(1, int(self.config.sample_rate * self.config.frame_ms / 1000))
            frame_bytes = frame * 2
            for index, buf in enumerate(frames):
                if len(buf) < frame_bytes:
                    continue
                samples = np.frombuffer(buf[:frame_bytes], dtype=np.int16)
                if abs(samples.astype(np.float64)).mean() >= DIGITAL_SILENCE_LEVEL:
                    return frames[index:]
            return frames
        except Exception:
            return frames

    def _reset_snr_latch(self) -> None:
        """Clear mid-dictation rescue state at the start of each recording."""
        self._rescue_latched = False
        self._whisper_trim_noted = False
        self._echo_tally = [0, 0.0, 0.0]
        self._last_read_at = None
        self._stalls = 0

    def _plain_boost(self, audio: bytes) -> bytes:
        """High-pass and peak-normalise: the conditioning a dictation is sent in.

        A *plain* boost, not whisper-lift: that one's 40x speech-frame gain and
        pre-emphasis amplifies a music or nature bed into the transcript
        ([MUSIC]/[SOUND] tags in every noisy-room failure), where this keeps the
        voice-to-room ratio the microphone heard and is what actually recovers
        quiet speech. The rescue chain in _transcribe_allowing_for_a_whisper
        escalates only when Whisper still returns blank.

        Shared by the live passes and the closing one, so that whisper hears
        the same audio at both. They were conditioned differently - live ran
        the full enhance() with its spectral subtraction, gate and lift
        whenever it judged the room noisy, the closing pass the plain boost -
        and a word typed from the one could not be the word the other heard.
        """
        samples = np.frombuffer(audio, dtype=np.int16)
        base, _ = denoise.high_pass(samples, self.config.sample_rate,
                                    cutoff_hz=denoise.HIGHPASS_HZ)
        # The speech's peak, not the key click's: see boost.speech_peak.
        peak = speech_peak(base, self.config.sample_rate)
        if peak < DEAD_PEAK:
            # A muted or dead input: 300x of nothing is loud hiss, which
            # Whisper is happy to hear words in.
            return audio
        gain = min(denoise.PLAIN_BOOST_MAX_GAIN,
                   denoise.PLAIN_BOOST_TARGET * 32767.0 / peak)
        return soft_limit(base * gain).tobytes()

    def prepare_frames(self, frames: list) -> list:
        """Condition frames for a live transcription pass.

        The same as the closing pass is sent in - trim, high-pass, plain boost -
        and nothing that depends on a judgement about the room made from a
        prefix. The rescue path used to latch from the first second of audio and
        stay on for the whole dictation, so the beginning was conditioned
        differently from pass to pass and from the final transcript, and
        agreement between passes (which is what licenses typing) meant less.
        """
        if not frames:
            return frames
        # A cold-opened stream's leading digital silence: see _save_wav_file.
        frames = self._skip_cold_open_silence(frames)
        if not frames:
            return frames
        frames = self.trim_frames(frames)
        if not frames or not getattr(
                self.config, "smart_voice_amplification", True):
            return frames
        try:
            return [self._plain_boost(b"".join(frames))]
        except Exception as e:
            log(f"[AUDIO] live boost skipped: {e}")
            return frames

    def _save_wav_file(self, output_path: str, frames: list):
        """Save recorded frames to a WAV file.

        Args:
            output_path: Path to save the WAV file
            frames: List of audio frames to save

        """
        # A cold-opened stream delivers ~0.3-0.5s of digital silence while the
        # device wakes up. Cut it before anything measures the room or the
        # voice: it is not room tone, it made the floor read as a dead-silent
        # room, and the VAD's pad kept it in the trimmed file where it
        # poisoned the first transcription.
        frames = self._skip_cold_open_silence(frames)
        raw_untrimmed = b"".join(frames) if frames else b""
        smart = bool(getattr(self.config, "smart_voice_amplification", True))
        # The room's floor and a low-SNR verdict used to be measured here, on
        # the whole clip, between the key coming up and the transcription
        # starting - half a second on a five-minute dictation - and nothing
        # used either: no rescue follows from them. The debug capture
        # measures the floor on its own thread.

        frames = self.trim_frames(frames)

        # Apply speedup if enabled (not 1.0). After the trim, which counts on
        # frames still being the length the voice detector expects.
        speed = self.config.speedup_audio
        if sys.platform == "win32" and speed != 1.0:
            log(f"[AUDIO] ignoring legacy {speed:g}x audio speed on Windows; "
                "preserving voice pitch and timing")
            speed = 1.0
        if speed != 1.0:
            frames = self._speedup_audio_frames(frames, speed)

        audio = b"".join(frames)
        raw_trimmed = audio
        if smart and audio:
            try:
                audio = self._plain_boost(audio)
            except Exception as e:
                log(f"[AUDIO] smart voice amplify skipped: {e}")

        # Snapshot the capture: the retries re-read it, and with "Keep last
        # recording" on it stays for diagnosis. Otherwise it is removed when
        # the dictation ends (audio_debug.finalize_capture).
        # Bounded: overwrites audio-debug/last/; blank transcripts also go
        # to fail-*.
        try:
            audio_debug.save_capture_in_background(
                self.config.config_dir,
                rate=self.config.sample_rate,
                raw_untrimmed=raw_untrimmed,
                raw_trimmed=raw_trimmed,
                sent=audio,
                settings={
                    "smart_voice_amplification": smart,
                    "trim_silence": bool(self.config.trim_silence),
                    "vad_mode": getattr(self.config, "vad_mode", None),
                    "mic_device_index": getattr(
                        self.config, "mic_device_index", None),
                    "rescue_latched": bool(self._rescue_latched),
                    "audio_speed": speed,
                },
                mode=getattr(self, "_debug_mode", "") or "",
                retain=audio_debug.retaining(self.config),
            )
        except Exception as e:
            log(f"[AUDIO] audio debug capture skipped: {e}")

        # Ready for the next dictation.
        self._reset_snr_latch()

        with wave.open(output_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(self.config.sample_rate)
            wf.writeframes(audio)

    def _speedup_audio_frames(self, frames: list, speed_multiplier: float) -> list:
        """Speed up audio frames by 1.5x using linear interpolation.

        Args:
            frames: List of audio frame bytes
            speed_multiplier: Speed multiplier (1.5 = 1.5x speed, 2.0 = 2x speed, etc.)

        Returns:
            List of speeded up audio frame bytes

        """
        if not frames or speed_multiplier == 1.0:
            return frames

        # Convert frames to numpy array
        audio_data = b"".join(frames)
        audio_array = np.frombuffer(audio_data, dtype=np.int16)

        # Calculate new length based on speed multiplier
        original_length = len(audio_array)
        new_length = int(original_length / speed_multiplier)

        # Create new time indices for interpolation
        original_indices = np.arange(original_length)
        new_indices = np.linspace(0, original_length - 1, new_length)

        # Interpolate audio data
        speeded_audio = np.interp(new_indices, original_indices, audio_array)

        # Convert back to int16 and then to bytes
        speeded_audio = speeded_audio.astype(np.int16)
        return [speeded_audio.tobytes()]

    @staticmethod
    def _fire_ready(on_ready) -> None:
        """Tell the caller the microphone is capturing, without making the
        capture loop wait for the answer.

        The stream is running and nothing is reading it yet. What the caller
        does with this - putting the overlay up - can block on a lock for as
        long as an overlay takes to start, and a ring buffer that nobody
        drains overflows: the recording would be its first words, a hole, and
        the rest. So it runs beside the loop, which starts reading at once.
        """
        if not on_ready:
            return

        def run():
            try:
                on_ready()
            except Exception as e:
                log(f"[AUDIO] on_ready failed: {e}")

        threading.Thread(target=run, daemon=True,
                         name="whisper-flow-on-ready").start()

    def _drain_pending(self, stream, chunk: int, frames: list,
                       level_file, aec=None, limit: int = 8) -> None:
        """Take what the device has already captured, after the key came up.

        The loop notices the stop at the top of its next pass, and a buffer
        period or more of the last syllable can be sitting unread; stopping
        the stream throws it away. Bounded, and never raises.
        """
        try:
            rate, _ = self._stream_format(stream)
            need = self._capture_frames(chunk, rate)
            for _ in range(limit):
                available = stream.get_read_available()
                if not isinstance(available, int) or available < need:
                    break
                buf = self._read_audio_with_timeout(stream, chunk)
                if buf is None:
                    break
                for out in self._cancel_echo(aec, buf):
                    frames.append(out)
                    self._write_level(level_file, out,
                                      self._before_cancelling(aec, stream))
        except Exception:
            pass

    # --------------------------------------------------- echo cancelling
    def _start_echo(self, chunk: int, stream=None):
        """This recording's echo session (echo.py), or None. Never raises.

        Behind Windows' own canceller too (aec_win.py). It used to stand
        down there, on Windows' word that the echo was being taken out -
        and on a microphone whose cancelling did nothing, a headset's bleed
        went through untouched: "it just spits out exactly what's bleeding
        from the headphones". Behind a canceller that works there is little
        left that moves with the reference, and this one takes little out.
        """
        try:
            session = echo.start(self.config, chunk)
        except Exception as e:
            log(f"[AUDIO] echo cancelling unavailable: {e}")
            return None
        if session is not None:
            log("[AUDIO] cancelling what the computer plays out of the mic")
        return session

    @staticmethod
    def _cancel_echo(aec, buf: bytes) -> list:
        """The frames ready to keep: buf itself without a session, else what
        the session has finished - one frame behind."""
        if aec is None:
            return [buf]
        return aec.feed(buf, time.monotonic())

    def _end_echo(self, aec, frames: list, level_file) -> None:
        """The frame the session was still holding, so none is lost."""
        if aec is None:
            return
        for out in aec.flush():
            frames.append(out)
            self._write_level(level_file, out,
                              self._before_cancelling(aec, None))

    def _close_echo(self, aec) -> None:
        if aec is not None:
            aec.close()     # echo.py logs its own account
        self._report_echo()

    def _report_echo(self) -> None:
        """All the cancelling, in one line per recording: the microphone
        before it (on Windows the meter beside the call, so Windows' part
        counts) against what was kept. echo.py's session says what its own
        stages did."""
        tally = self.__dict__.pop("_echo_tally", None)
        if not tally or tally[0] == 0 or tally[2] <= 0:
            return
        frames, before, after = tally
        log(f"[ECHO] in all, {10 * np.log10(before / after):.1f}dB taken out "
            f"over {frames} frames (before {np.sqrt(before / frames):.0f}, "
            f"after {np.sqrt(after / frames):.0f} RMS)")

    def _check_pyaudio(self) -> bool:
        """Check if PyAudio is available.

        Returns:
            True if PyAudio is available, False otherwise

        """
        if pyaudio is None:
            self.system_manager.notify("The microphone can't be used: audio support is missing from this install.")
            return False
        if self.pa is None:
            # Construction is not allowed to fail, so the failure surfaces
            # here, on the recording that needs it.
            log("[AUDIO] the audio system never initialised; retrying")
            try:
                with suppress_alsa_warnings():
                    self.pa = pyaudio.PyAudio()
            except Exception as e:
                log(f"[AUDIO] audio system still unavailable: {e}")
                self.system_manager.notify(f"Can't reach your microphone: {e}")
                return False
        return True

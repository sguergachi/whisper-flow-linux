"""Windows' own echo cancelling: the microphone opened as a call would be.

Off unless WHISPER_FLOW_WINDOWS_CALL_MIC=1: see
AudioRecorder._wants_native_echo. The Bluetooth question at the end of the
endpoints section is asked either way.

What Teams and the rest do. A capture stream that declares itself
AudioCategory_Communications gets the endpoint's communications processing,
and on Windows 11 that processing cancels echo - in the audio engine, in
native code, tuned by Microsoft or the microphone's maker, and with the
non-linear residual suppression an adaptive filter alone does not have. It
costs this process nothing: what arrives here has already been cleaned.

The stream is opened through WASAPI directly, by ctypes - PortAudio cannot
set a stream category - and presents the four methods the recorder uses on
a PyAudio stream (read, get_read_available, start/stop_stream, close), so
nothing downstream knows the difference. Windows converts to the
recorder's 16kHz mono itself (AUTOCONVERTPCM).

Three things it settles before it is used:

- That echo cancelling is really there. Not every microphone's driver
  offers it. IAcousticEchoCancellationControl answering is the endpoint
  saying it cancels echo and lets us name what to cancel; failing that,
  IAudioEffectsManager listing the AEC effect switched on. Neither: the
  stream is closed and NoNativeEcho raised, and the recorder falls back to
  PortAudio and echo.py's own canceller fed by a loopback.
- What it cancels: the default output, named as the echo reference where
  the endpoint lets us (Windows 11 22H2 and later), chosen by Windows
  otherwise.
- That it does not turn your music down. Windows ducks other sounds while
  a communications stream is open; this one opts out
  (IAudioSessionControl2::SetDuckingPreference).
"""

from __future__ import annotations

import ctypes
import threading
import time

from .logging import log

CLSID_ENUMERATOR = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
IID_ENUMERATOR = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
IID_AUDIO_CLIENT2 = "{726778CD-F60A-4EDA-82DE-E47610CD78AA}"
IID_CAPTURE_CLIENT = "{C8ADBD64-E71E-48A0-A4DE-185C395CD317}"
IID_AEC_CONTROL = "{F4AE25B5-AAA3-437D-B6B3-DBBE2D0E9549}"
IID_EFFECTS_MANAGER = "{4460B3AE-4B44-4527-8676-7548A8ACD260}"
IID_SESSION_CONTROL = "{F4B1A599-7266-4319-A8CA-E70ACB11E8CD}"
IID_SESSION_CONTROL2 = "{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}"
AEC_EFFECT = "{6F64ADBE-8211-11E2-8C70-2C27D7F001FA}"
# The rest of a call's processing, which Boost voice must not have done to
# a whisper before it: noise suppression takes a whisper - voiceless, so
# noise-like - for noise, and gain control levels it up so there is nothing
# left for the boost to lift.
NS_EFFECT = "{6F64ADBF-8211-11E2-8C70-2C27D7F001FA}"
AGC_EFFECT = "{6F64ADC0-8211-11E2-8C70-2C27D7F001FA}"
# Windows 11 24H2's machine-learning noise suppression (Voice Clarity), and
# dynamic range compression: the same two jobs again, done harder. The deep
# one is the surest to take a whisper for noise. GUIDs from ksmedia.h, as
# listed in Microsoft's "Audio signal processing modes".
DNS_EFFECT = "{6F64ADD0-8211-11E2-8C70-2C27D7F001FA}"
DRC_EFFECT = "{6F64ADCE-8211-11E2-8C70-2C27D7F001FA}"
EFFECT_NAMES = {AEC_EFFECT: "echo cancelling", NS_EFFECT: "noise suppression",
                AGC_EFFECT: "gain control",
                DNS_EFFECT: "deep noise suppression",
                DRC_EFFECT: "range compression"}
# What Boost voice switches off. The suppressors are the ones it cannot do
# without: a whisper is voiceless, so noise-like, and what they take out of
# it is not there to lift. Gain and compression only level it, which the
# boost does again anyway.
LEVELLERS = (NS_EFFECT, AGC_EFFECT, DNS_EFFECT, DRC_EFFECT)
SUPPRESSORS = (NS_EFFECT, DNS_EFFECT)
PKEY_FRIENDLY_NAME = ("{A45C254E-DF1C-4EFD-8020-67D146A850E0}", 14)
# What a microphone is, rather than what it is called: the endpoint's first
# connector leads to the device node that drives it, whose instance ID names
# the bus it hangs off - BTHENUM\ for Bluetooth, BTHHFENUM\ for its
# hands-free audio, BTHLE... for LE Audio; USB\, HDAUDIO\ and the rest are
# not. Chromium's GetAudioControllerID walks the same way.
IID_DEVICE_TOPOLOGY = "{2A07407E-6497-4A18-9787-32F79BD0D98F}"
PKEY_DEVICE_INSTANCE_ID = ("{78C34FC8-104A-4ACA-9EA4-524D52996E57}", 256)

E_RENDER, E_CAPTURE = 0, 1
E_CONSOLE = 0
DEVICE_STATE_ACTIVE = 1
CLSCTX_ALL = 0x17
CATEGORY_COMMUNICATIONS = 3
AUTOCONVERTPCM = 0x80000000
SRC_DEFAULT_QUALITY = 0x08000000
BUFFER_SILENT = 0x2
BUFFER_DISCONTINUITY = 0x1
# A second of engine buffer, in 100ns units. Shared-mode capture that is
# polled costs no latency for a bigger buffer - packets are taken as soon as
# they are there - and 200ms overflowed whenever Python stalled that long
# (a live transcription pass holding the GIL, a collection), dropping audio.
BUFFER_HNS = 10_000_000
# How long a read waits for audio before calling the stream stalled. A
# stalled read also holds off noticing the key come up, so short; the
# recorder opens the microphone again after a few in a row.
READ_TIMEOUT_S = 0.5


class NoNativeEcho(RuntimeError):
    """This microphone has no echo cancelling of its own to offer."""


class StripsWhispers(NoNativeEcho):
    """Its echo cancelling comes with noise suppression that cannot be
    switched off, and Boost voice is on: the app's own canceller, which
    takes the echo out and leaves a whisper alone, does better."""


# ------------------------------------------------------------------ COM glue
_local = threading.local()


def _co_init() -> None:
    """COM on this thread, once. The objects here are free-threaded, so a
    thread that is already apartment-threaded (RPC_E_CHANGED_MODE) may still
    call them."""
    if getattr(_local, "ready", False):
        return
    hr = ctypes.windll.ole32.CoInitializeEx(None, 0)
    _local.ready = True
    # Ours to undo only when this call did it (S_OK/S_FALSE), not when the
    # thread was already apartment-threaded.
    _local.owned = hr >= 0


def _co_release_if_borrowed(was_ready: bool) -> None:
    """Undo _co_init on a thread that had no COM before it - the timer that
    lets a warm stream go, which would otherwise end with COM still set up,
    once per recording."""
    if was_ready or not getattr(_local, "owned", False):
        return
    try:
        ctypes.windll.ole32.CoUninitialize()
    except Exception:
        pass
    _local.ready = False
    _local.owned = False


def _guid(text: str):
    g = (ctypes.c_byte * 16)()
    if ctypes.windll.ole32.CLSIDFromString(ctypes.c_wchar_p(text),
                                           ctypes.byref(g)):
        raise OSError(f"bad GUID {text}")
    return g


def _call(obj, index: int, argtypes, *args, what: str = ""):
    """Method `index` of a COM object's vtable; raises on a failed HRESULT."""
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
    hr = proto(vtable[index])(obj, *args)
    if hr < 0:
        raise OSError(f"{what or f'COM method {index}'} failed: "
                      f"0x{hr & 0xFFFFFFFF:08X}")
    return hr


def _release(obj) -> None:
    if not obj:
        return
    try:
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])(obj)
    except Exception:
        pass


def _service(client, iid: str):
    """IAudioClient::GetService, or None where the endpoint does not offer it."""
    out = ctypes.c_void_p()
    try:
        _call(client, 14, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
              ctypes.byref(_guid(iid)), ctypes.byref(out), what="GetService")
    except OSError:
        return None
    return out if out.value else None


# ----------------------------------------------------------------- endpoints
def _friendly_name(device) -> str:
    return _string_property(device, PKEY_FRIENDLY_NAME)


def _string_property(device, pkey) -> str:
    """A text property of an IMMDevice, or "" where it is not text."""
    store = ctypes.c_void_p()
    _call(device, 4, [ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p)],
          0, ctypes.byref(store), what="OpenPropertyStore")   # STGM_READ
    try:
        key = (ctypes.c_byte * 20)()
        ctypes.memmove(key, _guid(pkey[0]), 16)
        ctypes.c_uint32.from_buffer(key, 16).value = pkey[1]
        value = (ctypes.c_byte * 24)()                      # PROPVARIANT
        _call(store, 5, [ctypes.c_void_p, ctypes.c_void_p],
              ctypes.byref(key), ctypes.byref(value), what="GetValue")
        try:
            if ctypes.c_ushort.from_buffer(value, 0).value != 31:  # VT_LPWSTR
                return ""
            pointer = ctypes.c_void_p.from_buffer(value, 8).value
            return ctypes.wstring_at(pointer) if pointer else ""
        finally:
            ctypes.windll.ole32.PropVariantClear(ctypes.byref(value))
    finally:
        _release(store)


def default_output(enumerator) -> tuple[str, str] | None:
    """The endpoint ID and name of the output sound is playing through -
    the default console render device, the one music and video use - or
    None when there is none or it cannot be read."""
    device = ctypes.c_void_p()
    raw = ctypes.c_void_p()
    try:
        _call(enumerator, 4, [ctypes.c_int, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_void_p)],
              E_RENDER, E_CONSOLE, ctypes.byref(device),
              what="GetDefaultAudioEndpoint(render)")
        _call(device, 5, [ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(raw),
              what="GetId")
        if not raw.value:
            return None
        return ctypes.wstring_at(raw.value), _friendly_name(device)
    except OSError:
        return None
    finally:
        if raw.value:
            ctypes.windll.ole32.CoTaskMemFree(raw)
        _release(device)


def is_bluetooth_instance(instance_id: str) -> bool:
    """Whether a device node's instance ID is on a Bluetooth bus."""
    return (instance_id or "").upper().startswith("BTH")


def _controller_instance(enumerator, device) -> str:
    """The instance ID of the device node behind an endpoint."""
    topology, connector, node = (ctypes.c_void_p(), ctypes.c_void_p(),
                                 ctypes.c_void_p())
    connected = ctypes.c_void_p()
    try:
        _call(device, 3, [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                          ctypes.POINTER(ctypes.c_void_p)],
              ctypes.byref(_guid(IID_DEVICE_TOPOLOGY)), CLSCTX_ALL, None,
              ctypes.byref(topology), what="Activate(IDeviceTopology)")
        _call(topology, 4, [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)],
              0, ctypes.byref(connector), what="GetConnector")
        _call(connector, 10, [ctypes.POINTER(ctypes.c_void_p)],
              ctypes.byref(connected), what="GetDeviceIdConnectedTo")
        node_id = ctypes.wstring_at(connected.value) if connected.value else ""
        if not node_id:
            return ""
        _call(enumerator, 5, [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_void_p)],
              node_id, ctypes.byref(node), what="GetDevice")
        return _string_property(node, PKEY_DEVICE_INSTANCE_ID)
    finally:
        if connected.value:
            ctypes.windll.ole32.CoTaskMemFree(connected)
        for obj in (node, connector, topology):
            _release(obj)


def capture_is_bluetooth(wanted: str | None, same) -> bool | None:
    """Whether the chosen capture endpoint (None: the default) is a
    Bluetooth device, by the bus it is on rather than by its name. None when
    Windows cannot say. Never raises."""
    was_ready = getattr(_local, "ready", False)
    enumerator, device = ctypes.c_void_p(), None
    try:
        _co_init()
        hr = ctypes.windll.ole32.CoCreateInstance(
            ctypes.byref(_guid(CLSID_ENUMERATOR)), None, CLSCTX_ALL,
            ctypes.byref(_guid(IID_ENUMERATOR)), ctypes.byref(enumerator))
        if hr < 0:
            raise OSError(f"CoCreateInstance failed: 0x{hr & 0xFFFFFFFF:08X}")
        device = _open_device(enumerator, wanted, same)
        instance = _controller_instance(enumerator, device)
        if not instance:
            return None
        return is_bluetooth_instance(instance)
    except Exception as e:
        log(f"[AUDIO] could not tell what bus {wanted or 'the default'} "
            f"is on: {e}")
        return None
    finally:
        _release(device)
        _release(enumerator)
        _co_release_if_borrowed(was_ready)


def match_endpoint(names: list[str], wanted: str | None, same) -> int | None:
    """Which of the capture endpoints' names is the device the recorder chose.

    PortAudio reports the endpoint's friendly name (truncated through MME),
    so the recorder's own comparison decides. None for "the default".
    """
    if not wanted:
        return None
    for i, name in enumerate(names):
        if name and same(name, wanted):
            return i
    raise NoNativeEcho(f"no capture endpoint called {wanted!r}")


def _open_device(enumerator, wanted: str | None, same):
    """The chosen capture endpoint, or the default one, as an IMMDevice."""
    if not wanted:
        device = ctypes.c_void_p()
        _call(enumerator, 4, [ctypes.c_int, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_void_p)],
              E_CAPTURE, E_CONSOLE, ctypes.byref(device),
              what="GetDefaultAudioEndpoint")
        return device
    collection = ctypes.c_void_p()
    _call(enumerator, 3, [ctypes.c_int, ctypes.c_ulong,
                          ctypes.POINTER(ctypes.c_void_p)],
          E_CAPTURE, DEVICE_STATE_ACTIVE, ctypes.byref(collection),
          what="EnumAudioEndpoints")
    try:
        count = ctypes.c_uint()
        _call(collection, 3, [ctypes.POINTER(ctypes.c_uint)],
              ctypes.byref(count), what="GetCount")
        devices, names = [], []
        for i in range(count.value):
            device = ctypes.c_void_p()
            _call(collection, 4, [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)],
                  i, ctypes.byref(device), what="Item")
            devices.append(device)
            try:
                names.append(_friendly_name(device))
            except Exception:
                names.append("")
        try:
            index = match_endpoint(names, wanted, same)
        except NoNativeEcho:
            for device in devices:
                _release(device)
            raise
        for i, device in enumerate(devices):
            if i != index:
                _release(device)
        return devices[index]
    finally:
        _release(collection)


def plan_effects(effects, leave_level: bool):
    """What to do with the endpoint's effects: (echo cancelling, the effects
    to switch off, those that are on and cannot be switched off).

    Echo cancelling is "on", "switch on" (listed off, and the endpoint lets
    it be switched), "off" (listed off for good) or None (not listed - the
    list does not say). `effects` is (GUID string, can be set, on) per
    effect. With `leave_level` - Boost voice on - the LEVELLERS are switched
    off where the endpoint allows.
    """
    aec, switch_off, stuck = None, [], []
    for guid, can_set, on in effects:
        guid = guid.upper()
        if guid == AEC_EFFECT:
            aec = "on" if on else ("switch on" if can_set else "off")
        elif leave_level and on and guid in LEVELLERS:
            (switch_off if can_set else stuck).append(guid)
    return aec, switch_off, stuck


def refuse_if_it_strips_whispers(stuck) -> None:
    """StripsWhispers if any of the effects left on is a noise suppressor."""
    stripping = [EFFECT_NAMES[g] for g in stuck if g in SUPPRESSORS]
    if stripping:
        raise StripsWhispers(
            f"its {' and '.join(stripping)} cannot be switched off, and "
            f"would take a whisper out before Boost voice hears it")


def _guid_text(raw: bytes) -> str:
    d1 = int.from_bytes(raw[0:4], "little")
    d2 = int.from_bytes(raw[4:6], "little")
    d3 = int.from_bytes(raw[6:8], "little")
    rest = raw[8:16].hex().upper()
    return f"{{{d1:08X}-{d2:04X}-{d3:04X}-{rest[:4]}-{rest[4:]}}}"


def _settle_effects(client, leave_level: bool):
    """Read the endpoint's effects, switch off what Boost voice must do
    itself, switch echo cancelling on if it is listed off and may be, and
    say where echo cancelling stands: "on", "off", or None where the list
    does not say (before Windows 11, or not listed).

    Raises StripsWhispers when Boost voice is on and a noise suppressor on
    this endpoint stays on."""
    manager = _service(client, IID_EFFECTS_MANAGER)
    if manager is None:
        if leave_level:
            log("[AUDIO] cannot see this microphone's call processing; "
                "its noise suppression and gain control stay as they are")
        return None
    try:
        effects = ctypes.c_void_p()
        count = ctypes.c_uint32()
        _call(manager, 5, [ctypes.POINTER(ctypes.c_void_p),
                           ctypes.POINTER(ctypes.c_uint32)],
              ctypes.byref(effects), ctypes.byref(count),
              what="GetAudioEffects")
        try:
            listed = []
            for i in range(count.value):
                raw = ctypes.string_at(effects.value + 24 * i, 24)
                listed.append((_guid_text(raw[:16]),
                               int.from_bytes(raw[16:20], "little") != 0,
                               int.from_bytes(raw[20:24], "little") == 1))
        finally:
            ctypes.windll.ole32.CoTaskMemFree(effects)
        aec, switch_off, stuck = plan_effects(listed, leave_level)
        names = ", ".join(f"{EFFECT_NAMES.get(g, g)}{'' if on else ' (off)'}"
                          for g, _, on in listed)
        log(f"[AUDIO] the microphone's call processing: {names or 'none'}")
        for guid in switch_off:
            try:
                _call(manager, 6, [ctypes.c_void_p, ctypes.c_int],
                      ctypes.byref(_guid(guid)), 0,
                      what="SetAudioEffectState")
                log(f"[AUDIO] switched off Windows' {EFFECT_NAMES[guid]}: "
                    f"Boost voice does that itself")
            except OSError as e:
                log(f"[AUDIO] could not switch off {EFFECT_NAMES[guid]}: {e}")
                stuck.append(guid)
        for guid in stuck:
            log(f"[AUDIO] this microphone's {EFFECT_NAMES[guid]} cannot be "
                f"switched off; it runs before Boost voice")
        refuse_if_it_strips_whispers(stuck)
        if aec == "switch on":
            # Turned off by the user or the maker's audio software. The
            # control interface being there only says it is supported.
            try:
                _call(manager, 6, [ctypes.c_void_p, ctypes.c_int],
                      ctypes.byref(_guid(AEC_EFFECT)), 1,
                      what="SetAudioEffectState")
                log("[AUDIO] switched Windows' echo cancelling on for this "
                    "recording")
                aec = "on"
            except OSError as e:
                log(f"[AUDIO] could not switch echo cancelling on: {e}")
                aec = "off"
        return aec
    except OSError:
        return None
    finally:
        _release(manager)


def _opt_out_of_ducking(client) -> None:
    """Keep the music at its volume while the microphone is open."""
    control = _service(client, IID_SESSION_CONTROL)
    if control is None:
        return
    control2 = ctypes.c_void_p()
    try:
        _call(control, 0, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
              ctypes.byref(_guid(IID_SESSION_CONTROL2)), ctypes.byref(control2),
              what="QueryInterface")
        _call(control2, 16, [ctypes.c_int], 1, what="SetDuckingPreference")
    except OSError as e:
        log(f"[AUDIO] could not opt out of ducking: {e}")
    finally:
        _release(control2)
        _release(control)


# ------------------------------------------------------------------- stream
class CommsCapture:
    """A WASAPI communications capture stream, read like a PyAudio one."""

    native_aec = True

    def __init__(self, rate: int, wanted_name: str | None = None,
                 same=lambda a, b: a == b, start: bool = True,
                 leave_level: bool = False):
        _co_init()
        self.rate = rate
        self.leave_level = leave_level
        self._buffer = bytearray()
        self._objects = []
        self._active = False
        self._lock = threading.Lock()
        self._gaps = 0
        self._started_reading = False
        # The plain stream beside this one that says how loud the microphone
        # was before Windows cancelled anything, and its last reading.
        self.meter = None
        self.raw_rms = None
        try:
            self._open(wanted_name, same)
            if start:
                self.start_stream()
        except BaseException:
            self.close()
            raise

    def _open(self, wanted_name, same) -> None:
        self._open_client(wanted_name, same, communications=True)
        client = self._client

        # Before the AEC check, so its answer can count as one, and so a
        # whisper reaches Boost voice untouched by the rest of the chain.
        effect_aec = _settle_effects(client, self.leave_level)
        if effect_aec == "off":
            # Listed, and off for good: the control interface would still be
            # there, and trusting it said "Windows is cancelling echo" over
            # a microphone where nothing was.
            raise NoNativeEcho(f"{self.name}'s echo cancelling is switched off")
        control = _service(client, IID_AEC_CONTROL)
        if control is not None:
            try:
                how = self._point_at_the_output(control)
            finally:
                _release(control)
        elif effect_aec == "on":
            how = "with Windows choosing its reference"
        else:
            raise NoNativeEcho(f"{self.name} has no echo cancelling of its own")
        _opt_out_of_ducking(client)
        self._take_capture()
        log(f"[AUDIO] Windows is cancelling echo on {self.name} {how}")
        self._open_meter(wanted_name, same)

    def _point_at_the_output(self, control) -> str:
        """Cancel what the default output plays, named outright.

        NULL leaves the reference to "Windows' own algorithm", which follows
        the communications default: with music on the speakers and a headset
        set as the device for calls, the canceller listened to the silent
        headset and nothing came out. The console default is the output
        music and video play through, and the one echo.py's loopback hears.
        """
        output = default_output(self._enumerator)
        if output is not None:
            endpoint, name = output
            try:
                _call(control, 3, [ctypes.c_wchar_p], endpoint,
                      what="SetEchoCancellationRenderEndpoint")
                return f"with {name or 'the default output'} as its reference"
            except OSError as e:
                log(f"[AUDIO] cannot point echo cancelling at "
                    f"{name or 'the default output'}: {e}")
        try:
            _call(control, 3, [ctypes.c_wchar_p], None,
                  what="SetEchoCancellationRenderEndpoint")
        except OSError as e:
            log(f"[AUDIO] echo reference left to Windows: {e}")
        return "with Windows choosing its reference"

    def _open_meter(self, wanted_name, same) -> None:
        """Open the same microphone a second time, not as a call, to measure.

        Windows hands this stream only what is left after cancelling, so on
        its own it cannot say what was taken out; the pill draws that behind
        the bars. Shared-mode capture opens a device as often as asked, and
        the second one carries no call processing. Optional: a meter that
        will not open, or fails later, is dropped and the recording goes on.
        """
        try:
            self.meter = PlainMeter(self.rate, wanted_name, same)
        except Exception as e:
            log(f"[AUDIO] no level meter beside the echo cancelling: {e}")
            self.meter = None

    def _drop_meter(self, why) -> None:
        meter, self.meter = self.meter, None
        self.raw_rms = None
        if meter is not None:
            log(f"[AUDIO] level meter dropped: {why}")
            try:
                meter.close()
            except Exception:
                pass

    def _measure(self, frames: int) -> None:
        """The meter's level over the frames just read, in step with them."""
        meter = getattr(self, "meter", None)
        if meter is None:
            return
        try:
            import numpy as np
            meter._pull()
            need = frames * 2
            with meter._lock:
                buf = meter._buffer
                if len(buf) > 4 * need:
                    # Started apart, or read unevenly: keep the newest
                    # frame's worth, so the meter does not trail.
                    del buf[:len(buf) - need]
                if len(buf) < need:
                    return
                chunk = bytes(buf[:need])
                del buf[:need]
            x = np.frombuffer(chunk, dtype="<i2").astype(np.float64)
            self.raw_rms = float(np.sqrt(np.mean(x * x))) if x.size else None
        except Exception as e:
            self._drop_meter(e)

    def _open_client(self, wanted_name, same, communications: bool) -> None:
        """The endpoint's audio client, initialised for 16-bit mono at our
        rate - as a call when `communications`, which is what brings the
        endpoint's echo cancelling in."""
        enumerator = ctypes.c_void_p()
        _call_hr = ctypes.windll.ole32.CoCreateInstance(
            ctypes.byref(_guid(CLSID_ENUMERATOR)), None, CLSCTX_ALL,
            ctypes.byref(_guid(IID_ENUMERATOR)), ctypes.byref(enumerator))
        if _call_hr < 0:
            raise OSError(f"CoCreateInstance failed: 0x{_call_hr & 0xFFFFFFFF:08X}")
        self._objects.append(enumerator)
        self._enumerator = enumerator
        device = _open_device(enumerator, wanted_name, same)
        self._objects.append(device)
        self.name = _friendly_name(device) or (wanted_name or "default")

        client = ctypes.c_void_p()
        _call(device, 3, [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                          ctypes.POINTER(ctypes.c_void_p)],
              ctypes.byref(_guid(IID_AUDIO_CLIENT2)), CLSCTX_ALL, None,
              ctypes.byref(client), what="Activate")
        self._objects.append(client)
        self._client = client

        # Before Initialize: the category is what selects the processing.
        if communications:
            props = (ctypes.c_uint32 * 4)(16, 0, CATEGORY_COMMUNICATIONS, 0)
            _call(client, 16, [ctypes.c_void_p], ctypes.byref(props),
                  what="SetClientProperties")

        fmt = (ctypes.c_byte * 18)()
        for offset, size, value in ((0, 2, 1), (2, 2, 1), (4, 4, self.rate),
                                    (8, 4, self.rate * 2), (12, 2, 2),
                                    (14, 2, 16), (16, 2, 0)):
            ctypes.memmove(ctypes.addressof(fmt) + offset,
                           value.to_bytes(size, "little"), size)
        _call(client, 3, [ctypes.c_int, ctypes.c_ulong, ctypes.c_longlong,
                          ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p],
              0, AUTOCONVERTPCM | SRC_DEFAULT_QUALITY, BUFFER_HNS, 0,
              ctypes.byref(fmt), None, what="Initialize")


    def _take_capture(self) -> None:
        capture = _service(self._client, IID_CAPTURE_CLIENT)
        if capture is None:
            raise OSError("no IAudioCaptureClient")
        self._objects.append(capture)
        self._capture = capture

    # -- the PyAudio stream surface the recorder uses ----------------------
    def start_stream(self) -> None:
        _co_init()
        if not self._active:
            _call(self._client, 10, [], what="Start")
            self._active = True
            # The first packet after a start is flagged discontinuous by
            # design; it is not a gap.
            self._started_reading = False
        if getattr(self, "meter", None) is not None:
            try:
                self.meter.start_stream()
            except Exception as e:
                self._drop_meter(e)

    def stop_stream(self) -> None:
        _co_init()
        if self._active:
            try:
                _call(self._client, 11, [], what="Stop")
                _call(self._client, 12, [], what="Reset")
            finally:
                self._active = False
                self._buffer.clear()
        if getattr(self, "meter", None) is not None:
            try:
                self.meter.stop_stream()
            except Exception as e:
                self._drop_meter(e)
        self.raw_rms = None

    def is_active(self) -> bool:
        return self._active

    def get_read_available(self) -> int:
        self._pull()
        return len(self._buffer) // 2

    def read(self, frames: int, exception_on_overflow: bool = False) -> bytes:
        need = frames * 2
        deadline = time.monotonic() + READ_TIMEOUT_S
        while len(self._buffer) < need:
            if not self._pull():
                if time.monotonic() > deadline:
                    raise OSError("the microphone stopped delivering audio")
                time.sleep(0.003)
        with self._lock:
            out = bytes(self._buffer[:need])
            del self._buffer[:need]
        self._measure(frames)
        return out

    def _pull(self) -> int:
        """Move whatever the engine has captured into the buffer."""
        _co_init()
        if not self._active:
            return 0
        got = 0
        while True:
            size = ctypes.c_uint32()
            _call(self._capture, 5, [ctypes.POINTER(ctypes.c_uint32)],
                  ctypes.byref(size), what="GetNextPacketSize")
            if size.value == 0:
                return got
            data = ctypes.c_void_p()
            frames = ctypes.c_uint32()
            flags = ctypes.c_uint32()
            _call(self._capture, 3,
                  [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32),
                   ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
                   ctypes.c_void_p],
                  ctypes.byref(data), ctypes.byref(frames), ctypes.byref(flags),
                  None, None, what="GetBuffer")
            n = frames.value
            if flags.value & BUFFER_DISCONTINUITY and self._started_reading:
                # Audio was lost before this packet: the engine's buffer ran
                # over while nothing read it. Rare; worth one line when it is.
                self._gaps += 1
                if self._gaps in (1, 10, 100):
                    log(f"[AUDIO] the microphone's audio had a gap "
                        f"({self._gaps} so far) - the app fell behind reading it")
            self._started_reading = True
            try:
                if flags.value & BUFFER_SILENT or not data.value:
                    chunk = bytes(2 * n)
                else:
                    chunk = ctypes.string_at(data, 2 * n)
            finally:
                _call(self._capture, 4, [ctypes.c_uint32], n,
                      what="ReleaseBuffer")
            with self._lock:
                self._buffer += chunk
            got += len(chunk)

    def close(self) -> None:
        if getattr(self, "meter", None) is not None:
            try:
                self.meter.close()
            except Exception:
                pass
            self.meter = None
        was_ready = getattr(_local, "ready", False)
        try:
            _co_init()
            if self._active:
                _call(self._client, 11, [], what="Stop")
        except Exception:
            pass
        self._active = False
        for obj in reversed(self._objects):
            _release(obj)
        self._objects = []
        _co_release_if_borrowed(was_ready)


class PlainMeter(CommsCapture):
    """The same microphone opened plainly - no call, so no echo cancelling -
    read only for its level. See CommsCapture._open_meter."""

    native_aec = False

    def __init__(self, rate: int, wanted_name: str | None = None,
                 same=lambda a, b: a == b):
        super().__init__(rate, wanted_name, same, start=False)

    def _open(self, wanted_name, same) -> None:
        self._open_client(wanted_name, same, communications=False)
        self._take_capture()


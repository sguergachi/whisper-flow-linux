"""Keep mic ready must not get in the way of meetings or Bluetooth headsets."""

from types import SimpleNamespace

from whisper_flow import audio as audio_module
from whisper_flow import mic_in_use


# ----------------------------------------------------------- the recorder
class Stream:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _recorder(name, hot=True):
    rec = audio_module.AudioRecorder.__new__(audio_module.AudioRecorder)
    import threading
    rec._stream_lock = threading.Lock()
    rec._warm_stream = None
    rec._warm_timer = None
    rec._warm_device = None
    rec._warm_chunk = None
    rec._yielded = False
    rec._bluetooth_noted = False
    rec.config = SimpleNamespace(keep_mic_hot=hot)
    rec.pa = SimpleNamespace(
        get_device_info_by_index=lambda i: {"name": name},
        get_default_input_device_info=lambda: {"name": name})
    return rec


def test_a_bluetooth_headset_microphone_is_never_held(monkeypatch):
    monkeypatch.setattr(audio_module.sys, "platform", "win32")
    for name in ("Headset (Soundcore Q20i Hands-Free AG Audio)",
                 "Headset Microphone (WH-1000XM5 Hands-Free)",
                 "Microphone (Bluetooth Audio)"):
        rec = _recorder(name)
        stream = Stream()
        rec._store_warm_locked(stream, 480, (3, name))
        assert rec._warm_stream is None and stream.closed, name
        # The default device is named by asking for it.
        rec._store_warm_locked(Stream(), 480, (None, "default"))
        assert rec._warm_stream is None


def test_a_wired_or_usb_microphone_is_held_as_before(monkeypatch):
    from whisper_flow import aec_win
    monkeypatch.setattr(audio_module.sys, "platform", "win32")
    monkeypatch.setattr(aec_win, "capture_is_bluetooth", lambda *a: False)
    for name in ("Microphone (USB Audio Device)", "Headset Microphone (Jabra Evolve 40)",
                 "Microphone Array (Realtek(R) Audio)"):
        rec = _recorder(name)
        stream = Stream()
        rec._store_warm_locked(stream, 480, (1, name))
        assert rec._warm_stream is stream and not stream.closed, name


def test_a_bluetooth_microphone_with_a_plain_name_is_not_held(monkeypatch):
    """Windows 11 gives a Bluetooth headset one endpoint for both profiles,
    named plainly: "Headset (WH-1000XM4)". The bus it is on says what the
    name does not - and is asked once, not on every dictation."""
    from whisper_flow import aec_win
    monkeypatch.setattr(audio_module.sys, "platform", "win32")
    asked = []

    def on_bluetooth(wanted, same):
        asked.append(wanted)
        return True

    monkeypatch.setattr(aec_win, "capture_is_bluetooth", on_bluetooth)
    name = "Headset (WH-1000XM4)"
    rec = _recorder(name)
    for _ in range(2):
        stream = Stream()
        rec._store_warm_locked(stream, 480, (3, name))
        assert rec._warm_stream is None and stream.closed
    assert asked == [name]


def test_the_default_microphone_is_asked_about_as_the_default(monkeypatch):
    from whisper_flow import aec_win
    monkeypatch.setattr(audio_module.sys, "platform", "win32")
    asked = []
    monkeypatch.setattr(aec_win, "capture_is_bluetooth",
                        lambda wanted, same: asked.append(wanted) or False)
    rec = _recorder("Microphone (USB Audio Device)")
    held = Stream()
    rec._store_warm_locked(held, 480, (None, "default"))
    assert rec._warm_stream is held
    assert asked == [None]


def test_a_bus_that_cannot_be_read_leaves_the_microphone_held(monkeypatch):
    from whisper_flow import aec_win
    monkeypatch.setattr(audio_module.sys, "platform", "win32")

    def broken(*a):
        raise OSError("no topology")

    monkeypatch.setattr(aec_win, "capture_is_bluetooth", broken)
    rec = _recorder("Microphone (USB Audio Device)")
    held = Stream()
    rec._store_warm_locked(held, 480, (1, "Microphone (USB Audio Device)"))
    assert rec._warm_stream is held


def test_the_bus_is_read_from_the_instance_id():
    from whisper_flow import aec_win
    for bluetooth in (r"BTHENUM\{0000111e-0000-1000-8000-00805f9b34fb}_VID&0001",
                      r"BTHHFENUM\BthHFPAudio\8&2a3c1b0e&0&97",
                      r"BTHLEDEVICE\{0000184e-0000-1000-8000-00805f9b34fb}",
                      r"bthenum\lowercase"):
        assert aec_win.is_bluetooth_instance(bluetooth), bluetooth
    for wired in (r"USB\VID_046D&PID_0A87&MI_00\7&1f2", r"HDAUDIO\FUNC_01&VEN_10EC",
                  r"INTELAUDIO\CTLR_DEV_A0C8", r"SWD\MMDEVAPI\{0.0.1.00000000}", ""):
        assert not aec_win.is_bluetooth_instance(wired), wired


def test_a_meeting_makes_the_recorder_let_go_until_it_ends(monkeypatch):
    monkeypatch.setattr(audio_module.sys, "platform", "win32")
    rec = _recorder("Microphone (USB Audio Device)")
    held = Stream()
    rec._store_warm_locked(held, 480, (1, "x"))
    rec.yield_microphone()
    assert held.closed and rec._warm_stream is None
    # A dictation during the meeting still runs; its stream is not kept.
    after = Stream()
    rec._store_warm_locked(after, 480, (1, "x"))
    assert after.closed and rec._warm_stream is None
    primed = []
    monkeypatch.setattr(rec, "prime", lambda: primed.append(True))
    rec.reclaim_microphone()
    assert primed == [True] and not rec._yielded


# ------------------------------------------------------ who is using it
class Key:
    def __init__(self, values=None, children=None):
        self.values, self.children = values or {}, children or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeWinreg:
    HKEY_CURRENT_USER = "HKCU"

    def __init__(self, root):
        self.root = root

    def OpenKey(self, parent, name):
        if parent == "HKCU":
            return self.root
        try:
            return parent.children[name]
        except KeyError:
            raise OSError(name) from None

    def EnumKey(self, key, index):
        try:
            return list(key.children)[index]
        except IndexError:
            raise OSError(index) from None

    def QueryValueEx(self, key, name):
        try:
            return key.values[name], 11
        except KeyError:
            raise OSError(name) from None


def _store(**apps):
    live = {"LastUsedTimeStart": 133, "LastUsedTimeStop": 0}
    done = {"LastUsedTimeStart": 133, "LastUsedTimeStop": 134}
    packaged = {k: Key(live if v else done) for k, v in apps.items()
                if not k.startswith("C:")}
    desktop = {k: Key(live if v else done) for k, v in apps.items()
               if k.startswith("C:")}
    return Key(children={**packaged, "NonPackaged": Key(children=desktop)})


def test_a_teams_call_is_seen_and_a_finished_one_is_not():
    store = _store(**{"MSTeams_8wekyb3d8bbwe": True,
                      "C:#Program Files#Zoom#bin#Zoom.exe": False})
    assert mic_in_use.other_apps_using_microphone(FakeWinreg(store)) == [
        "MSTeams_8wekyb3d8bbwe"]
    store = _store(**{"C:#Program Files#Zoom#bin#Zoom.exe": True})
    assert mic_in_use.other_apps_using_microphone(FakeWinreg(store)) == ["Zoom.exe"]


def test_our_own_use_of_the_microphone_is_not_a_meeting():
    store = _store(**{"C:#Users#me#AppData#Local#whisper-flow#current#whisper-flow.exe": True})
    assert mic_in_use.other_apps_using_microphone(FakeWinreg(store)) == []


def test_nothing_is_reported_off_windows(monkeypatch):
    monkeypatch.setattr(mic_in_use.sys, "platform", "linux")
    assert mic_in_use.other_apps_using_microphone() == []



class _Stop(BaseException):
    """Ends the watcher's loop: it catches Exception so as never to die."""


def _watch(monkeypatch, readings, recording):
    """Run the meeting watcher over `readings`; return what it asked of the
    recorders. `recording` is the daemon's is_recording during each poll."""
    from whisper_flow import daemon as daemon_module

    d = daemon_module.WhisperFlowDaemon.__new__(daemon_module.WhisperFlowDaemon)
    calls = []
    d._each_recorder = calls.append
    polls = list(zip(readings, recording))

    def poll(*a):
        seen, d.is_recording = polls.pop(0)
        return seen

    def sleep(_):
        if not polls:
            raise _Stop

    monkeypatch.setattr(mic_in_use, "other_apps_using_microphone", poll)
    monkeypatch.setattr(daemon_module.time, "sleep", sleep)
    monkeypatch.setattr(daemon_module, "log", lambda *a: None)
    try:
        d._watch_meetings()
    except _Stop:
        pass
    return calls


def test_the_daemon_yields_for_a_call_and_reclaims_after_it(monkeypatch):
    calls = _watch(monkeypatch, [["Teams"], ["Teams"], [], []],
                   [False] * 4)
    assert calls == ["yield_microphone", "reclaim_microphone"]


def test_the_microphone_is_not_reclaimed_mid_dictation(monkeypatch):
    calls = _watch(monkeypatch, [["Teams"], [], []], [False, True, False])
    # Not while the dictation runs; on the next poll after it.
    assert calls == ["yield_microphone", "reclaim_microphone"]
    calls = _watch(monkeypatch, [["Teams"], []], [False, True])
    assert calls == ["yield_microphone"]

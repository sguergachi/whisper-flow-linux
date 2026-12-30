"""Tests for the GTK4 settings window.

pystray drags Gtk 3 into this pytest process at collection time, and Gtk 3
and Gtk 4 cannot share a process - so the window is exercised in a fresh
interpreter, which is also how the app itself runs it. Needs GTK4,
libadwaita and a display; skips cleanly where any are missing.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_PROBE = """
import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk
Gtk.init()
"""

_CHILD = """
import os, sys
sys.path.insert(0, sys.argv[1] + "/src")
config_dir, scenario = sys.argv[2], sys.argv[3]
os.environ["WHISPER_FLOW_CONFIG_DIR"] = config_dir
if scenario == "mic_race":
    # A configured device, so the placeholder dropdown has two entries and
    # there is something to change the selection *to* before the real list
    # lands. Without one the placeholder holds only "Default" and the window
    # this tests cannot be entered.
    os.environ["MIC_DEVICE_INDEX"] = "0"    # the name settings_def writes
elif scenario == "mic_remap":
    # Saved DirectSound index from the Windows screenshot. The real list
    # will not include 12; rematch must land on the WASAPI twin.
    os.environ["MIC_DEVICE_INDEX"] = "12"
elif scenario == "mic_renumbered":
    # Chosen as the Realtek at 17; a USB headset plugged in since took 17.
    os.environ["MIC_DEVICE_INDEX"] = "17"
    os.environ["MIC_DEVICE_NAME"] = "Microphone (2- Realtek(R) Audio)"
elif scenario == "reset_hotkeys":
    # Both shortcuts saved away from their defaults, the way someone who
    # has been trying keys out arrives at the page.
    with open(os.path.join(config_dir, ".env"), "w", encoding="utf-8") as fh:
        fh.write("WHISPER_FLOW_HOTKEY_TRANSCRIBE=ctrl+alt+k\\n"
                 "WHISPER_FLOW_HOTKEY_AUTO_TRANSCRIBE=ctrl+shift+j\\n")

import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GLib, Gtk, Gdk, Pango

from whisper_flow import settings_def, settings_gtk

import threading
_gate = threading.Event()
if scenario != "mic_race":
    _gate.set()

def _devices():
    # Held shut for mic_race, so "before the list arrives" is a state the
    # test controls rather than a race it hopes to win. This is what the
    # real enumeration does anyway: it blocks, for as long as PortAudio
    # takes to walk four host APIs.
    _gate.wait(10)
    return [(0, "Built-in mic")]

# Kept, because one scenario is about the enumeration itself. Every other
# scenario replaces it so that building the window cannot reach PortAudio,
# and mic_host_api was reading its own stub back: it asserted on the names
# the real function builds and got "Built-in mic".
_real_enumerate_mics = settings_gtk._enumerate_mics
_real_list_input_devices = lambda: _real_enumerate_mics()[0]
settings_gtk._list_input_devices = _devices
# The window loads through _enumerate_mics; delegate it to the stubbed
# list so no scenario reaches PortAudio through that name either.
settings_gtk._enumerate_mics = lambda: (settings_gtk._list_input_devices(), "")
# A saved unsupported index rematches on a worker. Tests that do not
# stub this would open the real audio system.
settings_gtk._remap_unsupported_mic = lambda index: None
# Save restarts the daemon by default; tests must not kill a real process.
settings_gtk.restart.restart_daemon = lambda: (True, "ok")
if scenario == "mic_remap":
    settings_gtk._list_input_devices = lambda: [
        (0, "Microsoft Sound Mapper - Input (MME)"),
        (1, "Microphone (Logi USB Headset) (MME)"),
        (2, "Microphone (2- Realtek(R) Audio) (MME)"),
        (17, "Microphone (2- Realtek(R) Audio) (WASAPI)"),
        (18, "Microphone (Logi USB Headset) (WASAPI)"),
    ]
    settings_gtk._remap_unsupported_mic = (
        lambda index: 18 if index == 12 else None)
if scenario == "mic_renumbered":
    settings_gtk._list_input_devices = lambda: [
        (17, "Headset Microphone (USB)"),
        (19, "Microphone (2- Realtek(R) Audio)"),
    ]
if scenario == "mic_clean":
    settings_gtk._list_input_devices = lambda: [
        (18, "Microphone (Logi USB Headset)"),
        (17, "Microphone (2- Realtek(R) Audio)"),
    ]
Gtk.init()
w = settings_gtk.SettingsWindow()
w.config.config_dir = config_dir


def _walk(widget):
    yield widget
    child = widget.get_first_child()
    while child is not None:
        yield from _walk(child)
        child = child.get_next_sibling()


def pump(until, seconds=10.0):
    \"\"\"Drive the main loop, as the real window has one driving it.

    The microphone list is enumerated on a thread and applied from an idle
    callback - opening PortAudio is far too slow to do before the window can
    be shown. Nothing here runs a main loop, so without this the dropdown
    still holds only the placeholder.
    \"\"\"
    import time
    context = GLib.MainContext.default()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        context.iteration(False)
        if until():
            return True
        time.sleep(0.005)
    return False


def mic_row():
    return w._rows["mic_device_index"]


def mics_listed():
    # By name, not by count. The placeholder already holds two entries when
    # a device is configured - "Default" and the bare index - so counting
    # them says the list has arrived before it has.
    model = mic_row().get_model()
    return any("Built-in mic" in (model.get_string(i) or "")
               for i in range(model.get_n_items()))

if scenario == "rows_exist":
    for field in settings_def.FIELDS:
        assert field.key in w._rows, f"no row for {field.key}"
elif scenario == "load":
    assert w._rows["max_recording_duration"].get_value() == 400
    assert w._rows["live_transcription"].get_active() is True
    mic = w._rows["mic_device_index"]
    assert mic.get_model().get_string(mic.get_selected()) == "System default"
elif scenario == "models":
    from whisper_flow.backend import MODELS, model_kind
    # Parakeet is offered only where our worker is installed; here it is not.
    assert set(w._model_checks) == {m for m in MODELS if model_kind(m) == "whisper"}
elif scenario == "gpu_model_fetches_engine":
    # Choosing a GPU model on a machine still on the CPU engine fetches the
    # engine, not just the weights; a CPU model downloads as before.
    w.backend.needs_gpu_upgrade = lambda: True
    engine, plain = [], []
    w._start_engine_download = lambda model="ggml-large-v3-turbo": engine.append(model)
    real_install = w.backend.install
    w.backend.install = lambda model, **kw: plain.append(model) or False
    w._start_download("ggml-large-v3-turbo")
    assert engine == ["ggml-large-v3-turbo"], engine
    w._start_download("ggml-medium.en-q8_0")
    assert engine == ["ggml-large-v3-turbo"]
    assert pump(lambda: plain == ["ggml-medium.en-q8_0"]), plain
    # Already on disk: selecting it is enough to start the engine fetch.
    check = Gtk.CheckButton()
    check.set_active(True)
    w._gpu_model_chosen(check, "ggml-large-v3-turbo")
    assert engine == ["ggml-large-v3-turbo"] * 2, engine
    w.backend.needs_gpu_upgrade = lambda: False
    w._gpu_model_chosen(check, "ggml-large-v3-turbo")
    assert len(engine) == 2, "a GPU engine already here: nothing to fetch"
    w.backend.install = real_install
elif scenario == "save":
    w._rows["live_interval"].set_value(1.4)
    w._on_save()
    # Immediate toast is "Saving…" - write + restart finish off-thread.
    assert "Saving" in (w._last_toast_title or "")
    assert pump(lambda: (
        not w._working
        and os.path.exists(config_dir + "/.env")
        and (w._last_toast_title or "") == "Saved"
    )), f"async save never finished: toast={w._last_toast_title!r}"
elif scenario == "save_toast_under_pointer":
    # The toast comes up where Save was, under the pointer that clicked it,
    # and libadwaita stops a toast's clock while it is hovered. So the
    # result must take "Saving…" down itself: left to time out, "Saving…"
    # stayed for as long as the mouse did, with "Saved" queued behind it.
    added = []
    real_add = w._toasts.add_toast

    def recording(toast):
        added.append(toast)
        real_add(toast)

    w._toasts.add_toast = recording
    w.present()
    assert pump(lambda: w.get_visible())

    def check(start, label):
        before = len(added)
        start()
        waiting = [t for t in added[before:] if t.get_title().endswith("…")]
        assert waiting, f"{label}: no progress toast"
        gone = []
        waiting[0].connect("dismissed", lambda *_: gone.append(1))
        assert pump(lambda: not w._working), f"{label} never finished"
        # Well inside the 8s a toast lives on its own clock.
        assert pump(lambda: gone, 2.0), (
            f"{waiting[0].get_title()!r} outlived {label}: under the pointer "
            f"it would never go")
        assert [t.get_title() for t in added[before:]][-1] != (
            waiting[0].get_title())

    w._rows["live_interval"].set_value(1.4)
    check(w._on_save, "the save")
    check(lambda: w._restart_daemon("Restarting…", "Restarted",
                                    "Couldn't restart"), "the restart")
elif scenario == "mic_full_name":
    # AdwComboRow caps the closed value at twenty characters: "System
    # default · Mi…" on a row with room for the whole name.
    assert pump(mics_listed), "the microphone list never arrived"
    name = "Microphone (Logi USB Headset)"
    w._apply_mics([(18, name), (17, "Microphone (2- Realtek(R) Audio)")],
                  None, name)
    mic = mic_row()
    mic.set_selected(0)
    # Chosen before the window is up: under xvfb a page switched to after
    # the first frame is not always laid out again.
    w._stack.set_visible_child_name("dictation")
    w.present()
    assert pump(lambda: w.get_mapped() and w.get_width() > 0)
    width = w.get_width()
    # Less Windows' "Microphone (...)" around it, on a row titled
    # Microphone; the tooltip keeps the name as the list spells it.
    wanted = "System default · Logi USB Headset"

    def value_label():
        for widget in _walk(mic):
            if isinstance(widget, Gtk.Label) and widget.get_text() == wanted:
                return widget
        return None

    assert pump(lambda: value_label() is not None
                and value_label().get_mapped()
                and value_label().get_width() > 0), (
        "the Device row never showed the system default")
    pump(lambda: False, 0.3)
    label = value_label()
    assert not label.get_layout().is_ellipsized(), (
        f"the Device row cut {wanted!r} short at {label.get_width()}px")
    assert label.get_tooltip_text() == f"System default · {name}"
    assert w.get_width() == width, "showing the name resized the window"
elif scenario == "window_height":
    # "Make the window a bit taller" - 820, but never taller than the
    # shortest screen can show, since the window cannot be resized.
    monitors = Gdk.Display.get_default().get_monitors()
    shortest = min(monitors.get_item(i).get_geometry().height
                   for i in range(monitors.get_n_items()))
    assert settings_gtk.HEIGHT == 820
    assert w._height == max(480, min(820, shortest - settings_gtk.SCREEN_MARGIN)), (
        w._height, shortest)
    for fake, want in ((1080, 820), (768, 696), (400, 480)):
        class _Geo:
            height = fake
        class _Mon:
            def get_geometry(self):
                return _Geo()
        class _List:
            def get_n_items(self):
                return 1
            def get_item(self, i):
                return _Mon()
        class _Display:
            def get_monitors(self):
                return _List()
        real = settings_gtk.Gdk.Display.get_default
        settings_gtk.Gdk.Display.get_default = staticmethod(lambda: _Display())
        try:
            assert settings_gtk._window_height() == want, (fake, want)
        finally:
            settings_gtk.Gdk.Display.get_default = real
elif scenario == "save_write_fail":
    # Disk error must not claim success, and must leave edits dirty.
    def _boom(*_a, **_k):
        raise PermissionError(13, "Permission denied",
                              config_dir + "/.env")
    settings_gtk.envfile.set_values = _boom
    w.present()
    assert pump(lambda: w.get_visible())
    w._rows["live_interval"].set_value(1.4)
    w._refresh_dirty()
    assert w._banner.get_revealed(), "dirty strip never appeared before save"
    w._on_save()
    assert pump(lambda: (
        not w._working
        and "Couldn't save" in (w._last_toast_title or "")
    )), f"write failure never toasted: {w._last_toast_title!r}"
    # The headline says what failed; the reason is right under it.
    shown = (w._last_toast_title or "") + " " + (
        w._last_error_dialog.get_body() if w._last_error_dialog else "")
    # In words ("isn't allowed to write"); Copy error keeps the raw text.
    assert "isn't allowed to write" in shown, shown
    assert not os.path.exists(config_dir + "/.env"), "failed write created .env"
    # Dirty banner returns so the user can try again or Cancel.
    assert pump(lambda: w._banner.get_revealed()), (
        "dirty strip stayed hidden after a failed save")
elif scenario == "save_restart_fail":
    # .env is written; only restart fails - toast offers Retry. Keep mic
    # ready is set up once, at startup, so saving it restarts.
    settings_gtk.restart.restart_daemon = lambda: (False, "unit missing")
    hot = not w._rows["keep_mic_hot"].get_active()
    w._rows["keep_mic_hot"].set_active(hot)
    w._on_save()
    assert pump(lambda: (
        not w._working
        and os.path.exists(config_dir + "/.env")
        and "couldn't restart" in (w._last_toast_title or "").lower()
    )), f"restart failure never toasted: {w._last_toast_title!r}"
    # Values are committed (file on disk); dirty strip stays clear.
    assert w._rows["keep_mic_hot"].get_active() is hot
    assert not w._banner.get_revealed()
    print("HOT", "true" if hot else "false")
elif scenario == "save_live_no_restart":
    # Silence to stop, live typing and the rest are read by the daemon at
    # its next recording: saving them takes nothing down.
    calls = []

    def counting_restart():
        calls.append(1)
        return False, "should not have been called"
    settings_gtk.restart.restart_daemon = counting_restart
    w._rows["live_interval"].set_value(1.4)
    w._rows["auto_stop_silence_duration"].set_value(42.0)
    w._rows["live_transcription"].set_active(
        not w._rows["live_transcription"].get_active())
    w._on_save()
    assert pump(lambda: (
        not w._working and (w._last_toast_title or "") == "Saved"
    )), f"live save never finished: toast={w._last_toast_title!r}"
    assert calls == [], "a live-only save restarted the daemon"
elif scenario == "restart_fail_dialog":
    # The same failure now offers Copy error and Retry, and the toast title
    # the old surface used is still the one reported.
    settings_gtk.restart.restart_daemon = lambda: (False, "unit missing")
    w._rows["keep_mic_hot"].set_active(not w._rows["keep_mic_hot"].get_active())
    w._on_save()
    assert pump(lambda: not w._working), "async save never finished"
    assert "couldn't restart" in (w._last_toast_title or "").lower()
    dialog = w._last_error_dialog
    assert dialog is not None, "no error dialog after a failed restart"
    assert dialog.has_response("retry"), "dialog lost the Retry button"
    assert dialog.has_response("copy"), "dialog lost the Copy error button"
    assert "unit missing" in (dialog.get_body() or "")
elif scenario == "capture_group_switch":
    # Linux delivers Ctrl+Shift+Space as ISO_Next_Group (the layout-switch
    # shortcut) while the modifiers are held; the capture must still record
    # the space, or the user saves "ctrl+shift" and every Ctrl+Shift chord
    # starts a dictation. Without a modifier held the keysym stays a plain
    # layout toggle and is not recorded at all.
    row = w._rows["hotkey_transcribe"]
    controller = None
    for c in row.observe_controllers():
        if isinstance(c, Gtk.EventControllerKey):
            controller = c
            break
    assert controller is not None, "hotkey row has no key controller"
    # Keys go nowhere until the row is clicked: Tab still moves focus.
    assert controller.emit("key-pressed", Gdk.KEY_Tab, 0, 0) is False
    assert row.get_text() == "super+alt", row.get_text()
    row.start_capture()
    held = (Gdk.ModifierType.CONTROL_MASK | Gdk.ModifierType.SHIFT_MASK)
    controller.emit("key-pressed", Gdk.KEY_Control_L, 0,
                    Gdk.ModifierType.CONTROL_MASK)
    controller.emit("key-pressed", Gdk.KEY_Shift_L, 0, held)
    controller.emit("key-pressed", Gdk.KEY_ISO_Next_Group, 0, held)
    assert row.get_text() == "ctrl+shift+space", row.get_text()
    # A layout toggle pressed on its own must not type junk or alter the
    # recorded chord.
    controller.emit("key-pressed", Gdk.KEY_ISO_Next_Group, 0, 0)
    assert row.get_text() == "ctrl+shift+space", row.get_text()
elif scenario == "capture_flow":
    row = w._rows["hotkey_auto_transcribe"]
    controller = next(c for c in row.observe_controllers()
                      if isinstance(c, Gtk.EventControllerKey))
    before = row.get_text()
    caps = lambda: [x.get_label() for x in _walk(row)
                    if isinstance(x, Gtk.Label) and x.has_css_class("hotkey-cap")]
    hints = lambda: [x.get_label() for x in _walk(row)
                     if isinstance(x, Gtk.Label) and x.has_css_class("hotkey-hint")]
    # Windows calls the key by the name printed on it.
    meta = "Win" if sys.platform == "win32" else "Super"
    assert caps() == ["Ctrl", meta, "Alt"], caps()

    # Escape puts the old shortcut back.
    row.emit("activated")
    assert row.capturing()
    assert hints() == ["Press keys…"], hints()
    controller.emit("key-pressed", Gdk.KEY_Control_L, 0, 0)
    assert row.get_text() == "ctrl"
    controller.emit("key-pressed", Gdk.KEY_Escape, 0, Gdk.ModifierType.CONTROL_MASK)
    assert not row.capturing() and row.get_text() == before, row.get_text()

    # A chord, then letting go of every key, ends the capture with it.
    row.emit("activated")
    mask = Gdk.ModifierType.CONTROL_MASK
    controller.emit("key-pressed", Gdk.KEY_Control_L, 0, 0)
    controller.emit("key-pressed", Gdk.KEY_k, 0, mask)
    assert row.capturing()
    controller.emit("key-released", Gdk.KEY_k, 0, mask)
    controller.emit("key-released", Gdk.KEY_Control_L, 0, mask)
    assert not row.capturing(), "letting go of every key did not end the capture"
    assert row.get_text() == "ctrl+k" and caps() == ["Ctrl", "K"], caps()

    # Backspace clears the binding, and the row says so.
    row.emit("activated")
    controller.emit("key-pressed", Gdk.KEY_BackSpace, 0, 0)
    assert not row.capturing() and row.get_text() == ""
    assert hints() == ["Not set"], hints()
elif scenario == "cancel":
    # Discard unsaved edits without writing .env or restarting.
    w.present()
    assert pump(lambda: w.get_visible())
    before = w._rows["live_interval"].get_value()
    w._rows["live_interval"].set_value(1.4)
    w._refresh_dirty()
    assert w._banner.get_revealed(), "dirty strip never appeared"
    w._on_cancel()
    assert abs(w._rows["live_interval"].get_value() - before) < 1e-6, (
        "Cancel left the edited value in place")
    assert not w._banner.get_revealed(), "dirty strip stayed after Cancel"
    assert "discard" in w._last_toast_title.lower()
    assert not (config_dir + "/.env" and __import__("os").path.exists(
        config_dir + "/.env")), "Cancel wrote the .env"
elif scenario == "reset_defaults_state":
    # Nothing saved: the shortcuts are the defaults, so there is nothing to
    # reset and the button is greyed out - there, not hidden, so nothing on
    # the page moves when it comes back.
    from whisper_flow.config import default_hotkeys
    button = w._reset_hotkeys_button
    assert button is not None, "Hotkeys has no reset button"
    assert button.get_label() == "Reset to defaults", button.get_label()
    assert button.has_css_class("quiet-action"), "not the outlined button"
    assert not button.has_css_class("suggested-action"), (
        "Save is the one filled button in the window")
    host = w._page_hosts["hotkeys"]
    assert button in list(_walk(host)), "the button is not on Hotkeys"
    # At the foot of the page: below the Shortcuts card, the last group.
    groups = [x for x in _walk(host) if isinstance(x, Adw.PreferencesGroup)]
    assert button in list(_walk(groups[-1])), "the button is not at the bottom"
    assert button not in list(_walk(groups[-2]))
    assert button.get_visible()
    assert not button.get_sensitive(), "defaults, and reset still offered"
    tip = button.get_tooltip_text() or ""
    assert "Push to talk" in tip and "Auto-transcribe" in tip, tip

    # A shortcut recorded by keys, not set in code: ending the capture
    # brings the button back at once, without waiting for the poll.
    row = w._rows["hotkey_transcribe"]
    controller = next(c for c in row.observe_controllers()
                      if isinstance(c, Gtk.EventControllerKey))
    row.emit("activated")
    mask = Gdk.ModifierType.CONTROL_MASK
    controller.emit("key-pressed", Gdk.KEY_Control_L, 0, 0)
    controller.emit("key-pressed", Gdk.KEY_k, 0, mask)
    controller.emit("key-released", Gdk.KEY_k, 0, mask)
    controller.emit("key-released", Gdk.KEY_Control_L, 0, mask)
    assert row.get_text() == "ctrl+k", row.get_text()
    assert button.get_sensitive(), "a changed shortcut, and no way back"

    # Recorded back to the default by hand - in another order, since a
    # chord is a set - and there is nothing left to reset.
    row.set_text("alt+super")
    w._refresh_dirty()
    assert not button.get_sensitive(), "the default, recorded again"

    # Discard follows too.
    w.present()
    assert pump(lambda: w.get_visible())
    row.set_text("ctrl+k")
    w._refresh_dirty()
    assert button.get_sensitive()
    w._on_cancel()
    assert row.get_text() == default_hotkeys()["transcribe"], row.get_text()
    assert not button.get_sensitive(), "discarded, and reset still offered"
elif scenario == "reset_hotkeys":
    # Saved away from the defaults: the button is offered, and pressing it
    # is an edit like any other - the rows show the defaults, the save bar
    # comes up, and Save writes them where the daemon reads them.
    from whisper_flow.config import default_hotkeys, reload_config
    defaults = default_hotkeys()
    button = w._reset_hotkeys_button
    transcribe = w._rows["hotkey_transcribe"]
    auto = w._rows["hotkey_auto_transcribe"]
    assert transcribe.get_text() == "ctrl+alt+k", transcribe.get_text()
    assert auto.get_text() == "ctrl+shift+j", auto.get_text()
    w.present()
    assert pump(lambda: w.get_visible())
    w._stack.set_visible_child_name("hotkeys")
    w._refresh_dirty()
    assert button.get_sensitive(), "saved shortcuts differ, reset greyed out"
    assert not w._banner.get_revealed()

    button.emit("clicked")
    assert transcribe.get_text() == defaults["transcribe"], transcribe.get_text()
    assert auto.get_text() == defaults["auto_transcribe"], auto.get_text()
    assert not button.get_sensitive(), "reset done, and still offered"
    assert w._banner.get_revealed(), "the reset is not waiting to be saved"
    assert w._stack.get_visible_child_name() == "hotkeys"

    w._on_save()
    assert pump(lambda: (
        not w._working and (w._last_toast_title or "") == "Saved"
    )), f"async save never finished: toast={w._last_toast_title!r}"
    assert not w._banner.get_revealed(), "saved, and still unsaved changes"
    assert not button.get_sensitive()
    # What the daemon will read when Save restarts it.
    again = reload_config(config_dir)
    assert again.hotkey_transcribe == defaults["transcribe"]
    assert again.hotkey_auto_transcribe == defaults["auto_transcribe"]
elif scenario == "invalid":
    w._rows["hotkey_transcribe"].set_text("super++alt")
    w._on_save()
    # Validation runs on idle so the click handler never blocks.
    assert pump(lambda: "empty key name" in (w._last_toast_title or "")), (
        w._last_toast_title)
    assert not w._working
elif scenario == "cleared":
    assert pump(mics_listed), "the microphone list never arrived"
    mic = mic_row()
    mic.set_selected(1)
    w._on_save()
    assert pump(lambda: (
        not w._working and os.path.exists(config_dir + "/.env")
    )), "async save never wrote .env"
elif scenario == "daemon_moved_on":
    # The daemon restarts and comes up on a different model. The page exists
    # to say which model is in use, so it has to stop saying the old one.
    w.present()
    assert pump(lambda: w.get_visible()), "window never became visible"
    before = w._current_model
    w._rows["hotkey_transcribe"].set_text("ctrl+alt+k")   # an unsaved edit
    w._stack.set_visible_child_name("hotkeys")
    settings_gtk.restart.daemon_pid = lambda: 4242
    w.backend.working_model = lambda: "ggml-medium.en-q8_0"
    assert before != "ggml-medium.en-q8_0", "nothing would change"

    assert w._watch_the_daemon() is True
    assert w._current_model == "ggml-medium.en-q8_0"
    # Rebuild applies radio state via the main loop; without a turn, get_active
    # can still read the previous widget on a slow Windows runner.
    assert pump(lambda: (
        "ggml-medium.en-q8_0" in w._model_checks
        and w._model_checks["ggml-medium.en-q8_0"].get_active()
    )), "the radio stayed on the model the daemon has stopped using"
    # Without dragging the user off the page they were on, and without
    # throwing away what they had typed on it.
    assert w._stack.get_visible_child_name() == "hotkeys"
    assert w._rows["hotkey_transcribe"].get_text() == "ctrl+alt+k"
    subtitle = w._status_label.get_text() or ""
    assert subtitle == "Running", f"status says {subtitle!r}"
    # The pid is for debugging, so it is in the tooltip, not the row.
    tip = w._status_row.get_tooltip_text() or ""
    assert "4242" in tip, f"pid missing from the status tooltip: {tip!r}"
elif scenario == "unsaved_model_choice":
    # Same restart, but this time the user has picked a model and not saved
    # it. That choice is theirs and outranks what the daemon is doing.
    #
    # Two models on disk, because an uninstalled one refuses to be chosen -
    # the radio snaps straight back off - so there would be no choice to
    # keep. The larger is what working_model() settles on.
    import pathlib
    models = pathlib.Path(config_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    for name in ("ggml-large-v3-turbo", "ggml-base.en-q8_0"):
        (models / f"{name}.bin").write_bytes(b"not a model")
    w.present()
    assert pump(lambda: w.get_visible())
    w._current_model = w.backend.working_model()
    w._rebuild_speech_page()

    # Whichever of the two the backend settles on, the user picks the other.
    # Not a fixed name: which one wins is working_model()'s business - the
    # configured one where it is present, the largest otherwise - and this is
    # not the test that pins that down. It needs a model that can be chosen
    # (installed) and that is not already in use (a real choice).
    installed = ("ggml-large-v3-turbo", "ggml-base.en-q8_0")
    assert w._current_model in installed, w._current_model
    other = next(name for name in installed if name != w._current_model)

    w._model_checks[other].set_active(True)
    assert w._selected_model() == other, "the choice never took"

    w.backend.working_model = lambda: "ggml-medium.en-q8_0"
    w._watch_the_daemon()
    assert w._current_model == "ggml-medium.en-q8_0"
    assert w._model_checks[other].get_active(), (
        "a daemon restart took the model choice away from the user")
elif scenario == "tab_order_after_rebuild":
    # ViewStack.add_* appends. Replacing only Speech used to leave the tabs
    # as Hotkeys | Dictation | General | Speech. That rebuild runs on every
    # open (_reload_from_disk), so the order has to survive it.
    def names():
        pages = w._stack.get_pages()
        return [pages.get_item(i).get_name()
                for i in range(pages.get_n_items())]
    expected = [s.lower() for s in settings_def.SECTIONS]
    assert names() == expected, names()
    w._rebuild_speech_page()
    assert names() == expected, names()
    # And again: open reloads, which rebuilds, which must not walk the tab
    # further right each time.
    w._rebuild_speech_page()
    assert names() == expected, names()
elif scenario == "nothing_to_see":
    # Nobody is looking, so nothing is read and nothing is rebuilt.
    called = []
    w.backend.working_model = lambda: called.append("read") or "x"
    assert not w.get_visible()
    assert w._watch_the_daemon() is True
    assert called == [], "an unseen window went to the disk anyway"
elif scenario == "prewarm_waits":
    # Built, but nobody has asked for it: it must not appear on its own, and
    # it must not sit there polling rows nobody can see.
    assert not w.get_visible(), "a window built in advance showed itself"
    w._banner.set_revealed(True)
    assert w._refresh_dirty() is True        # the timer stays alive
    assert w._banner.get_revealed(), "an unseen window was diffed anyway"
elif scenario == "prewarm_shows":
    assert not w.get_visible()
    w.show_for_click()
    assert pump(lambda: w.get_visible()), "the window never came up"
    # Tray click must raise even when the window was already open.
    w.show_for_click()
    assert w.get_visible()
elif scenario == "show_storm":
    # The tray click storm the Windows log showed: ~20 shows in a couple of
    # seconds, because clicks queue while the daemon's message loop is
    # stalled and then all arrive at once. The window must survive it, and
    # the raise work must be coalesced - one present/finish cycle per state
    # change, not one per click (which is the churn the settings process
    # died under with 0xC0000005).
    finished = []
    orig_finish = w._finish_raise

    def counting():
        finished.append(1)
        return orig_finish()

    w._finish_raise = counting
    for _ in range(20):
        w.show_for_click()
    assert pump(lambda: w.get_visible()), "the window never came up"
    # Let the 120ms slow-WM retry fire as well.
    pump(lambda: False, seconds=0.4)
    assert w.get_visible()
    assert len(finished) == 2, (
        f"the raise cycle ran {len(finished)} times for 20 clicks "
        f"(expect one idle + one 120ms retry)")
elif scenario == "prewarm_rereads":
    # The .env is written after this window was built, which is the ordinary
    # case for one built at login: the daemon downloads a model or writes a
    # setting hours before anyone opens this.
    #
    # Use the configured directory through the real lookup, just as Save does.
    assert w._rows["max_recording_duration"].get_value() == 400
    with open(config_dir + "/.env", "w") as fh:
        # Escaped: this source is a string in the test that runs it, so a bare
        # newline here ends that string rather than reaching the child.
        fh.write("WHISPER_FLOW_MAX_RECORDING_DURATION=420\\n")
    w.show_for_click()
    assert pump(lambda: w._rows["max_recording_duration"].get_value() == 420), (
        f"the window showed the config as it was when it was built "
        f"({w._rows['max_recording_duration'].get_value()}), not as it is now")
elif scenario == "mic_race":
    # Change the selection before the enumeration lands. That window is
    # exactly as long as PortAudio takes to walk four host APIs, which is
    # the whole reason the enumeration was moved off this thread.
    mic = mic_row()
    assert not mics_listed(), "the list was not deferred at all"
    assert mic.get_model().get_n_items() == 2, "no configured device to leave"
    mic.set_selected(0)                     # back to Default, unsaved
    assert mic.get_model().get_string(mic.get_selected()) == "System default"

    _gate.set()                             # now let the enumeration finish
    assert pump(mics_listed), "the microphone list never arrived"
    after = mic.get_model().get_string(mic.get_selected())
    assert after == "System default", (
        f"the pending selection was reverted to {after!r} when the device "
        f"list arrived; the choice was taken from the saved baseline rather "
        f"than from the row")
elif scenario == "mic_host_api":
    # PortAudio lists every microphone once per Windows audio API, so the
    # same headset is four entries with the same name and four indices.
    # DirectSound freezes Test; WDM-KS is exclusive - both are hidden.
    # WASAPI and MME stay, with the API on the label so they differ.
    import types
    fake = types.ModuleType("pyaudio")

    class _PA:
        devices = [
            {"name": "Headset", "maxInputChannels": 1, "hostApi": 0},
            {"name": "Headset", "maxInputChannels": 1, "hostApi": 1},
            {"name": "Headset", "maxInputChannels": 1, "hostApi": 2},
            {"name": "Headset", "maxInputChannels": 1, "hostApi": 3},
            {"name": "Speakers", "maxInputChannels": 0, "hostApi": 2},
        ]
        apis = [
            {"name": "MME"},
            {"name": "Windows DirectSound"},
            {"name": "Windows WASAPI"},
            {"name": "Windows WDM-KS"},
        ]

        def get_device_count(self):
            return len(self.devices)

        def get_device_info_by_index(self, i):
            return self.devices[i]

        def get_host_api_info_by_index(self, i):
            return self.apis[i]

        def terminate(self):
            pass

    fake.PyAudio = _PA
    sys.modules["pyaudio"] = fake

    listed = _real_list_input_devices()
    # One physical microphone, once, on WASAPI, under its plain name:
    # no MME twin, no API suffix and no index for a person to decode.
    assert listed == [(2, "Headset")], listed
    # Outputs, DirectSound and WDM-KS are left out.
    assert all("Speakers" not in name for _, name in listed)
    assert all("DirectSound" not in name for _, name in listed)
    assert all("WDM" not in name for _, name in listed)
    assert settings_gtk._host_api_supported("WASAPI")
    assert settings_gtk._host_api_supported("MME")
    assert settings_gtk._host_api_supported("ALSA")
    assert not settings_gtk._host_api_supported("DirectSound")
    assert not settings_gtk._host_api_supported("WDM-KS")
elif scenario == "mic_remap":
    # Device 12 is the saved DirectSound row. It must not stay selected
    # as "(unsupported - pick WASAPI)"; the WASAPI twin (18) is picked.
    def remapped():
        model = mic_row().get_model()
        return any("WASAPI" in (model.get_string(i) or "")
                   for i in range(model.get_n_items()))
    assert pump(remapped), "the rematched microphone list never arrived"
    mic = mic_row()
    model = mic.get_model()
    labels = [model.get_string(i) for i in range(model.get_n_items())]
    assert not any("unsupported" in (label or "").lower() for label in labels), (
        labels)
    chosen = model.get_string(mic.get_selected())
    assert chosen is not None and "Logi" in chosen, chosen
    assert w._choice_values.get("mic_device_index") == "18"
    # Rematch is not a user edit: opening settings is not dirty.
    w._refresh_dirty()
    assert not w._banner.get_revealed(), "rematch looked like an unsaved change"
elif scenario == "mic_renumbered":
    def listed():
        model = mic_row().get_model()
        return any("USB" in (model.get_string(i) or "")
                   for i in range(model.get_n_items()))
    assert pump(listed), "the microphone list never arrived"
    # The saved microphone, where it is now - not what took its number.
    assert w._choice_values.get("mic_device_index") == "19"
    w._refresh_dirty()
    assert not w._banner.get_revealed(), "following the name looked unsaved"
    # Choosing another saves its name with its number.
    w._choice_values["mic_device_index"] = "17"
    w._on_save()
    assert pump(lambda: not w._working), "the save never finished"
    import pathlib
    env = (pathlib.Path(config_dir) / ".env").read_text(encoding="utf-8")
    assert "MIC_DEVICE_INDEX=17" in env, env
    assert 'MIC_DEVICE_NAME="Headset Microphone (USB)"' in env, env
elif scenario == "mic_clean":
    # The dropdown as a person sees it: system default first, then one
    # clean name per microphone. Nothing in it needs decoding.
    def listed():
        model = mic_row().get_model()
        return any("Logi" in (model.get_string(i) or "")
                   for i in range(model.get_n_items()))
    assert pump(listed), "the microphone list never arrived"
    model = mic_row().get_model()
    labels = [model.get_string(i) for i in range(model.get_n_items())]
    assert labels == [
        "System default",
        "Microphone (Logi USB Headset)",
        "Microphone (2- Realtek(R) Audio)",
    ], labels
    for label in labels:
        for jargon in ("WASAPI", "MME", "DirectSound", "WDM-KS"):
            assert jargon not in label, labels
    assert not any(label[:1].isdigit() and ":" in label for label in labels), (
        labels)
    # And the system-default row names its microphone when that is known.
    w._apply_mics(
        [(18, "Microphone (Logi USB Headset)")], None,
        "Microphone (Logi USB Headset)")
    model = mic_row().get_model()
    labels = [model.get_string(i) for i in range(model.get_n_items())]
    assert labels[0] == (
        "System default · Microphone (Logi USB Headset)"), labels
elif scenario == "save_no_combo_read":
    # Dirty-poll and Save used to call ComboRow.get_selected(). With the
    # device popover open that re-enters GTK and freezes the window.
    w.present()
    assert pump(lambda: w.get_visible())
    assert pump(mics_listed), "the microphone list never arrived"
    mic = mic_row()
    reads = []
    orig = mic.get_selected

    def counting():
        reads.append(1)
        return orig()

    mic.get_selected = counting
    w._refresh_dirty()
    w._on_save()
    assert pump(lambda: not w._working), "async save never finished"
    assert reads == [], (
        f"ComboRow.get_selected was called {len(reads)} times from "
        f"dirty-poll or Save; that freezes the open device list")
elif scenario == "mic_selected":
    # Which device is in use, in the open list. Replacing the factory to stop
    # it ellipsizing the names also dropped the tick the stock one draws, so
    # the list showed twenty near-identical names and no sign of the one
    # already chosen.
    #
    # Driven through a list view of our own rather than by opening the
    # popover: the factory is what is under test, and it builds the same rows
    # either way, while the popover's insides are libadwaita's business and
    # change between versions.
    assert pump(mics_listed), "the microphone list never arrived"
    mic = mic_row()
    view = Gtk.ListView(
        model=Gtk.SingleSelection(model=mic.get_model()),
        factory=settings_gtk._wide_list_factory(mic))
    window = Gtk.Window(child=view, default_width=520, default_height=400)
    window.present()

    def rows():
        def walk(widget):
            yield widget
            child = widget.get_first_child()
            while child is not None:
                yield from walk(child)
                child = child.get_next_sibling()
        found = []
        for widget in walk(view):
            if not isinstance(widget, Gtk.Box):
                continue
            label, tick = widget.get_first_child(), widget.get_last_child()
            if isinstance(label, Gtk.Label) and isinstance(tick, Gtk.Image):
                found.append((label, tick))
        return found

    assert pump(lambda: len(rows()) > 1), "the list never built its rows"
    assert any(label.get_text() == "System default" for label, _ in rows())

    def ticked():
        return {label.get_text() for label, tick in rows()
                if tick.get_opacity() > 0.5}

    mic.set_selected(0)
    assert ticked() == {"System default"}, (
        f"the open list marks {ticked()}, not the selected device")

    # And it follows the selection, rather than being drawn once.
    mic.set_selected(1)
    second = mic.get_model().get_string(1)
    assert ticked() == {second}, (
        f"the tick stayed on {ticked()} after {second!r} was chosen")

    # And the names still keep their full width, which is what the factory
    # was replaced for in the first place.
    assert all(label.get_ellipsize() == Pango.EllipsizeMode.NONE
               for label, _ in rows())
elif scenario == "model_layout_fits":
    # Linux fonts are wider than Windows' Segoe UI: the longest model name,
    # with "Recommended" beside it, was cut off to "Recommen..." even at the
    # full 504px column. Every model row has to show its whole title and
    # facts line, including the recommended Cohere Nano.
    w.backend.worker_exe = lambda kind="whisper": "/bin/true"
    real_inventory = w.backend.model_inventory

    def inventory():
        rows = real_inventory()
        for item in rows:
            item["recommended"] = (
                item["name"] == "cohere-transcribe-2.0-nano-Q8_0")
        return rows

    w.backend.model_inventory = inventory
    w._rebuild_speech_page()
    w._load()
    w._refresh_dirty()
    w.present()
    assert pump(lambda: w.get_visible() and w.get_width() > 0)
    w._stack.set_visible_child_name("model")
    longest = w._model_rows.get("cohere-transcribe-2.0-nano-Q8_0")
    assert longest is not None and "Recommended" in longest.get_title()
    assert pump(lambda: longest.get_mapped()
                and longest.get_child().get_width() > 0), (
        "the model rows never laid out")
    pump(lambda: False, 0.4)
    # xvfb's default screen is 640x480 and clamps the window narrower than
    # the layout's 504px column; add back what the card lacks to judge the
    # full-column width. Natural text width is what a label needs to draw
    # whole; the allocated width is what it was given.
    listed = next(x for x in _walk(w._model_group)
                  if isinstance(x, Gtk.ListBox)
                  and x.has_css_class("boxed-list"))
    short = max(0, settings_gtk.COLUMN - listed.get_width())
    for name, row in w._model_rows.items():
        for label in _walk(row):
            if not isinstance(label, Gtk.Label) or not label.get_mapped():
                continue
            if not (label.has_css_class("title")
                    or label.has_css_class("subtitle")):
                continue
            text = label.get_text()
            needed = label.measure(Gtk.Orientation.HORIZONTAL, -1)[1]
            available = label.get_width() + short
            assert needed <= available + 1, (
                f"{name} cuts {text!r} short at a full column: "
                f"needs {needed}px, has {available}px")
elif scenario == "sidebar_width":
    split = next(x for x in _walk(w) if isinstance(x, Adw.OverlaySplitView))
    assert split.get_min_sidebar_width() == settings_gtk.SIDEBAR_WIDTH
    assert split.get_max_sidebar_width() == settings_gtk.SIDEBAR_WIDTH
    assert settings_gtk.SIDEBAR_WIDTH >= 200, (
        f"the sidebar shrank to a {settings_gtk.SIDEBAR_WIDTH}px strip")
    w.present()
    assert pump(lambda: w.get_visible() and w.get_width() > 0)
    pane = split.get_sidebar()
    assert pane.get_width() >= 200, (
        f"the sidebar drew only {pane.get_width()}px wide")
elif scenario == "model_rows":
    # A model row is a name, a line of facts to choose it by, a speed and
    # an accuracy meter in aligned columns, and one slot at its right edge.
    # The page before said "recommended", "GPU" and "in use" as pills in
    # three places along the row, beside a radio, and its Download button
    # was a word that changed the row's width.
    import pathlib
    models = pathlib.Path(config_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    for name in ("ggml-large-v3-turbo", "ggml-base.en-q8_0"):
        (models / f"{name}.bin").write_bytes(b"not a model")
    w._current_model = "ggml-base.en-q8_0"
    # A GPU engine already here: choosing Turbo below is only a choice, not
    # the engine download it starts on a machine without one.
    w.backend.needs_gpu_upgrade = lambda: False
    w.backend.install = lambda *a, **k: False
    rows_before = dict(w._model_rows)
    w._rebuild_speech_page()
    # In place: the same rows, brought up to date, not a page built anew
    # under the pointer.
    assert w._model_rows == rows_before, "the rows were replaced, not updated"

    labels = [x for x in _walk(w) if isinstance(x, Gtk.Label)]
    assert not [x for x in _walk(w) if x.has_css_class("model-pill")], (
        "a badge is back on the model list")
    speech = [x for x in _walk(w._page_hosts["model"])
              if isinstance(x, Gtk.Label)]
    assert not any(x.get_label() == "Engine" for x in speech), (
        "the engine is a row in the list of models again")

    # Where speech runs, in plain words: "your GPU", never the engine's
    # build name.
    assert any(x.get_label() in ("Runs on your GPU", "Runs on your CPU")
               for x in speech), [x.get_label() for x in speech]
    for x in speech:
        text = x.get_label() or ""
        assert not any(word in text for word in ("Vulkan", "threads", "CUDA",
                                                 "cuBLAS")), text

    # Recommended is said beside the name, and only there. Which model that
    # is depends on the machine (Turbo only with a GPU), so ask.
    any_gpu = any(i["accelerated"] for i in w.backend.model_inventory())
    for item in w.backend.model_inventory():
        row = w._model_rows[item["name"]]
        assert ("Recommended" in row.get_title()) == bool(item["recommended"]), (
            item["name"], row.get_title())
        # The facts are on the row itself again, not hidden under the
        # pointer: what it understands and what it costs to fetch.
        facts = settings_def.model_facts(
            item, on_cpu=any_gpu and not item["accelerated"])
        assert facts and facts in row.get_subtitle(), (
            item["name"], row.get_subtitle())
        assert "Recommended" not in row.get_subtitle()
        # All three meters, at the ranks the catalogue gives.
        meters = w._model_meters_by_name[item["name"]]
        speed, accuracy = settings_def.model_traits(item)
        assert meters["speed"].get_level() == speed
        assert meters["accuracy"].get_level() == accuracy
        assert meters["load"].get_level() == settings_def.model_load(item)

    # The radios hold the choice but are not drawn.
    assert all(c.get_parent() is None for c in w._model_checks.values())

    def page(name):
        return w._model_slots[name].get_visible_child_name()
    assert page("ggml-base.en-q8_0") == "chosen"
    assert page("ggml-large-v3-turbo") == "none"
    assert page("ggml-medium.en-q8_0") == "download"
    assert not w._model_rows["ggml-medium.en-q8_0"].get_activatable(), (
        "a click anywhere on a row would start a download")

    # The whole row chooses a model that is here, and the check follows.
    w._model_rows["ggml-large-v3-turbo"].activate()
    assert w._selected_model() == "ggml-large-v3-turbo"
    assert page("ggml-large-v3-turbo") == "chosen"
    assert page("ggml-base.en-q8_0") == "none"

    # One column of slots, and a download moves nothing on its row.
    w.present()
    assert pump(lambda: w.get_visible())
    assert pump(lambda: all(s.get_width() for s in w._model_slots.values()),
                seconds=5.0), "the rows never got a size"

    def bounds(widget):
        ok, rect = widget.compute_bounds(w)
        assert ok, "no bounds for a widget that is on screen"
        return (round(rect.get_x()), round(rect.get_y()),
                round(rect.get_width()), round(rect.get_height()))

    edges = {bounds(s)[0] + bounds(s)[2] for s in w._model_slots.values()}
    assert len(edges) == 1, f"the slots end at different places: {edges}"
    # The page grid: the list is the column's width, not the window's, with
    # at least a gutter of empty space either side of it - "the rows are
    # way too wide". And the column still holds a row whole: no facts line
    # cut short to fit the meters beside it.
    lst = next(x for x in _walk(w._model_group)
               if isinstance(x, Gtk.ListBox) and x.has_css_class("boxed-list"))
    host = bounds(w._page_hosts["model"])
    card = bounds(lst)
    assert card[2] <= settings_gtk.COLUMN, f"the list is {card[2]}px wide"
    assert card[0] - host[0] >= settings_gtk.GUTTER, (card, host)
    assert host[0] + host[2] - (card[0] + card[2]) >= settings_gtk.GUTTER, (
        card, host)
    # xvfb's screen may be narrower than the window wants, and a narrow
    # window shortens a line rather than growing; but every pixel the card
    # lacks of a full column comes out of the names, the meters and slot
    # being fixed. So at the column's width each line must fit whole.
    short = settings_gtk.COLUMN - card[2]
    cut = [x.get_label() for x in _walk(lst)
           if isinstance(x, Gtk.Label)
           and (x.has_css_class("title") or x.has_css_class("subtitle"))
           and x.get_mapped()
           and x.measure(Gtk.Orientation.HORIZONTAL, -1)[1]
           > x.get_width() + short]
    assert not cut, f"a full column still cuts short: {cut}"
    # Each meter column is a column: every row's meter at one x, and its
    # caption in the list's header centred over it.
    captions = {x.get_label(): x for x in _walk(w._model_group)
                if isinstance(x, Gtk.Label) and x.has_css_class("model-column")}
    for kind, caption in (("speed", "Speed"), ("accuracy", "Accuracy"),
                          ("load", "Load")):
        centres = {bounds(m[kind])[0] + bounds(m[kind])[2] // 2
                   for m in w._model_meters_by_name.values()}
        assert len(centres) == 1, f"the {kind} meters wander: {centres}"
        head = bounds(captions[caption])
        assert abs(head[0] + head[2] // 2 - centres.pop()) <= 1, (
            f"{caption} is not over its column")
    small = w._model_rows["ggml-medium.en-q8_0"]
    before = (bounds(small), bounds(w._model_slots["ggml-medium.en-q8_0"]))
    w._working = True
    w._downloading_keys = {"ggml-medium.en-q8_0"}
    w._sync_model_slots()
    w._show_download_progress(0.42)
    pump(lambda: False, seconds=0.4)
    assert page("ggml-medium.en-q8_0") == "progress"
    # How far, on the row's second line in place of its facts - in the
    # same line, so the row keeps its height - and in the ring.
    assert small.get_subtitle() == "Downloading · 345 MB of 823 MB", (
        small.get_subtitle())
    stop = w._model_slots["ggml-medium.en-q8_0"].get_child_by_name("progress")
    assert "42%" in (stop.get_tooltip_text() or ""), stop.get_tooltip_text()
    assert w._model_rings["ggml-medium.en-q8_0"].get_fraction() == 0.42
    after = (bounds(small), bounds(w._model_slots["ggml-medium.en-q8_0"]))
    assert before == after, f"the download moved the row: {before} -> {after}"
    # One download at a time, and the others say so.
    base = w._model_slots["ggml-base.en-q8_0"].get_child_by_name("download")
    assert not base.get_sensitive()
elif scenario == "quiet_window":
    w.present()
    assert pump(lambda: w.get_visible())
    revealer = w._dirty_revealer

    # The save bar comes up slower than it goes, and a key sends it at once.
    w._rows["live_transcription"].set_active(
        not w._rows["live_transcription"].get_active())
    w._refresh_dirty()
    assert revealer.get_reveal_child()
    assert revealer.get_transition_duration() == settings_gtk.SAVE_BAR_IN_MS
    w._on_cancel()                              # the Discard button
    assert not revealer.get_reveal_child()
    assert revealer.get_transition_duration() == settings_gtk.SAVE_BAR_OUT_MS
    w._rows["live_transcription"].set_active(
        not w._rows["live_transcription"].get_active())
    w._refresh_dirty()
    w.activate_action("win.cancel", None)       # Escape
    assert not revealer.get_reveal_child()
    assert revealer.get_transition_duration() == 0, (
        "the bar animated away from a key press")
    assert w._banner.instant is False, "the next mouse exit would snap"

    # Every sidebar icon at one size, so none reads heavier than the rest.
    sizes = {x.get_pixel_size() for row in w._sidebar_rows.values()
             for x in _walk(row) if isinstance(x, Gtk.Image)}
    assert sizes == {16}, sizes

    # No soft shadow on the save bar: on Windows acrylic it is a pale halo.
    css = settings_gtk.CSS.decode()
    bar = css.split(".save-bar {", 1)[1].split("}", 1)[0]
    assert "box-shadow: none" in bar, bar
    # And the acrylic stylesheets, which clear every box, give it its fill.
    for sheet in (settings_gtk.CSS_WIN_BACKDROP, settings_gtk.CSS_BLUR):
        assert b"window.blurred box.save-bar { background-color" in sheet

    # An error dialog leaves the clipboard alone: this app pastes.
    copied = []
    w._copy_text = lambda text: copied.append(text) or True
    w._toast_error("Download failed", "HTTP Error 503")
    if w._last_error_dialog is not None:
        assert copied == [], "an error replaced what was on the clipboard"
        w._last_error_dialog.close()

    # One line per row, everywhere but the model list (DESIGN.md, rule 4):
    # what a setting does is in its tooltip.
    for name in ("model", "hotkeys", "dictation", "general"):
        for row in _walk(w._page_hosts[name]):
            if row.has_css_class("model-row"):
                continue
            if isinstance(row, Adw.PreferencesRow) and hasattr(row, "get_subtitle"):
                assert not row.get_subtitle(), (name, row.get_title(),
                                                row.get_subtitle())
            if isinstance(row, Adw.PreferencesGroup):
                assert not row.get_description(), (name, row.get_description())

    # Page titles stand alone: no line under them restating the sidebar.
    for name in ("hotkeys", "dictation", "general"):
        header = next(g for g in _walk(w._page_hosts[name])
                      if isinstance(g, Adw.PreferencesGroup)
                      and g.has_css_class("page-header"))
        assert not header.get_description(), (name, header.get_description())

    # A dropdown shows a word, and saves the value the .env has always held.
    repeat = w._rows["repeat_decode"]
    shown = [repeat.get_model().get_string(i)
             for i in range(repeat.get_model().get_n_items())]
    assert shown == ["Final only", "Always", "Off"], shown
    repeat.set_selected(2)
    assert w._values()["repeat_decode"] == "off"

    # An error dialog says what went wrong in words; the raw text is what
    # Copy error copies.
    assert settings_gtk._plain_error("HTTP Error 503: Service Unavailable") \
        .startswith("The download server isn't responding")
    assert settings_gtk._plain_error(
        "<urlopen error [Errno -3] Temporary failure in name resolution>") \
        .startswith("Can't reach the internet")
    assert settings_gtk._plain_error("something new") == "something new"

    # A mic test belongs to its page.
    def _idle_meter(self):
        while not self._mic_meter_stop.wait(0.2):
            pass
    settings_gtk.SettingsWindow._mic_meter_loop = _idle_meter
    w._stack.set_visible_child_name("dictation")
    w._start_mic_test()
    assert w._mic_meter_active
    w._stack.set_visible_child_name("general")
    assert not w._mic_meter_active, "leaving the page left the mic open"
elif scenario == "daemon_start":
    # The daemon died. The Status row said so and offered nothing; now its
    # slot starts it again, and the row catches up the moment it is back.
    pids = [None]
    settings_gtk.restart.daemon_pid = lambda: pids[0]
    calls = []
    def fake_restart():
        calls.append(1)
        pids[0] = 5151
        return True, "daemon restarted"
    settings_gtk.restart.restart_daemon = fake_restart
    w._daemon_pid = None
    w._apply_daemon_status()
    w.present()
    assert pump(lambda: w.get_visible())
    w._stack.set_visible_child_name("general")
    assert w._status_label.get_text() == "Not running"
    button = w._daemon_button
    assert button.get_tooltip_text() == "Start Whisper Flow"
    assert button.get_icon_name() == "view-refresh-symbolic"
    # The button sits in the row, not off in a corner of the window.
    ancestor = button.get_parent()
    while ancestor is not None and ancestor is not w._status_row:
        ancestor = ancestor.get_parent()
    assert ancestor is w._status_row, "start button is not on the Status row"
    width = w._daemon_slot.get_width() or w._daemon_slot.measure(
        Gtk.Orientation.HORIZONTAL, -1)[1]

    button.emit("clicked")
    assert w._daemon_slot.get_visible_child_name() == "working"
    assert pump(lambda: not w._working), "start never finished"
    assert calls == [1], f"restart_daemon called {len(calls)} times"
    assert w._daemon_slot.get_visible_child_name() == "action"
    # Not two seconds later, at the next watch: now.
    assert w._status_label.get_text() == "Running"
    assert button.get_tooltip_text() == "Restart Whisper Flow"
    assert "start" in (w._last_toast_title or "").lower() or \
        "running" in (w._last_toast_title or "").lower(), w._last_toast_title
    # Same slot, same size, whichever state the row is in.
    after = w._daemon_slot.get_width() or w._daemon_slot.measure(
        Gtk.Orientation.HORIZONTAL, -1)[1]
    assert after == width, f"slot changed width {width} -> {after}"
elif scenario in ("sidebar_backdrop", "sidebar_backdrop_frosted"):
    # Out of focus, the sidebar turned a pale grey (libadwaita's own
    # sidebar backdrop colour) beside the black page. It must look the same
    # whether or not the window has focus. Frosted is the case people saw,
    # on Windows: the acrylic stylesheet clears the sidebar's fill, and
    # libadwaita's backdrop colour for the pane under it was left standing.
    if scenario == "sidebar_backdrop_frosted":
        w._frost_win32()
    w.set_default_size(760, 560)
    w.present()
    assert pump(lambda: w.get_mapped() and w.get_width() > 0)
    pump(lambda: False, seconds=0.3)

    def sidebar_pixel(backdrop):
        if backdrop:
            w.set_state_flags(Gtk.StateFlags.BACKDROP, False)
        else:
            w.unset_state_flags(Gtk.StateFlags.BACKDROP)
        # Past the 200ms colour transition libadwaita runs on backdrop.
        pump(lambda: False, seconds=0.5)
        # The pane libadwaita paints, not the list inside it.
        pane = w._sidebar
        while pane is not None and not pane.has_css_class("sidebar-pane"):
            pane = pane.get_parent()
        assert pane is not None, "no sidebar pane"
        width, height = pane.get_width(), pane.get_height()
        snap = Gtk.Snapshot()
        Gtk.WidgetPaintable.new(pane).snapshot(snap, width, height)
        node = snap.to_node()
        assert node is not None, "the sidebar drew nothing"
        texture = w.get_native().get_renderer().render_texture(node, None)
        downloader = Gdk.TextureDownloader.new(texture)
        downloader.set_format(Gdk.MemoryFormat.R8G8B8A8)
        data, stride = downloader.download_bytes()
        data = data.get_data()
        # Low in the sidebar, below its four rows and clear of its edge.
        x, y = 60, texture.get_height() - 40
        i = y * stride + x * 4
        return tuple(data[i:i + 4])

    focused = sidebar_pixel(False)
    unfocused = sidebar_pixel(True)
    assert max(abs(a - b) for a, b in zip(focused, unfocused)) <= 4, (
        f"sidebar {focused} in focus but {unfocused} out of it")
    # Opaque black, or see-through to the acrylic - never a grey slab.
    assert unfocused[3] == 0 or max(unfocused[:3]) < 40, (
        f"sidebar out of focus is {unfocused}")
elif scenario == "win_sidebar_on_screen":
    # What the screen shows, not what GTK paints: on Windows the sidebar sat
    # on DWM's acrylic, and out of focus it went a pale grey. Read the
    # composed desktop - acrylic and all - at the sidebar and at the page,
    # with the window in front and then with another window in front.
    import ctypes
    from ctypes import wintypes
    from whisper_flow import blur_win
    user32 = ctypes.WinDLL("user32")
    gdi32 = ctypes.WinDLL("gdi32")
    user32.GetDC.restype = ctypes.c_void_p
    user32.GetDC.argtypes = [ctypes.c_void_p]
    user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gdi32.GetPixel.restype = ctypes.c_uint32
    gdi32.GetPixel.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    user32.GetClientRect.argtypes = [ctypes.c_void_p,
                                     ctypes.POINTER(wintypes.RECT)]
    user32.ClientToScreen.argtypes = [ctypes.c_void_p,
                                      ctypes.POINTER(wintypes.POINT)]
    user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_uint]
    user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
    user32.GetForegroundWindow.restype = ctypes.c_void_p

    def hwnd_of(window):
        return blur_win.surface_handle(
            settings_gtk._gobject_pointer(window.get_surface()))

    w.set_default_size(760, 560)
    w.present()
    assert pump(lambda: w.get_mapped() and w.get_width() > 0)
    pump(lambda: False, seconds=1.5)
    hwnd = hwnd_of(w)
    assert hwnd, "no HWND for the settings window"
    SWP = 0x0001 | 0x0004            # NOSIZE | NOZORDER
    user32.SetWindowPos(hwnd, None, 40, 40, 0, 0, SWP)

    def screen_pixel(fx, fy):
        rect = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        point = wintypes.POINT(int(rect.right * fx), int(rect.bottom * fy))
        user32.ClientToScreen(hwnd, ctypes.byref(point))
        dc = user32.GetDC(None)
        try:
            c = gdi32.GetPixel(dc, point.x, point.y)
        finally:
            user32.ReleaseDC(None, dc)
        return (c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF)

    def read(label):
        pump(lambda: False, seconds=1.0)      # past the 200ms fades
        return {
            "sidebar": screen_pixel(0.08, 0.85),
            "page": screen_pixel(0.60, 0.97),
            "backdrop_flag": bool(w.get_state_flags()
                                  & Gtk.StateFlags.BACKDROP),
            "foreground": user32.GetForegroundWindow() == hwnd,
        }

    user32.SetForegroundWindow(hwnd)
    focused = read("focused")
    other = Gtk.Window(title="other")
    other.set_default_size(120, 80)
    other.present()
    assert pump(lambda: other.get_mapped())
    pump(lambda: False, seconds=0.5)
    other_hwnd = hwnd_of(other)
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    user32.SetWindowPos(other_hwnd, None, 60 + rect.right, 60, 0, 0, SWP)
    user32.SetForegroundWindow(other_hwnd)
    unfocused = read("unfocused")
    print("WINDIAG", {"backdrop": w._win_backdrop,
                      "remote": user32.GetSystemMetrics(0x1000),
                      "focused": focused, "unfocused": unfocused},
          flush=True)
    assert not unfocused["foreground"], f"focus never left: {unfocused}"
    near = lambda a, b: max(abs(x - y) for x, y in zip(a, b)) <= 12
    assert near(focused["sidebar"], unfocused["sidebar"]), (
        f"sidebar {focused['sidebar']} in focus, "
        f"{unfocused['sidebar']} out of it")
    # And never lighter than the page beside it.
    assert sum(unfocused["sidebar"]) <= sum(unfocused["page"]) + 24, (
        f"sidebar {unfocused['sidebar']} over page {unfocused['page']}")
elif scenario == "updates":
    # General > About: one click checks and downloads, the next restarts
    # into the new build - and never over changes nobody has saved.
    up = settings_gtk.updater
    assert not w._update_row.get_visible() or up.available(), (
        "a build that cannot update itself offered to")
    w._update_row.set_visible(True)
    slot = w._update_slot
    up.version_of = lambda update: "9.9.9"

    up.find_update = lambda: ("failed", None)
    w._on_check_updates()
    assert pump(lambda: w._update_label.get_text() == "Couldn't check")
    assert slot.get_visible_child_name() == "check"

    up.find_update = lambda: ("current", None)
    w._on_check_updates()
    assert pump(lambda: w._update_label.get_text() == "Up to date")

    halfway = threading.Event()
    finish = threading.Event()

    def fetch(update, progress):
        progress(0.42)
        halfway.set()
        finish.wait(10)
        return True

    up.find_update = lambda: ("available", "U")
    up.fetch_update = fetch
    w._on_check_updates()
    assert pump(lambda: w._update_label.get_text()
                == "Downloading 9.9.9 · 42%"), w._update_label.get_text()
    assert slot.get_visible_child_name() == "progress"
    assert abs(w._update_ring.get_fraction() - 0.42) < 1e-6
    assert not w._update_ring._stop, "a download nobody can stop has a stop"
    finish.set()
    assert pump(lambda: slot.get_visible_child_name() == "install")
    assert w._update_label.get_text() == "9.9.9 is ready"

    installs, quits = [], []
    up.install_update = lambda update: installs.append(update) or (True, "ok")
    settings_gtk._quit_settings = lambda win: quits.append(win) or False

    w._dirty_revealer.set_reveal_child(True)
    w._on_install_update()
    assert installs == [], "installed over unsaved changes"
    assert w._last_toast_title == "Save or discard your changes first"
    w._dirty_revealer.set_reveal_child(False)

    w._on_install_update()
    assert pump(lambda: quits == [w])
    assert installs == ["U"]

    # A failed install leaves the restart on offer, and says why.
    up.install_update = lambda update: (False, "Couldn't install 9.9.9")
    w._update_busy = False
    reported = []
    w._toast_error = lambda title, detail=None, on_retry=None: (
        reported.append((title, detail)))
    w._on_install_update()
    assert pump(lambda: reported)
    assert slot.get_visible_child_name() == "install"
    assert reported[0][0] == "Couldn't update"
elif scenario == "version":
    # The build, on screen, where someone writing a bug report can find it.
    # Nowhere in the window said which version it was.
    from whisper_flow.version import build_version

    version = build_version()
    assert w._version_label.get_label() == version

    def walk(widget):
        yield widget
        child = widget.get_first_child()
        while child is not None:
            yield from walk(child)
            child = child.get_next_sibling()

    w.present()
    assert pump(lambda: w.get_visible())
    w._stack.set_visible_child_name("general")
    labels = [x.get_label() or "" for x in walk(w) if isinstance(x, Gtk.Label)]
    assert version in labels, (
        f"the version is not drawn anywhere in the window: {labels}")

    # And it can be taken away from the screen, which is the point of
    # showing it: a version nobody can copy gets retyped wrongly.
    w._copy_version()
    assert version in w._last_toast_title
elif scenario == "mic_meter":
    # Device row has a level strip and a Test button. Capture is off until
    # Test is pressed, and Stop / hiding the window releases the mic.
    assert w._mic_meter is not None, "no level strip on the Device row"
    assert isinstance(w._mic_meter, settings_gtk._MicLevelStrip)
    assert w._mic_test_button is not None, "no Test button on the Device row"
    assert w._mic_test_button.get_label() == "Test"

    quiet, peak = settings_gtk._mic_level_from_rms(0.0, 80.0)
    assert quiet == 0.0
    # Floor holds the peak open so room noise does not dance the bar.
    assert peak == settings_gtk._MIC_METER_PEAK_FLOOR
    loud, peak = settings_gtk._mic_level_from_rms(3000.0, 80.0)
    assert 0.5 < loud <= 1.0, loud
    assert peak >= 3000.0
    # Absolute speech ref makes ordinary peaks visible before adaptive gain.
    speech, _ = settings_gtk._mic_level_from_rms(800.0, 80.0)
    assert speech > 0.15, speech

    w.present()
    assert pump(lambda: w.get_visible()), "window never became visible"
    # Visible alone must not open the microphone or arm the paint timer.
    assert not w._mic_meter_active
    assert w._mic_meter_tick_id == 0
    with w._mic_meter_lock:
        assert w._mic_want_device == settings_gtk._MIC_METER_OFF, (
            "opening settings listened without pressing Test")

    # A real PortAudio open on Linux (no session source, or ALSA EBUSY)
    # fails immediately and _tick_mic_meter treats that as Test failed.
    # This scenario injects levels itself.
    def _idle_meter(self):
        while not self._mic_meter_stop.wait(0.2):
            pass
    settings_gtk.SettingsWindow._mic_meter_loop = _idle_meter

    w._start_mic_test()
    assert w._mic_test_button.get_label() == "Stop"
    assert w._mic_meter_tick_id != 0
    # Device is published immediately, not on the first paint tick.
    # None means platform default - still a real listen request, not OFF.
    with w._mic_meter_lock:
        assert w._mic_want_device != settings_gtk._MIC_METER_OFF, (
            "Test did not ask the meter thread to listen")
        w._mic_drawn_level = 0.42
    assert w._tick_mic_meter() is True
    assert abs(w._mic_meter.get_level() - 0.42) < 1e-6, (
        w._mic_meter.get_level())
    # It rises at once and falls back over a moment: a pause between words
    # eases the bar down rather than blinking it out.
    with w._mic_meter_lock:
        w._mic_drawn_level = 0.0
    assert w._tick_mic_meter() is True
    assert 0.0 < w._mic_meter.get_level() <= 0.42, w._mic_meter.get_level()
    import time as _time
    for _ in range(2):
        _time.sleep(0.2)
        assert w._tick_mic_meter() is True
    assert w._mic_meter.get_level() < 0.02, w._mic_meter.get_level()
    # Drawn on the frame clock, not a 50ms timer.
    import inspect
    assert "add_tick_callback" in inspect.getsource(w._start_mic_test)
    # Paint tick must not re-read the ComboRow (that freezes the popover).
    # Changing the published device only happens via selection-changed.
    with w._mic_meter_lock:
        w._mic_want_device = 99
    assert w._tick_mic_meter() is True
    with w._mic_meter_lock:
        assert w._mic_want_device == 99, "paint tick rewrote the wanted device"

    w._stop_mic_test()
    assert w._mic_test_button.get_label() == "Test"
    assert w._mic_meter_tick_id == 0
    assert w._mic_meter.get_level() == 0.0
    with w._mic_meter_lock:
        assert w._mic_want_device == settings_gtk._MIC_METER_OFF

    # A Test left running is cancelled when the window goes away.
    w._start_mic_test()
    w.set_visible(False)
    # notify::visible calls _stop_mic_test; tick disarms if anything remains.
    assert not w._mic_meter_active
    assert w._mic_meter_tick_id == 0
    assert w._mic_meter.get_level() == 0.0
    with w._mic_meter_lock:
        assert w._mic_want_device == settings_gtk._MIC_METER_OFF, (
            "hiding the window left the capture stream requested")
elif scenario == "meter_read":
    # ALSA reports 0 available until a blocking read waits for a period.
    # Skipping those reads is what left the Linux Test bar at zero.
    class _Stream:
        def __init__(self, available):
            self.available = available
            self.reads = []
        def get_read_available(self):
            if isinstance(self.available, Exception):
                raise self.available
            return self.available
        def read(self, n, exception_on_overflow=False):
            self.reads.append(n)
            return b"\\x00\\x01" * n

    chunk = 882
    zero = _Stream(0)
    data = settings_gtk._meter_read_frames(zero, chunk)
    assert zero.reads == [chunk], zero.reads
    assert len(data) == chunk * 2

    small = _Stream(16)
    settings_gtk._meter_read_frames(small, chunk)
    assert small.reads == [16], small.reads

    large = _Stream(4000)
    settings_gtk._meter_read_frames(large, chunk)
    assert large.reads == [chunk], large.reads

    missing = _Stream(Exception("no count"))
    settings_gtk._meter_read_frames(missing, chunk)
    assert missing.reads == [chunk], missing.reads

    errcode = _Stream(-10)   # PortAudio error codes are negative
    settings_gtk._meter_read_frames(errcode, chunk)
    assert errcode.reads == [chunk], errcode.reads

    # Default on Linux opens the Pulse/PipeWire PCM, not a hw: node.
    # The shared-PCM lookup is Linux-only by design (it returns None on
    # win32), so those asserts only run where they can pass; the meter
    # framing asserts above run everywhere.
    class _PA:
        devices = [
            {"name": "HDA Analog (hw:0,0)", "maxInputChannels": 2},
            {"name": "pulse", "maxInputChannels": 32},
            {"name": "pipewire", "maxInputChannels": 128},
            {"name": "default", "maxInputChannels": 32},
        ]
        def get_device_count(self):
            return len(self.devices)
        def get_device_info_by_index(self, i):
            return self.devices[i]
    if sys.platform != "win32":
        assert settings_gtk._linux_shared_input_index(_PA()) == 1
        assert settings_gtk._resolve_meter_device(_PA(), None) == 1
        assert settings_gtk._resolve_meter_device(_PA(), 0) == 0
    else:
        assert settings_gtk._linux_shared_input_index(_PA()) is None
        assert settings_gtk._resolve_meter_device(_PA(), None) is None
        assert settings_gtk._resolve_meter_device(_PA(), 0) == 0
elif scenario == "mic_linux_devices":
    import types
    fake = types.ModuleType("pyaudio")
    class _PA:
        devices = [
            {"name": "HDA Intel PCH: ALC1220 Analog (hw:0,0)",
             "maxInputChannels": 2, "hostApi": 0},
            {"name": "Logitech BRIO: USB Audio (hw:2,0)",
             "maxInputChannels": 2, "hostApi": 0},
            {"name": "lavrate", "maxInputChannels": 128, "hostApi": 0},
            {"name": "pulse", "maxInputChannels": 32, "hostApi": 0},
            {"name": "pipewire", "maxInputChannels": 128, "hostApi": 0},
            {"name": "default", "maxInputChannels": 32, "hostApi": 0},
            {"name": "speex", "maxInputChannels": 1, "hostApi": 0},
        ]
        def get_device_count(self):
            return len(self.devices)
        def get_device_info_by_index(self, i):
            return self.devices[i]
        def get_host_api_info_by_index(self, i):
            return {"name": "ALSA"}
        def terminate(self):
            pass
    fake.PyAudio = _PA
    sys.modules["pyaudio"] = fake
    listed = _real_list_input_devices()
    names = [name for _, name in listed]
    assert any("ALC1220" in n for n in names), names
    assert any("BRIO" in n for n in names), names
    for banned in ("lavrate", "pulse", "pipewire", "default", "speex"):
        assert all(banned not in n.split(" (")[0].lower() for n in names), (
            f"{banned} still listed: {names}")
print("OK")
"""


def _gtk_available() -> bool:
    # Wayland desktops often have no DISPLAY; Gtk.init still works there.
    if sys.platform != "win32" and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    result = subprocess.run(
        [sys.executable, "-c", _PROBE], capture_output=True, check=False,
    )
    return result.returncode == 0


pytestmark = pytest.mark.skipif(not _gtk_available(),
                                reason="needs GTK4, libadwaita and a display")


def _run(tmp_path, scenario: str) -> subprocess.CompletedProcess:
    # Written to a file rather than passed with -c: the script is ~34KB and
    # Windows caps a process command line at 32767 characters, so -c failed
    # there with WinError 206 while Linux never noticed. argv[1:] is
    # unchanged, so the child cannot tell the difference.
    child = tmp_path / "gtk_child.py"
    child.write_text(_CHILD, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(child), str(ROOT), str(tmp_path), scenario],
        capture_output=True, text=True, check=False, timeout=120,
    )
    # Assertion failures in the child only said "OK missing" with an empty
    # stderr when the runner swallowed the traceback; surface returncode too.
    if "OK" not in result.stdout and not result.stderr:
        result.stderr = (
            f"(child exit {result.returncode}; no stderr captured)\n"
            f"stdout was:\n{result.stdout}"
        )
    return result


def test_every_schema_field_gets_a_row(tmp_path):
    result = _run(tmp_path, "rows_exist")
    assert "OK" in result.stdout, result.stderr


def test_rows_load_the_running_config(tmp_path):
    result = _run(tmp_path, "load")
    assert "OK" in result.stdout, result.stderr


def test_a_checkbutton_exists_per_known_model(tmp_path):
    result = _run(tmp_path, "models")
    assert "OK" in result.stdout, result.stderr


def test_choosing_a_gpu_model_fetches_the_gpu_engine(tmp_path):
    result = _run(tmp_path, "gpu_model_fetches_engine")
    assert "OK" in result.stdout, result.stderr


def test_saving_a_change_writes_the_env_file(tmp_path):
    result = _run(tmp_path, "save")
    assert "OK" in result.stdout, result.stderr
    from whisper_flow import envfile
    assert envfile.get(tmp_path / ".env",
                       "WHISPER_FLOW_LIVE_INTERVAL") == "1.4"


def test_the_result_replaces_saving_rather_than_queueing_behind_it(
        tmp_path):
    result = _run(tmp_path, "save_toast_under_pointer")
    assert "OK" in result.stdout, result.stderr


def test_the_device_row_shows_the_whole_microphone_name(tmp_path):
    result = _run(tmp_path, "mic_full_name")
    assert "OK" in result.stdout, result.stderr


def test_the_window_is_taller_but_fits_the_screen(tmp_path):
    result = _run(tmp_path, "window_height")
    assert "OK" in result.stdout, result.stderr


def test_a_failed_write_does_not_claim_success(tmp_path):
    """Permission errors on .env keep edits dirty and say Couldn't save."""
    result = _run(tmp_path, "save_write_fail")
    assert "OK" in result.stdout, result.stderr
    assert not (tmp_path / ".env").exists()


def test_a_failed_restart_still_keeps_the_saved_file(tmp_path):
    """Write landed; restart failed - user sees that and keeps the values."""
    result = _run(tmp_path, "save_restart_fail")
    assert "OK" in result.stdout, result.stderr
    from whisper_flow import envfile
    hot = "true" if "HOT true" in result.stdout else "false"
    assert envfile.get(tmp_path / ".env",
                       "WHISPER_FLOW_KEEP_MIC_HOT") == hot


def test_saving_only_live_settings_does_not_restart_the_daemon(tmp_path):
    """"Couldn't restart: the daemon did not stay up" - after changing
    nothing the daemon needed a restart for. It reads these itself."""
    result = _run(tmp_path, "save_live_no_restart")
    assert "OK" in result.stdout, result.stderr
    from whisper_flow import envfile
    assert envfile.get(tmp_path / ".env",
                       "WHISPER_FLOW_AUTO_STOP_SILENCE") == "42"


def test_a_failed_restart_offers_copy_error_and_retry(tmp_path):
    """The error dialog carries the detail and both actions."""
    result = _run(tmp_path, "restart_fail_dialog")
    assert "OK" in result.stdout, result.stderr


def test_hotkey_capture_survives_the_layout_switch_keysym(tmp_path):
    """Ctrl+Shift+Space arrives as ISO_Next_Group on Linux and must still
    capture as ctrl+shift+space, never as the broken ctrl+shift."""
    result = _run(tmp_path, "capture_group_switch")
    assert "OK" in result.stdout, result.stderr


def test_cancel_discards_unsaved_changes(tmp_path):
    """Cancel restores the last-saved values and does not write the .env."""
    result = _run(tmp_path, "cancel")
    assert "OK" in result.stdout, result.stderr
    assert not (tmp_path / ".env").exists()


def test_reset_to_defaults_is_offered_only_when_there_is_something_to_reset(
        tmp_path):
    """Greyed out on the defaults, and back the moment a shortcut moves."""
    result = _run(tmp_path, "reset_defaults_state")
    assert "OK" in result.stdout, result.stderr
    assert not (tmp_path / ".env").exists(), "nothing was saved"


def test_reset_to_defaults_puts_the_default_shortcuts_back_and_saves_them(
        tmp_path):
    """The defaults come from Config, and Save writes them like any edit."""
    result = _run(tmp_path, "reset_hotkeys")
    assert "OK" in result.stdout, result.stderr
    from whisper_flow import envfile
    from whisper_flow.config import default_hotkeys
    defaults = default_hotkeys()
    env = tmp_path / ".env"
    assert envfile.get(env, "WHISPER_FLOW_HOTKEY_TRANSCRIBE") == (
        defaults["transcribe"])
    assert envfile.get(env, "WHISPER_FLOW_HOTKEY_AUTO_TRANSCRIBE") == (
        defaults["auto_transcribe"])


def test_an_invalid_value_is_not_saved(tmp_path):
    result = _run(tmp_path, "invalid")
    assert "OK" in result.stdout, result.stderr
    assert not (tmp_path / ".env").exists()


def test_a_cleared_field_removes_the_key(tmp_path):
    result = _run(tmp_path, "cleared")
    assert "OK" in result.stdout, result.stderr
    from whisper_flow import envfile
    assert envfile.get(tmp_path / ".env", "MIC_DEVICE_INDEX") == "0"


def test_a_choice_made_before_the_mic_list_arrives_survives_it(tmp_path):
    """Enumerating PortAudio is slow enough for someone to get there first.

    The dropdown is seeded with a placeholder and filled from a thread. The
    swap restored the selection from `_current` - the saved baseline the
    dirty poll diffs against, not live widget state - so a choice made while
    the enumeration was still running was silently undone.
    """
    result = _run(tmp_path, "mic_race")
    assert "OK" in result.stdout, result.stderr


def test_the_device_list_says_which_audio_api_each_entry_is(tmp_path):
    """One microphone, four entries: PortAudio lists it per host API.

    The list a person picks from holds it once, on WASAPI, under its
    plain name. Which API serves it is the app's business, not a choice
    to offer someone who came to pick a microphone: MME beside WASAPI
    beside DirectSound beside WDM-KS reads as four microphones, and
    two of the four hang or grab the device exclusively.
    """
    result = _run(tmp_path, "mic_host_api")
    assert "OK" in result.stdout, result.stderr


def test_the_dropdown_shows_clean_microphone_names(tmp_path):
    """System default first, then each microphone under its own name.

    No PortAudio index, no host-API suffix, no duplicate rows for one
    device: the closed row and the open list both read as microphones,
    not as a driver inventory.
    """
    result = _run(tmp_path, "mic_clean")
    assert "OK" in result.stdout, result.stderr


def test_an_unsupported_saved_device_is_rematched_to_wasapi(tmp_path):
    """A saved DirectSound index must not stay selected as unsupported."""
    result = _run(tmp_path, "mic_remap")
    assert "OK" in result.stdout, result.stderr


def test_a_renumbered_microphone_is_found_by_its_name(tmp_path):
    """Windows numbers devices in the order it finds them: a headset plugged
    in ahead of the chosen mic took its number."""
    result = _run(tmp_path, "mic_renumbered")
    assert "OK" in result.stdout, result.stderr


def test_save_and_dirty_poll_do_not_read_the_device_combo(tmp_path):
    """ComboRow.get_selected while the popover is open freezes GTK."""
    result = _run(tmp_path, "save_no_combo_read")
    assert "OK" in result.stdout, result.stderr


def test_the_open_device_list_shows_which_one_is_selected(tmp_path):
    """The factory that stops the names being ellipsized also dropped the tick.

    AdwComboRow's stock list factory draws one beside the chosen row;
    replacing it to keep the full device names replaced that too, leaving an
    open list of twenty near-identical names with nothing saying which is in
    use.
    """
    result = _run(tmp_path, "mic_selected")
    assert "OK" in result.stdout, result.stderr


def test_the_device_row_has_a_live_mic_meter(tmp_path):
    """Picking a microphone without hearing it needs a level bar on the row.

    The bar paints what a background capture thread publishes, and must stop
    asking for the microphone the moment the window is hidden - a prewarmed
    settings process otherwise holds the input open for the whole session.
    """
    result = _run(tmp_path, "mic_meter")
    assert "OK" in result.stdout, result.stderr


def test_the_meter_reads_when_alsa_reports_nothing_available(tmp_path):
    """Linux Test sat at zero because get_read_available() returns 0.

    ALSA/PipeWire do not fill a user-space buffer until a blocking read
    waits for the next period. Skipping those reads toasted 'sent no
    audio' after a few seconds. Default must also open Pulse/PipeWire,
    not a hw: node the session already holds.
    """
    result = _run(tmp_path, "meter_read")
    assert "OK" in result.stdout, result.stderr


def test_linux_alsa_plugins_are_not_offered_as_mics(tmp_path):
    """lavrate/pulse/default are PCMs, not microphones."""
    result = _run(tmp_path, "mic_linux_devices")
    assert "OK" in result.stdout, result.stderr


def test_the_status_row_starts_a_stopped_daemon(tmp_path):
    """"Not running" with nothing to do about it was a dead end."""
    result = _run(tmp_path, "daemon_start")
    assert "OK" in result.stdout, result.stderr


@pytest.mark.parametrize("scenario", ["sidebar_backdrop",
                                      "sidebar_backdrop_frosted"])
def test_the_sidebar_stays_dark_when_the_window_loses_focus(tmp_path,
                                                            scenario):
    result = _run(tmp_path, scenario)
    assert "OK" in result.stdout, result.stderr


def test_the_model_in_use_follows_a_daemon_restart(tmp_path):
    """The page answered "which model is in use" once, when it was built.

    Saving a different model and pressing Restart left the pill naming the
    old one against a daemon that had already moved on - the page
    contradicting the app it describes, on the one question it exists to
    settle. Now that the window outlives the click that opened it, that
    window is open across the whole restart and has to keep up.
    """
    result = _run(tmp_path, "daemon_moved_on")
    assert "OK" in result.stdout, result.stderr


def test_an_unsaved_model_choice_survives_a_daemon_restart(tmp_path):
    result = _run(tmp_path, "unsaved_model_choice")
    assert "OK" in result.stdout, result.stderr


def test_an_unseen_window_does_not_watch_the_daemon(tmp_path):
    """A window built at login waits for hours; it must wait cheaply."""
    result = _run(tmp_path, "nothing_to_see")
    assert "OK" in result.stdout, result.stderr


def test_a_window_built_in_advance_stays_off_screen(tmp_path):
    """It is built at login, and nobody asked for a window at login."""
    result = _run(tmp_path, "prewarm_waits")
    assert "OK" in result.stdout, result.stderr


def test_the_click_puts_the_prewarmed_window_up(tmp_path):
    result = _run(tmp_path, "prewarm_shows")
    assert "OK" in result.stdout, result.stderr


def test_a_click_storm_is_one_raise_cycle(tmp_path):
    """Twenty rapid tray clicks survive, and coalesce to one raise cycle."""
    result = _run(tmp_path, "show_storm")
    assert "OK" in result.stdout, result.stderr
    assert "for 20 clicks" not in result.stdout


def test_a_prewarmed_window_re_reads_the_config_when_it_is_shown(tmp_path):
    """Built at login, opened hours later, and the config moved in between.

    Whatever the daemon wrote meanwhile - a downloaded model, a saved
    setting - has to be on screen when the window appears. Showing what was
    true at login would show stale settings and then save them back over the
    real ones.
    """
    result = _run(tmp_path, "prewarm_rereads")
    assert "OK" in result.stdout, result.stderr


def test_a_rebuilt_page_puts_its_values_back():
    """Downloading a model replaces every row on the Speech page.

    _build_speech_page constructs fresh rows, and fresh rows are empty: the
    port read 0, "Run the speech engine locally" read off and the server URL
    blank, none of which anyone had touched. _current still held the real
    values, so Save saw the difference as deliberate and would have written
    it - local transcription turning itself off because a model was
    downloaded. The port failing validation at 0 is the only thing that
    stopped it, which is why this was reported as a confusing complaint
    about a port rather than as the setting loss it was.
    """
    source = (Path(__file__).resolve().parents[1]
              / "src/whisper_flow/settings_gtk.py").read_text(encoding="utf-8")
    # Wherever the page is rebuilt, not wherever a download happens to end.
    # Installing the GPU engine rebuilds it too, so the two callers share one
    # method and this follows it there.
    body = source.split("def _rebuild_speech_page(", 1)[1].split("\n    def ", 1)[0]
    assert "_apply_values(" in body, (
        "the rows are rebuilt here and must be filled in again, or every "
        "Speech setting reads as empty afterwards")
    assert body.index("_values()") < body.index("_build_speech_page"), (
        "the values have to be captured before the rows are replaced")
    assert "_apply_values" in source and "def _apply_values" in source, (
        "_apply_values must exist to restore them")
    for caller in ("_download_done", "_engine_download_done"):
        called = source.split(f"def {caller}(", 1)[1].split("\n    def ", 1)[0]
        assert "_rebuild_speech_page()" in called, (
            f"{caller} replaces rows without going through the rebuild, so "
            f"the values it captured are never put back")


def test_rebuild_keeps_section_tab_order(tmp_path):
    """Speech must stay the first tab after a rebuild, not the last.

    add_titled_with_icon appends. Replacing Speech alone used to leave the
    switcher as Hotkeys | Dictation | General | Speech - and every open
    rebuilds Speech, so Windows always showed that wrong order.
    """
    result = _run(tmp_path, "tab_order_after_rebuild")
    assert "OK" in result.stdout, result.stderr


def test_every_model_row_shows_its_whole_title_and_facts(tmp_path):
    """Wider Linux UI fonts must not cut a model's name or facts short.

    "Cohere Transcribe 2 Nano Recommended" was ellipsized on Linux at the
    504px column, which Windows' narrower Segoe UI hid. The longest row
    now fits whole, with its recommendation beside its name.
    """
    result = _run(tmp_path, "model_layout_fits")
    assert "OK" in result.stdout, result.stderr


def test_the_sidebar_is_not_a_tiny_strip(tmp_path):
    """164px looked tiny next to the Windows sidebar; 210 fits the window."""
    result = _run(tmp_path, "sidebar_width")
    assert "OK" in result.stdout, result.stderr


def test_a_model_row_carries_what_to_choose_it_by(tmp_path):
    """The Speech page: calm, and still a comparison.

    It once said "recommended", "GPU" and "in use" as pills in three places
    along each row, beside a radio, under an Engine row that sat in the
    list of choices without being one. Then it went to names alone, and
    nothing on the page said which model to pick. Now: the name, a line of
    facts, speed and accuracy meters in columns under their captions, and
    one fixed slot - download, progress or the check of the model in use -
    that nothing else moves around.
    """
    assert _run(tmp_path, "model_rows").returncode == 0


def test_the_window_says_which_build_it_is(tmp_path):
    """Nothing in the app said so where it could be read and copied.

    The tray menu names the build too, but a menu closes the moment you look
    away from it, and the settings window is where people already go.
    """
    result = _run(tmp_path, "version")
    assert "OK" in result.stdout, result.stderr


def test_about_checks_for_updates_and_restarts_into_one(tmp_path):
    result = _run(tmp_path, "updates")
    assert "OK" in result.stdout, result.stderr


def test_hotkey_rows_are_action_rows_that_carry_the_mode():
    """Not EntryRow: that has no set_subtitle on many libadwaita builds, and
    an unguarded call once kept the settings window from opening at all.
    An ActionRow always has one, and the mode help (hold vs tap) rides it -
    without field.help the rows only said "Click, then press the keys".
    """
    source = (Path(__file__).resolve().parents[1]
              / "src/whisper_flow/settings_gtk.py").read_text(encoding="utf-8")
    body = source.split('if field.key.startswith("hotkey_"):', 1)[1]
    body = body.split("\n        row = (", 1)[0]
    assert "_HotkeyRow(field.label, field.help)" in body
    assert "class _HotkeyRow(Adw.ActionRow):" in source


def test_a_shortcut_is_captured_only_after_a_click_and_ends_on_release(tmp_path):
    result = _run(tmp_path, "capture_flow")
    assert "OK" in result.stdout, result.stderr


def test_windows_frost_clears_the_slab_that_hides_acrylic():
    """Accent acrylic is useless if Adwaita still paints @window_bg_color.

    CSS_BLUR sets that named colour to 0.66 near-black for Wayland. On
    Windows the same fill flattens DWM acrylic into a solid panel. The
    Windows override must clear it, and acrylic must be re-applied on map
    because prewarm realizes the window while it is still hidden.
    """
    source = (Path(__file__).resolve().parents[1]
              / "src/whisper_flow/settings_gtk.py").read_text(encoding="utf-8")
    assert "CSS_WIN_BACKDROP" in source
    win = source.split("CSS_WIN_BACKDROP = b", 1)[1].split('"""', 2)[1]
    assert "@define-color window_bg_color" in win
    assert "rgba(0, 0, 0, 0)" in win or "transparent" in win
    assert "_ensure_win32_backdrop" in source
    assert 'self.connect("map", self._on_map_win32)' in source
    assert 'applied != "accent-acrylic"' in source
    assert 'setdefault("GSK_RENDERER", "cairo")' in source


def test_a_tooltip_is_an_opaque_floating_surface():
    """Adwaita paints tooltips near-black at 80% alpha.

    On this near-black page, and on Windows' acrylic, that leaves white text
    with no box under it - the tooltip reads as transparent or invisible.
    Every explanation now lives in a row's tooltip, so it has to be the same
    opaque surface as the save bar and a toast.
    """
    source = (Path(__file__).resolve().parents[1]
              / "src/whisper_flow/settings_gtk.py").read_text(encoding="utf-8")
    css = source.split('CSS = b"""', 1)[1].split('"""', 1)[0]
    fill = css.split("tooltip.background {", 1)[1].split("}", 1)[0]
    assert "background-color: #18181b" in fill, fill
    assert "color: #fafafa" in fill, fill
    shape = css.split("tooltip {", 1)[1].split("}", 1)[0]
    assert "box-shadow: none" in shape, shape
    # The frost sheets clear every .background child of the window, and the
    # tooltip's node is one of those: each has to hand its fill back.
    for name in ("CSS_BLUR", "CSS_WIN_BACKDROP"):
        sheet = source.split(f'{name} = b"""', 1)[1].split('"""', 1)[0]
        assert ("window.blurred > tooltip.background { "
                "background-color: #18181b" in sheet), name


def test_the_meter_does_not_skip_alsa_zero_available():
    """Regression: available < 32 continued without reading.

    That path is what made Test on Linux never paint. Reads go through
    _meter_read_frames, which blocking-reads a short chunk when ALSA
    reports nothing waiting.
    """
    source = (Path(__file__).resolve().parents[1]
              / "src/whisper_flow/settings_gtk.py").read_text(encoding="utf-8")
    assert "def _meter_read_frames(" in source
    loop = source.split("def _mic_meter_loop(", 1)[1].split(
        "\n    def ", 1)[0]
    assert "_meter_read_frames(" in loop
    assert "available < 32" not in loop
    helper = source.split("def _meter_read_frames(", 1)[1].split(
        "\ndef ", 1)[0]
    assert "get_read_available" in helper
    assert "available > 0" in helper


def test_the_window_is_quiet_where_it_should_be(tmp_path):
    """Motion and side effects, kept to what was asked for.

    The save bar goes quicker than it comes and not at all when Escape or
    Ctrl+S sent it, and casts no halo; the sidebar icons are one size; an
    error does not overwrite the clipboard of an app whose job is pasting;
    and a mic test does not outlive the page it was started on.
    """
    assert _run(tmp_path, "quiet_window").returncode == 0

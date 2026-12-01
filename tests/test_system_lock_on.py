"""Lock on to the first field, on Linux: no focus change, ever."""

import pytest

from whisper_flow.config import Config
from whisper_flow.system import SystemManager


class FakeField:
    """Stands in for atspi_target.FieldLock."""

    def __init__(self, found=True, focused=False, accepts=True):
        self.found, self.focused, self.accepts = found, focused, accepts
        self.inserted = []
        self.started = 0

    def start(self):
        self.started += 1

    def locked(self, wait=0):
        return self.found

    def has_focus(self):
        return self.focused

    def insert(self, text):
        if not self.accepts or not self.found:
            return False
        self.inserted.append(text)
        return True


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr("whisper_flow.system.IS_WINDOWS", False)

    def build(front=("kdotool", "A"), lock=True, field=None):
        manager = SystemManager(Config(config_dir=tmp_path, lock_on_target=lock))
        state = {"front": front}
        monkeypatch.setattr(manager, "_active_target", lambda: state["front"])
        monkeypatch.setattr(manager, "_get_active_window", lambda: None)
        monkeypatch.setattr(manager, "_is_wayland", lambda: True)
        typed = []
        monkeypatch.setattr(manager, "_type_wayland",
                            lambda text, **kw: typed.append(text) or True)
        activated = []
        monkeypatch.setattr(manager, "_activate_window",
                            lambda w: activated.append(w) or True)
        if lock:
            manager._field_lock = field or FakeField()
        return manager, state, typed, activated

    return build


def test_a_dictation_looks_for_the_field_only_when_locking_on(make):
    manager, *_ = make()
    manager.save_active_window()
    assert manager._field_lock.started == 1
    assert manager._locked_target == ("kdotool", "A")
    manager, *_ = make(lock=False)
    manager.save_active_window()
    assert manager._locked_target is None and manager._field_lock is None


def test_words_are_typed_as_usual_while_the_window_is_in_front(make):
    manager, state, typed, _ = make()
    manager.save_active_window()
    assert manager.type_text("hello", only_where_it_started=True) is True
    assert typed == ["hello"] and manager._field_lock.inserted == []


def test_words_go_into_the_field_when_focus_has_moved(make):
    manager, state, typed, activated = make()
    manager.save_active_window()
    state["front"] = ("kdotool", "B")
    assert manager.type_text("hello", only_where_it_started=True) is True
    assert manager._field_lock.inserted == ["hello"]
    assert typed == [] and activated == []


def test_the_closing_paste_goes_into_the_field_without_a_focus_change(make):
    manager, state, typed, activated = make()
    manager.save_active_window()
    state["front"] = ("kdotool", "B")
    assert manager.paste_text("all of it") is True
    assert manager._field_lock.inserted == ["all of it"]
    assert typed == [] and activated == []


def test_a_field_that_cannot_be_reached_holds_the_words_not_the_focus(make):
    manager, state, typed, activated = make(field=FakeField(accepts=False))
    manager.save_active_window()
    state["front"] = ("kdotool", "B")
    assert manager.type_text("hello", only_where_it_started=True) is False
    assert typed == [] and activated == []


def test_a_closing_paste_that_cannot_be_delivered_keeps_the_text(
        make, monkeypatch):
    manager, state, typed, activated = make(field=FakeField(found=False))
    manager.save_active_window()
    state["front"] = ("kdotool", "B")
    copied = []
    monkeypatch.setattr(manager, "copy_to_clipboard",
                        lambda text: copied.append(text) or True)
    assert manager.paste_text("all of it") is False
    assert copied == ["all of it"] and activated == []


def test_without_a_window_tool_the_field_alone_decides(make):
    manager, state, typed, _ = make(front=None,
                                    field=FakeField(focused=True))
    manager.save_active_window()
    assert manager._locked_target is None
    assert manager.type_text("here") is True          # the field has focus
    assert typed == ["here"]
    manager._field_lock.focused = False
    assert manager.type_text("there") is True         # delivered over AT-SPI
    assert manager._field_lock.inserted == ["there"]


def test_no_field_and_no_window_tool_means_ordinary_typing(make):
    manager, state, typed, _ = make(front=None, field=FakeField(found=False))
    manager.save_active_window()
    assert manager.type_text("hello") is True
    assert typed == ["hello"]


def test_without_the_option_a_moved_focus_is_not_chased(make):
    manager, state, typed, activated = make(lock=False)
    manager.save_active_window()
    state["front"] = ("kdotool", "B")
    assert manager.type_text("hello", only_where_it_started=True) is True
    assert typed == ["hello"] and activated == []


def test_xdotool_names_the_window_on_x11(tmp_path, monkeypatch):
    monkeypatch.setattr("whisper_flow.system.IS_WINDOWS", False)
    manager = SystemManager(Config(config_dir=tmp_path, lock_on_target=True))
    monkeypatch.setattr(manager, "_get_active_window", lambda: None)
    monkeypatch.setattr(manager, "_is_wayland", lambda: False)
    monkeypatch.setattr("whisper_flow.system.shutil.which",
                        lambda name: "/usr/bin/xdotool" if name == "xdotool" else None)

    class Result:
        returncode, stdout = 0, "4194311\n"

    monkeypatch.setattr("whisper_flow.system.subprocess.run",
                        lambda cmd, **kw: Result())
    assert manager._active_target() == ("xdotool", "4194311")


def _compositor(tmp_path, monkeypatch, tool, env, reply):
    monkeypatch.setattr("whisper_flow.system.IS_WINDOWS", False)
    for name in ("HYPRLAND_INSTANCE_SIGNATURE", "SWAYSOCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(env, "x")
    manager = SystemManager(Config(config_dir=tmp_path, lock_on_target=True))
    monkeypatch.setattr(manager, "_get_active_window", lambda: None)
    monkeypatch.setattr(manager, "_is_wayland", lambda: True)
    monkeypatch.setattr("whisper_flow.system.shutil.which",
                        lambda name: "/bin/" + name if name == tool else None)
    ran = []

    class Result:
        returncode = 0
        stdout = reply

    monkeypatch.setattr("whisper_flow.system.subprocess.run",
                        lambda cmd, **kw: ran.append(cmd) or Result())
    return manager, ran


def test_hyprland_names_the_window(tmp_path, monkeypatch):
    manager, ran = _compositor(tmp_path, monkeypatch, "hyprctl",
                               "HYPRLAND_INSTANCE_SIGNATURE",
                               '{"address": "0xabc"}')
    assert manager._active_target() == ("hyprctl", "0xabc")


def test_sway_names_the_focused_window_in_the_tree(tmp_path, monkeypatch):
    tree = ('{"type": "root", "nodes": [{"type": "output", "nodes": ['
            '{"type": "con", "id": 7, "focused": false, "nodes": []},'
            '{"type": "con", "id": 9, "focused": true, "nodes": []}]}]}')
    manager, ran = _compositor(tmp_path, monkeypatch, "swaymsg", "SWAYSOCK", tree)
    assert manager._active_target() == ("swaymsg", "9")

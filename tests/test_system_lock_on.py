"""Lock on to the first field, on Linux (kdotool on KDE, xdotool on X11)."""

import pytest

from whisper_flow.config import Config
from whisper_flow.system import SystemManager


class Desktop:
    """A desktop whose front window can be changed and read back."""

    def __init__(self, front):
        self.front = front
        self.activations = []
        self.refuse = False

    def active(self):
        return self.front

    def activate(self, target, timeout=1.0):
        self.activations.append(target)
        if self.refuse:
            return False
        self.front = target
        return True


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr("whisper_flow.system.IS_WINDOWS", False)
    monkeypatch.setattr("whisper_flow.system.time.sleep", lambda s: None)

    def build(front=("kdotool", "A"), lock=True, wayland=True):
        manager = SystemManager(Config(config_dir=tmp_path, lock_on_target=lock))
        desktop = Desktop(front)
        monkeypatch.setattr(manager, "_active_target", desktop.active)
        monkeypatch.setattr(manager, "_activate_target", desktop.activate)
        monkeypatch.setattr(manager, "_get_active_window",
                            lambda: desktop.front[1] if desktop.front
                            and desktop.front[0] == "kdotool" else None)
        monkeypatch.setattr(manager, "_is_wayland", lambda: wayland)
        typed = []
        monkeypatch.setattr(manager, "_type_wayland",
                            lambda text, **kw: typed.append((text, desktop.front)) or True)
        return manager, desktop, typed

    return build


def test_the_window_is_remembered_only_when_locking_on(make):
    manager, _, _ = make(lock=True)
    manager.save_active_window()
    assert manager._locked_target == ("kdotool", "A")
    manager, _, _ = make(lock=False)
    manager.save_active_window()
    assert manager._locked_target is None


def test_a_live_word_is_typed_while_the_window_is_in_front(make):
    manager, desktop, typed = make()
    manager.save_active_window()
    assert manager.type_text("hello", only_where_it_started=True) is True
    assert typed == [("hello", ("kdotool", "A"))]
    assert desktop.activations == []


def test_a_live_word_is_held_when_focus_has_moved(make):
    manager, desktop, typed = make()
    manager.save_active_window()
    desktop.front = ("kdotool", "B")
    assert manager.type_text("hello", only_where_it_started=True) is False
    assert typed == [] and desktop.activations == []
    assert desktop.front == ("kdotool", "B")


def test_the_closing_tail_hops_in_and_hands_focus_back(make):
    manager, desktop, typed = make()
    manager.save_active_window()
    desktop.front = ("kdotool", "B")
    assert manager.type_text("tail", only_where_it_started=True,
                             final=True) is True
    assert typed == [("tail", ("kdotool", "A"))]
    assert desktop.front == ("kdotool", "B")


def test_focus_goes_back_even_when_typing_fails(make, monkeypatch):
    manager, desktop, _ = make()
    manager.save_active_window()
    desktop.front = ("kdotool", "B")

    def boom(text, **kw):
        raise RuntimeError("no keyboard")

    monkeypatch.setattr(manager, "_type_wayland", boom)
    with pytest.raises(RuntimeError):
        manager.type_text("tail", final=True)
    assert desktop.front == ("kdotool", "B")


def test_a_window_that_will_not_come_forward_keeps_the_text(make):
    manager, desktop, typed = make()
    manager.save_active_window()
    desktop.front = ("kdotool", "B")
    desktop.refuse = True
    assert manager.type_text("tail", final=True) is False
    assert typed == []


def test_the_closing_paste_goes_to_the_locked_window(make, monkeypatch):
    manager, desktop, _ = make()
    manager.save_active_window()
    desktop.front = ("kdotool", "B")
    seen = []
    monkeypatch.setattr(manager, "_paste_linux",
                        lambda text: seen.append(desktop.front) or True)
    assert manager.paste_text("all of it") is True
    assert seen == [("kdotool", "A")]
    assert desktop.front == ("kdotool", "B")


def test_a_refused_paste_leaves_the_text_on_the_clipboard(make, monkeypatch):
    manager, desktop, _ = make()
    manager.save_active_window()
    desktop.front = ("kdotool", "B")
    desktop.refuse = True
    copied = []
    monkeypatch.setattr(manager, "copy_to_clipboard",
                        lambda text: copied.append(text) or True)
    assert manager.paste_text("all of it") is False
    assert copied == ["all of it"]


def test_without_the_option_a_moved_focus_is_not_chased(make):
    manager, desktop, typed = make(lock=False)
    manager.save_active_window()
    desktop.front = ("kdotool", "B")
    assert manager.type_text("hello", only_where_it_started=True) is True
    assert typed == [("hello", ("kdotool", "B"))]
    assert desktop.activations == []


def test_no_window_tool_means_no_lock_and_ordinary_typing(make):
    manager, desktop, typed = make()
    desktop.front = None
    manager.save_active_window()
    assert manager._locked_target is None
    assert manager.type_text("hello") is True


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


def test_hyprland_names_and_focuses_the_window(tmp_path, monkeypatch):
    manager, ran = _compositor(tmp_path, monkeypatch, "hyprctl",
                               "HYPRLAND_INSTANCE_SIGNATURE",
                               '{"address": "0xabc"}')
    assert manager._active_target() == ("hyprctl", "0xabc")
    assert manager._activate_target(("hyprctl", "0xabc")) is True
    assert ["hyprctl", "dispatch", "focuswindow", "address:0xabc"] in ran


def test_sway_names_the_focused_window_in_the_tree(tmp_path, monkeypatch):
    tree = ('{"type": "root", "nodes": [{"type": "output", "nodes": ['
            '{"type": "con", "id": 7, "focused": false, "nodes": []},'
            '{"type": "con", "id": 9, "focused": true, "nodes": []}]}]}')
    manager, ran = _compositor(tmp_path, monkeypatch, "swaymsg", "SWAYSOCK", tree)
    assert manager._active_target() == ("swaymsg", "9")
    manager._activate_target(("swaymsg", "9"), timeout=0.05)
    assert ["swaymsg", "[con_id=9]", "focus"] in ran

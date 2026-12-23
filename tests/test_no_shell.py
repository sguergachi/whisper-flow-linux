"""Nothing the app does on Windows may look like an attack.

It runs on machines watched by Cortex XDR, which has killed it once.
"""

import types
from pathlib import Path
from unittest.mock import Mock

from .test_failure_report import daemon  # noqa: F401


def test_no_code_starts_a_shell_on_windows():
    source = Path(__file__).resolve().parents[1] / "src" / "whisper_flow"
    for path in source.glob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        for name in ('"powershell', '"cmd.exe', '"cmd", "/', '"wmic', '"schtasks',
                     '"taskkill', '"reg"', "shell=true", "securitycenter2"):
            assert name not in text, f"{path.name} uses {name}"


def test_windows_messages_go_through_the_tray_icon(monkeypatch):
    from whisper_flow import system
    monkeypatch.setattr(system, "IS_WINDOWS", True)
    monkeypatch.setattr(system.subprocess, "Popen",
                        Mock(side_effect=AssertionError("started a process")))
    manager = system.SystemManager(Mock(
        notifications_enabled=True, notification_min_interval=5.0))
    manager.notify("no tray yet")           # the log, and no process
    tray = Mock()
    manager.tray = lambda: tray
    manager.notify("No speech heard")
    tray.notify.assert_called_once_with("No speech heard", "Whisper Flow")


def test_what_is_said_before_the_tray_is_up_is_shown_once_it_is(
        daemon):  # noqa: F811
    daemon.notify = types.MethodType(type(daemon).notify, daemon)
    daemon._tray_starting = True
    daemon.tray_icon = None
    daemon.notify("No speech model yet")
    daemon.tray_icon = icon = Mock()
    daemon.transcribe_app.system_manager.should_notify.return_value = True
    daemon._tray_is_up(icon)
    assert icon.visible is True
    icon.notify.assert_called_once_with("No speech model yet", "Whisper Flow")

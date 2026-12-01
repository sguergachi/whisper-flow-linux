"""Which other apps are using the microphone right now (Windows).

Windows records microphone use per app for its privacy settings, under
CapabilityAccessManager\\ConsentStore\\microphone: packaged apps (new Teams)
as keys of their own, desktop apps under NonPackaged as their executable path
with '#' for '\\'. Each holds LastUsedTimeStart and LastUsedTimeStop; while an
app is capturing, the stop time is 0.

That reading is not documented as a live signal, so this is best effort and
only ever used to decide whether to hold the microphone ready. A wrong answer
costs one slower dictation start, never a dictation.
"""

from __future__ import annotations

import os
import sys

KEY = (r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager"
       r"\ConsentStore\microphone")


def _ours(name: str) -> bool:
    lowered = name.lower()
    own = os.path.normcase(sys.executable).replace("\\", "#").lower()
    return "whisper-flow" in lowered or "whisper_flow" in lowered or lowered == own


def _in_use(winreg, key) -> bool:
    try:
        start = winreg.QueryValueEx(key, "LastUsedTimeStart")[0]
        stop = winreg.QueryValueEx(key, "LastUsedTimeStop")[0]
    except OSError:
        return False
    return bool(start) and stop == 0


def other_apps_using_microphone(winreg=None) -> list[str]:
    """Names of the other apps capturing from a microphone now. [] off Windows."""
    if winreg is None:
        if sys.platform != "win32":
            return []
        import winreg  # noqa: PLC0415 - Windows only
    found: list[str] = []

    def visit(key, name: str, depth: int) -> None:
        if name and _in_use(winreg, key) and not _ours(name):
            found.append(name.rsplit("#", 1)[-1])
        if depth >= 2:
            return
        index = 0
        while True:
            try:
                child = winreg.EnumKey(key, index)
            except OSError:
                break
            index += 1
            try:
                with winreg.OpenKey(key, child) as sub:
                    visit(sub, child, depth + 1)
            except OSError:
                continue

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY) as root:
            visit(root, "", 0)
    except OSError:
        return []
    return [name for name in found if name != "NonPackaged"]

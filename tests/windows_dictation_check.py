"""Dictate into a real window with the real, built Windows app.

Run by the dictation job of .github/workflows/build.yml on a Windows runner with a virtual
sound card: speech is played into its speaker end and the app hears it on its
microphone end, while the shortcut is held as a person holds it. Not collected
by pytest. The one thing no other test covers: that holding the shortcut and
talking puts the words in the window, while they are being said.

    python windows_dictation_check.py <whisper-flow.exe> <speech.wav>
"""

import ctypes
import os
import re
import subprocess
import sys
import time
import tkinter
import winsound
from pathlib import Path

user32 = ctypes.windll.user32
user32.SetProcessDPIAware()
KEYUP = 2
WIN, ALT = 0x5B, 0x12
SAID = ("and so my fellow americans ask not what your country can do for you "
        "ask what you can do for your country").split()
DATA = Path(os.environ["LOCALAPPDATA"]) / "whisper-flow"


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def errors(text):
    got, row = words(text), None
    row = list(range(len(got) + 1))
    for i, want in enumerate(SAID, 1):
        new = [i]
        for j, have in enumerate(got, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (want != have)))
        row = new
    return row[-1] / len(SAID)


class Check:
    def __init__(self, exe, speech):
        self.exe, self.speech = exe, speech
        self.root = tkinter.Tk()
        self.root.geometry("700x300+60+60")
        self.root.attributes("-topmost", True)
        self.box = tkinter.Text(self.root, font=("Arial", 14))
        self.box.pack(fill="both", expand=True)
        self.failed = []

    def pump(self, seconds, until=None):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.root.update()
            if until and until():
                return True
            time.sleep(0.01)
        return False

    def text(self):
        return self.box.get("1.0", "end").strip()

    def focus(self):
        self.box.delete("1.0", "end")
        self.root.update()
        x, y = self.box.winfo_rootx() + 80, self.box.winfo_rooty() + 80
        user32.SetCursorPos(x, y)
        user32.mouse_event(2, 0, 0, 0, 0)
        user32.mouse_event(4, 0, 0, 0, 0)
        self.box.focus_force()
        self.pump(0.4)

    def dictate(self, name, speak=True, seconds=11.6):
        self.focus()
        user32.keybd_event(WIN, 0x5B, 1, 0)
        self.pump(0.05)
        user32.keybd_event(ALT, 0x38, 0, 0)
        pressed = time.monotonic()
        self.pump(0.6)
        if speak:
            winsound.PlaySound(self.speech,
                               winsound.SND_FILENAME | winsound.SND_ASYNC)
        first = []

        def look():
            if not first and self.text():
                first.append(time.monotonic() - pressed)
            return False
        self.pump(seconds, look)
        live = self.text()
        user32.keybd_event(ALT, 0x38, KEYUP, 0)
        user32.keybd_event(WIN, 0x5B, KEYUP | 1, 0)
        released = time.monotonic()
        last, changed = self.text(), released
        while time.monotonic() - released < 25:
            self.pump(0.1)
            if self.text() != last:
                last, changed = self.text(), time.monotonic()
            if last and time.monotonic() - changed > 4:
                break
        final = self.text()
        wrong = errors(final)
        print(f"\n== {name}\n   first words after "
              f"{first[0] if first else float('nan'):.1f}s; while held: {live!r}\n"
              f"   {changed - released:.1f}s after release: {final!r} "
              f"({wrong:.0%} wrong)", flush=True)
        if speak:
            # Whether the words arrive, not how well a model hears: a slow
            # runner's live words are a few off now and then.
            if not live:
                self.failed.append(f"{name}: nothing typed while speaking")
            if wrong > 0.5:
                self.failed.append(f"{name}: {wrong:.0%} of the words wrong")

    def run(self):
        app = subprocess.Popen([self.exe])
        try:
            self.pump(60, lambda: (DATA / "resident-worker.log").exists())
            self.pump(15)
            self.dictate("first dictation")
            self.dictate("holding the key and saying nothing", speak=False,
                         seconds=3)
            self.dictate("after a silent one")
            self.dictate("once more")
        finally:
            subprocess.run(["taskkill", "/F", "/IM", "whisper-flow*"],
                           capture_output=True, check=False)
            for path in sorted(DATA.rglob("*.log")):
                tail = path.read_text(errors="replace").splitlines()[-25:]
                print(f"\n---- {path.name}", *tail, sep="\n   ")
        print("\nFAILED: " + "; ".join(self.failed) if self.failed
              else "\nall dictations arrived")
        return bool(self.failed)


if __name__ == "__main__":
    sys.exit(Check(sys.argv[1], sys.argv[2]).run())

# WhisperFlow

Hold a key, talk, and the words appear in whatever you were typing into.

![The recording overlay, with a live waveform](docs/hud.gif)

Speech is turned into text on your own machine, offline, with no account and
no API key. WhisperFlow runs from the system tray on **Windows 11** and
**Linux** (Wayland and X11).

## Features

- **Live typing.** Words are typed as you speak, not all at once at the end.
  A word is typed only once two passes in a row agree on it, so what lands is
  what the final transcript says.
- **Two ways to dictate.** Hold a key and let go to stop, or tap once and
  speak until you pause.
- **Lock to starting field.** Text stays in the field you started in, even if
  you switch windows.
- **A pill that shows what it hears.** A waveform that keeps time, tinted by
  how well it can hear you, with the echo-cancelled level drawn behind it.
- **Cleaner audio.** Boost voice levels quiet speech and keeps whispers.
  Cancel echo removes what your computer is playing, so a call or a video
  does not end up in the transcript.
- **Several speech models,** from Tiny to Cohere Transcribe 2, picked by what
  your machine can run. See [Models](#models).
- **Your GPU, if you have one.** NVIDIA on both platforms, with the model
  kept loaded between recordings.
- **Sounds** for when dictation starts and stops, if you want them.
- **Updates itself** from the tray.

## Windows 11

Download `WhisperFlow-*-Setup.exe` from the
[latest release](https://github.com/sguergachi/whisper-flow-linux/releases),
run it, and hold `Win+Alt` to dictate. Nothing else is required: the
installer ships a speech engine and a model, so it transcribes offline from
the first launch, with no Python.

It installs per user without administrator rights, starts at sign-in, and
updates itself (**Check for updates** in the tray menu). Updates are deltas,
so a code-only release downloads a few megabytes rather than the whole
installer. A portable zip of the same build is on the release page too.

Requires Windows 11 22H2 or newer. There is more about how the Windows build
works in [packaging/windows/README-windows.md](packaging/windows/README-windows.md).

## Linux

Download **`WhisperFlow-*-x86_64.AppImage`** from the
[latest release](https://github.com/sguergachi/whisper-flow-linux/releases)
and **double-click it**.

It is one portable file for most x86_64 desktops (Ubuntu 22.04 and newer,
Fedora, Arch, Mint, Debian bookworm and newer, Pop!_OS and others). It bundles
the app, a Python runtime, a speech engine and a starter model, so there is
no Python install, no package manager and no terminal. The first time it runs
it registers itself with the desktop: an app-menu entry, an icon and login
autostart.

Hold `Super+Alt` to dictate. Look for the microphone in the notification area.

**Check for updates** in the tray menu downloads a newer build in the
background. Clicking **Update** restarts into it and swaps the AppImage in
place, so the menu and login entries keep working. The first build that can
do this has to be downloaded by hand.

If the file manager will not run it, right-click it, open Properties and
choose **Allow executing file as program**, then double-click again.
Browsers strip that flag on download.

### What stays on the system

The AppImage cannot own these, so they come from your distro:

- GTK 4, libadwaita and the GTK typelibs, which are the app's own window
  toolkit. WhisperFlow takes the newest your distro has and is not pinned to
  a version.
- `gtk4-layer-shell`, for the overlay on Wayland.
- `ydotool`, for typing into other apps on Wayland.
- Membership in the `input` group, for global hotkeys:
  `sudo usermod -aG input $USER`, then log out and back in.
- The CUDA toolkit and `cmake`, but only if you want the GPU engine. No Linux
  CUDA build of whisper.cpp is published, so it is compiled on your machine
  once, from source.

```bash
# Debian/Ubuntu (gtk4-layer-shell is not packaged; see packaging/linux/install.sh)
sudo apt install python3-gi gir1.2-gtk-4.0 libadwaita-1-0 ydotool cmake \
    nvidia-cuda-toolkit
# Arch
sudo pacman -S python-gobject gtk4 libadwaita gtk4-layer-shell ydotool \
    cuda cmake
# Fedora
sudo dnf install python3-gobject gtk4 libadwaita gtk4-layer-shell ydotool \
    cmake cuda-toolkit
```

Since GTK 4.23.3 the toolkit itself claims the compositor's background-effect
surface for every window, and the protocol allows one claim per surface. On
those runtimes the pill has no frosted backdrop behind it; on older stacks
nothing changes.

### From source

```bash
git clone https://github.com/sguergachi/whisper-flow-linux.git
cd whisper-flow-linux
./packaging/linux/install.sh
# or: python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e .
```

## Using it

### Hotkeys

| Shortcut | Default | How it works |
|---|---|---|
| **Push to talk** | `Super+Alt` | Hold while speaking. Release to stop and paste. |
| **Auto-transcribe** | `Ctrl+Super+Alt` | Tap once, then speak. Ends after silence and pastes. Tap again to stop early. |
| **Cancel** | `Escape` | Abort the current recording. |

`Super` is the Windows key. Hold **all** keys of the auto chord together, not
one after another. The overlay is the signal that the mic is open. Silence
length is under **Settings → Dictation → Stopping**.

Change the chords under **Settings → Hotkeys**: click a row, press the keys,
Save. A chord can be one or two modifiers on their own, such as a tap of
`Win`, which fires when pressed and let go with nothing between. **Reset to
defaults** brings the originals back.

### The tray menu

Left-click the tray icon to open Settings. Right-click for the rest:

- **Settings**
- **Check setup** tests the speech engine, the microphone and the hotkeys,
  and copies the report if something fails
- **Copy last error** and **Copy log**, for bug reports
- **Check for updates**
- **Restart** and **Exit**

### Settings

| Page | What is on it |
|---|---|
| **Model** | The speech models and the engine that runs them |
| **Hotkeys** | Push to talk and Auto-transcribe |
| **Dictation** | Microphone, Keep mic ready, Boost voice, Cancel echo, Live typing, Lock to starting field, how long silence runs before stopping, and an Engine group for troubleshooting |
| **General** | Notifications, Sounds, Debug logging, Keep last recording, status, version and updates |

Changes that take effect at the next recording, such as Live typing, Sounds
and the stopping times, apply on Save without restarting. Hotkeys, the
microphone and the model restart the daemon, and the window waits for it to
come back.

## Models

Two things decide how fast dictation is: the **model**, and the **engine**
that runs it. **Settings → Model** shows both. Each model lists what it
understands, its size, and Speed, Accuracy and Load meters that follow the
engine you are actually running, ordered most accurate first.

| Model | Languages | Notes |
|---|---|---|
| Cohere Transcribe 2 | 14 | Most accurate. Keeps up on a CPU |
| Cohere Transcribe 2 Nano | 14 | Close behind, and light and fast on a CPU |
| Parakeet v3 | 25 European | Several times faster than Large v3 Turbo on a CPU |
| Large v3 Turbo | Multilingual | Needs the GPU engine |
| Medium | English | |
| Small | English | Keeps up on a desktop CPU |
| Base | English | Bundled. The safe default everywhere |
| Tiny | English | For thin, old or 4 GB machines |

The Whisper models are the 8-bit builds. The 5-bit ones are smaller but
measurably slower, because unpacking five-bit weights costs more than the
memory traffic it saves.

On a PC with an NVIDIA card, **Use my GPU** on the Model page makes every
model run on the GPU. Windows already ships the Vulkan worker and downloads Large v3 Turbo
(about 1.6 GB, with a progress bar, resumable), and Linux builds the CUDA
engine from source. Until then models run on the CPU, and Large v3 Turbo is
marked as needing a GPU, because on a CPU it takes tens of seconds per
sentence. Parakeet runs on the CPU on Linux.

**Integrated graphics are not used.** whisper.cpp publishes prebuilt engines
only for the CPU and NVIDIA, so on an Intel or AMD GPU the model runs on the
CPU, sized to it and with one thread per physical core.

Nothing large is ever downloaded without being asked.

## Command line

```bash
whisper-flow daemon         # start the tray app
whisper-flow stop           # stop it
whisper-flow status         # what is in effect
whisper-flow validate       # check the setup
whisper-flow init-config    # write the default configuration
whisper-flow list-devices   # list microphones
whisper-flow set-device N   # choose a microphone
whisper-flow capture-test   # record a short clip into the samples library
whisper-flow --version
```

## Configuration

Settings live in an `.env` file, and every one can also be set from the
environment. **Settings** is a window onto all of them, and `whisper-flow
status` prints what is in effect.

| Platform | File |
|---|---|
| Linux | `~/.config/whisper-flow/.env` |
| Windows | `%LOCALAPPDATA%\whisper-flow\.env` |

## Troubleshooting

- **Nothing happens when I hold the keys.** On Linux, check you are in the
  `input` group (`groups`), then log out and back in. Choose **Check setup**
  in the tray menu.
- **Words are not typed on Wayland.** Install `ydotool` and make sure its
  daemon is running.
- **No tray icon.** Your desktop needs to support a system tray. GNOME needs
  an AppIndicator extension.
- **It stops mid-sentence.** Raise **Silence to stop** under Dictation, or use
  push to talk.
- **Typing goes to the wrong window.** Turn on **Lock to starting field**. On
  Linux the app must expose its fields to accessibility; for VS Code and
  other Electron apps, launch with `--force-renderer-accessibility`.
- **Anything else.** Turn on **Debug logging**, reproduce it, then choose
  **Copy log** in the tray menu and attach it to an issue.

On Windows, applications running as administrator will not accept typed text
unless WhisperFlow does too. That is a Windows security boundary.

## Security and privacy

For anyone reviewing this before it goes on a managed machine.

**What leaves the machine.** Audio and transcripts never do. Speech is
recognised locally. There is no telemetry, analytics, crash upload or account.
The app makes outbound HTTPS requests to three hosts, all over TLS:

| Host | When | What |
|---|---|---|
| `github.com`, `api.github.com` | About every 6 hours, and on **Check for updates** | Looks for a newer release of this repository and downloads it in the background. Applying it waits for a click |
| `github.com` (ggml-org/whisper.cpp) | Only when you set up the GPU engine or the app repairs its engine | A prebuilt engine, or on Linux the engine's source, which is then built on your machine |
| `huggingface.co` | Only when you pick a model that is not installed | The model file |

Nothing large is ever downloaded without being asked, and nothing is
downloaded while recording. The speech engine listens on `127.0.0.1` only,
and the default Windows engine is a private worker process talking over
pipes, with no listening port at all.

**What it reads from the keyboard.** It needs your hotkeys, so it watches
the keyboard. It does not record, log or send what you type.

- *Windows.* A small helper process installs a low-level keyboard hook
  (`WH_KEYBOARD_LL`) so Windows does not act on a held hotkey. The hook
  looks at each key event only to decide whether it belongs to a hotkey
  chord, swallows those and passes every other key through untouched. The
  app also reads key state with `GetAsyncKeyState` at about 60 Hz. While a
  tap shortcut is under way it checks the other keys too, to tell a lone
  `Win` tap from `Win+E`. Typing uses `SendInput`, or the clipboard.
  This is the part most likely to be noticed by endpoint protection.
- *Linux.* Hotkeys come from the desktop's global-shortcut portal where there
  is one. Otherwise a read-only observer reads the keyboard devices, which is
  why you must be in the `input` group. The observer never grabs a device
  and has no way to forward events. `ydotool` types the text on Wayland.

**What it reads from other apps.** The title and window class of the
focused window, to decide whether focus moved. With **Lock to starting
field** on, the accessibility element of the field you started in (UI
Automation on Windows, AT-SPI on Linux), to put the text back there. On
Windows it also reads which apps are using the microphone, from the
registry's microphone-consent records, so that **Keep mic ready** can step
aside for a meeting.

**The microphone.** **Keep mic ready** is on by default: the microphone
device stays open between recordings, so Windows shows its microphone-in-use
indicator. Nothing is captured or kept while idle. Turn it off under
Dictation to release the device.

**What is written to disk**, under `%LOCALAPPDATA%\whisper-flow` (Windows) or
`~/.config/whisper-flow` (Linux), unencrypted and readable by your user:

- By default **no recording is left behind.** Audio exists on disk only while
  a dictation runs, because the retries re-read it, and is removed when the
  dictation ends. The app keeps the measurements of the last one (peaks,
  noise floor, diagnosis) in memory for **Copy last error**, never the words.
  Recordings left by earlier versions are deleted at startup.
- **Keep last recording** (General) changes that. `audio-debug/last/` then
  holds the latest dictation's audio (raw, trimmed and as sent to the model)
  and a `report.txt` with the first 200 characters of its transcript, until
  the next dictation overwrites it. Blank ones are also kept, up to 8, in
  `audio-debug/fail-*/`. It is off unless you turn it on
  (`WHISPER_FLOW_KEEP_DEBUG_AUDIO=true`).
- `audio-debug/samples/` keeps **every** capture, up to 200, but only if
  `WHISPER_FLOW_KEEP_ALL_CAPTURES=true` or you run `whisper-flow capture-test`.
- Settings (`.env`), downloaded engines and models, a few state and log files.
  Nothing in them is a secret: the app has no passwords, keys or tokens.
- An in-memory log of the last 300 lines, which can contain pieces of a
  transcript. It reaches the clipboard only when you choose **Copy log** or
  **Copy last error**.

When a dictation cannot be typed, the transcript goes to the clipboard,
marked to stay out of Windows clipboard history and cloud sync.

**Privileges.** Installation is per user and needs no administrator rights on
either platform. The one elevated step is optional: **Install for all users**
on Windows asks for a UAC prompt, then copies the engine and models into
`%PROGRAMDATA%\whisper-flow`, where only an administrator can change them.
IT can also seed that folder itself. Nothing is installed as a service,
driver or scheduled task, and no firewall rule is added. It starts at sign-in
through a Startup shortcut (Windows) or an autostart entry (Linux). The
optional Linux source install can register a `systemd --user` unit instead.

**Self-diagnosis.** If the speech engine crashes natively on Windows, the app
runs a one-off diagnosis on a background thread. It reads the CPU and GPU, the
Windows crash report, the names of installed antivirus and EDR products, the
Smart App Control state and Defender's own event log. The findings go to a
local file and into **Copy last error**. They are never sent anywhere. It can
also hide ggml CPU kernels the engine ships with, or pin one thread, to get
the engine running again.

**Child processes.** Windows runs `powershell -NoProfile` for notification
toasts (text is quoted) and for reading Defender's event log during a
diagnosis. Linux runs `ydotool`, `xdotool`, `kdotool`, `wtype`, `xclip`,
`wl-paste`, `xsel`, `systemctl --user` and `nvidia-smi`. None goes through a
shell, apart from one `sh -c` that relaunches the AppImage after an update,
with its path quoted.

**What is not done.**

- **The Windows build is not code-signed.** An unsigned executable with a
  keyboard hook is the kind of thing endpoint protection flags, and has
  blocked this app before. IT can allow it by path, or by the hash of the
  build they approve.
- Downloaded models and engines are checked for size, not against a pinned
  hash. The update feed's hash comes from the same release as the file it
  describes, so it catches a bad download but not a compromised release.
  Update and model downloads are over HTTPS from GitHub and Hugging Face.
- The local speech engine on `127.0.0.1` has no authentication.
  Any process on the same machine can send it audio. Windows' default
  engine avoids this by using pipes.

## Third-party software

Everything here is open source. Versions float unless a pin is shown, and the
shipped build takes whatever was current when it was built, so the exact set is
whatever the release's build log recorded.

### Python packages (from PyPI)

| Package | Used for | Platform |
|---|---|---|
| PyYAML (≥6.0) | Reading configuration | All |
| requests (≥2.31) | Talking to the local speech engine | All |
| pyaudio (≥0.2.11), PortAudio | Recording from the microphone | All |
| webrtcvad (≥2.0.10) | Detecting speech in audio | All |
| typer (≥0.9) | The command line | All |
| setuptools (≥69, <81) | `webrtcvad` imports `pkg_resources` | All |
| pydantic (≥2.5), pydantic-settings (≥2.1) | Configuration | All |
| numpy (≥1.24) | Audio processing, echo cancellation | All |
| pystray (≥0.19) | Tray icon | All |
| pillow (≥10.0) | Tray and pill images | All |
| evdev (≥1.6.1) | Reading keyboard devices | Linux |
| pynput (≥1.7.6) | Hotkeys on X11 | Linux |
| pywin32 (≥306) | Windows APIs | Windows |
| velopack (≥0.0.1) | Install and delta updates | Windows |

Their own dependencies come with them. Build and test tools, which do not ship
in the release: hatchling, PyInstaller (≥6.0), pytest (pinned 9.2.0), ruff
(pinned 0.16.4), black, isort, mypy.

### Native components

| Component | Used for | Where it comes from |
|---|---|---|
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) v1.9.6 (ggml) | Whisper and Parakeet speech engine, compiled into the resident worker | Source, pinned to commit `96ec4d9` |
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) v0.6.0 | Cohere Transcribe engine, in its own worker | Source, pinned to commit `fcdf11c` |
| whisper.cpp prebuilt `whisper-server` | The engine for the Whisper models | Release `b5907`, bundled and downloaded |
| Vulkan loader, SPIRV-Headers, shaderc | GPU engine on Windows | MSYS2 packages |
| Microsoft Visual C++ runtime | Runs the worker on Windows | Bundled app-locally |
| CUDA toolkit, cmake | Building the GPU engine on Linux | Your system, only if you want it |

The workers are our own code on top of those libraries. They read audio
from a pipe and write text to one.

### Desktop libraries

| Library | Used for | Platform |
|---|---|---|
| GTK 4, libadwaita, PyGObject, pycairo | Settings window and the pill | Windows: MSYS2, bundled. Linux: your distro |
| gtk4-layer-shell | The pill on Wayland | Linux, your distro |
| ydotool, xdotool, kdotool, wtype | Typing and focus on Wayland and X11 | Linux, your distro |
| xclip, xsel, wl-clipboard | Clipboard | Linux, your distro |
| PulseAudio or PipeWire (`parec`) | Capturing system audio, for echo cancellation | Linux, your distro |
| Python 3.11+ | Runtime | Bundled in the AppImage and the Windows build |

GTK is not pinned: Windows takes MSYS2's newest GTK 4 and libadwaita on every
build, and the AppImage uses the host's.

### Speech models

Downloaded from Hugging Face, one file each. The Whisper models are 8-bit
quantised builds, for size.

| Model | Source |
|---|---|
| Whisper Large v3 Turbo, Medium, Small, Base, Tiny | `ggerganov/whisper.cpp`, from OpenAI's Whisper |
| Parakeet v3 (0.6B) | `ggml-org/parakeet-GGUF`, from NVIDIA |
| Cohere Transcribe 2 and Nano | `handy-computer/cohere-transcribe-2.0-gguf`, from Cohere |

Licences differ per component, and a few (pystray, pynput, GTK and PyGObject)
are LGPL. Read each project's own licence before relying on any of them.

### Build and release

GitHub Actions builds from this repository on every push. It uses
`actions/checkout`, `setup-python`, `upload-artifact`, `download-artifact`,
`msys2/setup-msys2` and the Velopack `vpk` tool, referenced by version tag
rather than commit hash. `anthropics/claude-code-action` runs the review
workflows and uses a repository secret. It never runs in the release build.

## Development

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e ".[dev]"
PYSTRAY_BACKEND=xorg xvfb-run -a .venv/bin/pytest -q
```

The settings-window tests need GTK 4, libadwaita and a display, and skip
silently where they are missing, so a green run without them has not tested
the UI. [CLAUDE.md](CLAUDE.md) has the full setup, the pinned toolchain and
the CI rules. Anything the app draws follows [DESIGN.md](DESIGN.md).

```
src/whisper_flow/
├── daemon.py          # tray app and the dictation flow
├── hotkey_*.py        # hotkeys: evdev and portal on Linux, native on Windows
├── audio.py           # recording
├── boost.py, echo.py  # voice boost and echo cancellation
├── streaming.py       # live typing
├── backend.py         # engine and model management
├── transcription.py   # talks to the speech engine
├── hud_app.py         # the pill
├── settings_gtk.py    # the settings window
├── settings_def.py    # which settings exist
└── config.py          # configuration
native/                # resident speech workers (Parakeet, Cohere)
packaging/             # AppImage and Windows installer
```

## Contributing

Bug reports and pull requests are welcome on
[GitHub](https://github.com/sguergachi/whisper-flow-linux). Run the tests
first, and add one with a fix.

## License

No licence has been chosen yet. Until a `LICENSE` file is added to the
repository, do not assume one.

## Support

- **Issues**: [GitHub Issues](https://github.com/sguergachi/whisper-flow-linux/issues)
- **Discussions**: [GitHub Discussions](https://github.com/sguergachi/whisper-flow-linux/discussions)

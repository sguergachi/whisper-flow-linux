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
| **General** | Notifications, Sounds, Debug logging, status, version and updates |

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

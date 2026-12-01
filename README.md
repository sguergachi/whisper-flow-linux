# WhisperFlow

Hold a key, talk, and the words appear in whatever you were typing into.

![The recording overlay, with a live waveform](docs/hud.gif)

> A fork of [sapountzis/whisper-flow-linux](https://github.com/sapountzis/whisper-flow-linux)
> by Andreas Sapountzis, whose commits open this repository's history.
> This fork adds live transcription, a Wayland layer-shell overlay with
> compositor blur, GPU transcription through whisper.cpp, and a Windows 11
> build. Bugs in any of that belong here, not upstream.

## What's new in 0.5

- **Lock on to the first field** (Settings -> Dictation -> Where it goes,
  Windows and Linux, off by default). Your words go to the field that had focus
  when you started, wherever you click next, and focus never moves. On Windows
  a native text box gets them directly; anything else is held while you work
  elsewhere and pasted in one go when you finish. On Linux the words go in
  through the accessibility bus (AT-SPI), which works on any compositor, GNOME
  included, for apps that expose their text fields: GTK, Qt, Firefox, and
  Chromium/Electron apps such as VS Code once accessibility is on (launch
  them with `--force-renderer-accessibility`). A field that cannot be reached
  holds the live words and leaves the finished text on the clipboard.
- **NVIDIA Parakeet** as a speech model (Settings -> Speech). On the same CPU
  it transcribed 48 seconds of speech in 3.9s against 21.9s for
  large-v3-turbo, with the same transcript, and loads in a fraction of a
  second. It covers 25 European languages, detects which one on its own, and
  runs in the app's own speech worker on Windows and Linux.
- whisper.cpp updated from v1.9.1 to v1.9.6.
- **Repeat unsure decodes** (Settings -> Speech): whisper re-decodes audio it
  is unsure of, up to five more times. By default only the final transcript
  does, so live typing stays quick; set it to Always or Off.
- A hot microphone (Settings -> Dictation -> Microphone), so a press starts
  recording at once, and the recording indicator appears the moment you press.
- Live typing no longer types junk from the first second of audio, finds the
  words it has typed by what they say, and uses the same audio conditioning as
  the final transcript.

## Features

- 🎤 **Voice Transcription**: Real-time speech-to-text, entirely on your
  machine, through a local whisper.cpp server
- 🔧 **System Tray**: Background daemon with tray icon and global hotkeys
- ⌨️ **Global Hotkeys**: Push-to-talk and single-press voice activation
- 📝 **Two dictate styles**: hold (push-to-talk) or tap-and-speak (auto-stop)
- ⚙️ **Configurable**: Customizable models and settings

## Windows 11

Download the installer from the
[latest release](https://github.com/sguergachi/whisper-flow-linux/releases),
run it, and hold `Ctrl+Alt` to dictate. Nothing else is required: the
installer ships a speech engine and model, so it transcribes offline from the
first launch, with no API key and no Python.

It installs per-user without administrator rights, adds itself to Startup so
it runs at login, and updates itself — **Check for updates** in the tray
menu. Updates are deltas, so they fetch only what changed rather than the
whole installer again.

Windows 11 22H2 or newer, because the overlay uses composition attributes
added in that release.

## Which model runs, and on what

Two separate things decide how fast dictation is: the **model**, and the
**engine** that runs it. **Settings → Speech** shows both, the engine first,
because a model is only as fast as what it runs on.

The installer ships the CPU engine and `base.en`, which keeps up with speech
on any machine from a two-core laptop upwards. On a PC with an NVIDIA card,
**Install GPU engine** on that page makes `large-v3-turbo` (and every other
model) run on the GPU. Until it is installed every model runs on the CPU,
`large-v3-turbo` included, and that model on a CPU takes tens of seconds per
sentence rather than a fraction of one. The page labels it `needs GPU` while
that is the case and `GPU` once it is not.

How the GPU engine arrives depends on the platform: Windows fetches a prebuilt
cuBLAS build (1.6GB, with a progress bar), while Linux compiles it from the
whisper.cpp sources — a one-time build that needs the CUDA toolkit (`nvcc`)
and `cmake` installed, which is why the offer only appears where they are.

| Machine | Model | Why |
|---|---|---|
| NVIDIA GPU, GPU engine installed | `large-v3-turbo` | Far more accurate, still faster than speech |
| Desktop or workstation CPU | `small.en-q8_0` | Keeps up given enough cores and RAM |
| Typical laptop | `base.en-q8_0` | Bundled; the safe default everywhere |
| Thin, old or 4GB machine | `tiny.en-q8_0` | Anything larger falls behind |

Picking a model there and saving it takes effect on the next daemon restart,
which the toast offers; the **in use** label reflects what is actually
loaded, not what was asked for.

The CPU models are the 8-bit builds. On a six-core desktop those transcribe
20–25% faster than the same model in full precision and download at half the
size, for the same transcript on eight of nine test clips. Notably it is
*only* the 8-bit ones worth having: the 5-bit builds are smaller again and
measurably **slower**, because unpacking five-bit weights costs more time
than the memory traffic it saves.

**Integrated graphics are not used, and cannot be.** whisper.cpp publishes
prebuilt binaries only for CPU and NVIDIA cuBLAS — no Vulkan, SYCL or
OpenVINO on any platform — so on an Intel or AMD GPU there is no engine to
point at. Those machines run on the CPU, with the model sized to it and one
thread per physical core — the count where the encoder measured fastest, and
well short of the point where oversubscription collapses it.

Nothing large is ever downloaded without being asked.

## Linux

Download **`WhisperFlow-*-x86_64.AppImage`** from the
[latest release](https://github.com/sguergachi/whisper-flow-linux/releases)
and **double-click it**.

One portable file for **most x86_64 Linux desktops** (Ubuntu 22.04 and newer,
Fedora, Arch, Mint, Debian bookworm+, Pop!_OS, …). It bundles the app, a
Python runtime, a speech engine and a starter model — no Python install, no
package manager, no terminal. The first time it runs it registers itself with
the desktop: an app-menu entry, an icon, and login autostart, so it behaves
like a normally installed program from then on.

Hold `Super+Alt` to dictate. Look for the microphone in the notification area.

Later builds replace this file from the tray: **Check for updates**. The
download happens in the background; clicking **Update** restarts into it
and swaps the AppImage in place, so the app-menu and login entries keep
working. The first build that can do this has to be downloaded by hand.

If the file manager will not run it the first time: right-click → Properties →
**Allow executing file as program**, then double-click again (browsers strip
that flag on download).

**Host bits that stay system-side** (the AppImage cannot own these):

- GTK 4 + libadwaita + the GTK typelibs — the app's own window toolkit
- `gtk4-layer-shell` — the overlay HUD on Wayland
- `ydotool` — typing into other apps on Wayland  
- membership in the `input` group — global hotkeys  
  (`sudo usermod -aG input $USER`, then log out and back in)
- the CUDA toolkit and `cmake` — but only if you want the GPU engine:
  upstream publishes no Linux CUDA binary, so it is compiled on your
  machine once, from the whisper.cpp sources

One more Wayland nuance: since GTK 4.23.3, the toolkit itself claims the
compositor's background-effect surface for every window, and the protocol
allows one claim per surface — so asking for one again kills the
connection at the first frame. The HUD and the settings window now skip
the layout: on those runtimes there is no frosted backdrop behind the pill
(any window tint still applies), on older stacks nothing changes.

```bash
# Debian/Ubuntu (gtk4-layer-shell is not packaged; see install.sh)
sudo apt install python3-gi gir1.2-gtk-4.0 libadwaita-1-0 ydotool cmake \
    nvidia-cuda-toolkit
# Arch
sudo pacman -S python-gobject gtk4 libadwaita gtk4-layer-shell ydotool \
    cuda cmake
# Fedora
sudo dnf install python3-gobject gtk4 libadwaita gtk4-layer-shell ydotool \
    cmake cuda-toolkit
```

### From source (developers)

```bash
git clone https://github.com/sguergachi/whisper-flow-linux.git
cd whisper-flow-linux
./packaging/linux/install.sh
# or: python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e .
```

## Usage

### System Tray

- **Right-click** the tray icon to access:
  - Settings — every option: speech model, hotkeys, dictation, notifications
  - Test Configuration
  - Exit

### Global Hotkeys

Two behaviours, three shortcuts (the third is a spare of the second):

| Shortcut | Default | How it works |
|---|---|---|
| **Push to talk** | `Super+Alt` | Hold while speaking. Release to stop and paste. |
| **Auto-transcribe** | `Ctrl+Alt+Space` | Tap once, then speak. Ends after silence and pastes. Tap again to stop early. |
| **Auto-transcribe (2nd)** | `Ctrl+Super+Alt` | Same as Auto-transcribe — extra hands-free key. |
| **Cancel** | `Escape` | Abort the current recording. |

Hold **all** keys of the auto chord together (not one after another). A
notification says **Listening** when the mic is open; the overlay is the other
“speak now” signal. Silence length is under **Settings → Dictation → Stopping**.
Change chords under **Settings → Hotkeys** (click a row, press the keys, Save).

### CLI Commands

```bash
# Initialize configuration
whisper-flow init-config

# Start daemon
whisper-flow daemon

# Stop daemon
whisper-flow stop

# Check status
whisper-flow status

# Test configuration
whisper-flow validate
```

## Troubleshooting

### Tray Icon Not Working?

If you see the tray icon but the menu doesn't appear:

1. **Check backend**: The daemon should show "Pystray backend: gtk"
2. **Verify gi module**: `python -c "import gi; print('OK')"`
3. **Restart daemon**: `whisper-flow stop && whisper-flow daemon`

### Common Issues

- **"No module named 'gi'"**: Install system packages from step 1
- **"XOrg backend"**: Ensure Python 3.12 and system packages are installed
- **No tray icon**: Check if your desktop environment supports system tray

### Manual Backend Selection

The GTK backend is configured by default. To use a different backend:

```bash
# Set environment variable
export PYSTRAY_BACKEND=appindicator
whisper-flow daemon

# Or edit config file
# ~/.config/whisper-flow/config.yaml: pystray_backend: "appindicator"
```

## Development

### Setup Development Environment

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Format code
black src/
isort src/
```

### Project Structure

```
whisper-flow/
├── src/whisper_flow/
│   ├── app.py          # Main application logic
│   ├── daemon.py       # System tray daemon
│   ├── cli.py          # Command-line interface
│   ├── audio.py        # Audio recording
│   ├── transcription.py # whisper.cpp server client
│   ├── backend.py      # Managed local whisper.cpp server
│   └── config.py       # Configuration management
├── pyproject.toml      # Project configuration
└── README.md          # This file
```

## Configuration

Settings live in `~/.config/whisper-flow/.env`, and every one of them can be
set from the environment instead. **Settings** in the tray menu opens a
window onto all of them; `whisper-flow status` prints what is in effect.

## License

The upstream project states MIT in its README but has never included a
LICENSE file, so there is no licence text or copyright line to inherit and
this fork cannot supply one on the original author's behalf. Treat the
licensing as unsettled until upstream adds one.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

- **Issues**: [GitHub Issues](https://github.com/sguergachi/whisper-flow-linux/issues)
- **Discussions**: [GitHub Discussions](https://github.com/sguergachi/whisper-flow-linux/discussions)
- **Upstream**: [sapountzis/whisper-flow-linux](https://github.com/sapountzis/whisper-flow-linux)
  — for anything predating this fork

### Manual Testing

Once setup is complete, you can run individual tests:

```bash
# Test tray functionality
python tests/test_tray.py

# Test daemon components
python tests/test_daemon_tray.py
```
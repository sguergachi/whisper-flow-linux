# whisper-flow for Windows

**Requires Windows 11 22H2 (build 22621) or later.**

Run the installer, then hold **Win+Alt**, talk, and let go.

There is one executable, `whisper-flow.exe`. It runs the tray app; it also
provides the recording overlay, which it launches for itself. The words are
typed into whatever had focus.

It lives in the notification area — there is no main window.

## What you need

* The installer includes a resident [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
  worker and a starter model. No separate server installation is needed.
* A microphone.

## Configuration

`%LOCALAPPDATA%\whisper-flow\.env`:

```ini
# Point at your own server, or leave blank for the managed one
WHISPER_FLOW_LOCAL_WHISPER_URL=http://127.0.0.1:8082

WHISPER_FLOW_HOTKEY_TRANSCRIBE=super+alt
WHISPER_FLOW_LIVE_TRANSCRIPTION=true

# Set to false if the notifications get in the way
WHISPER_FLOW_NOTIFICATIONS_ENABLED=true
```

With live transcription on, words are typed as you speak rather than all at
once at the end. A word is only typed once two consecutive passes agree on
it, so what lands is what the final transcript says.

## Windows machines without administrator access

The default local engine keeps the model loaded in a private worker process
and exchanges audio over process pipes. It opens no HTTP listening port and
requires no Windows service, firewall change, CUDA toolkit, or administrator
access. On an NVIDIA machine it uses Vulkan through the existing graphics
driver. CPU machines use the same resident worker on the CPU.

**Settings → Speech → Install GPU engine** downloads and selects
`ggml-large-v3-turbo`. The Windows Vulkan worker is already included, so
there is no CUDA engine archive to install. The model download is about
1.6 GB; interrupted downloads retry and resume when the server supplies a
file validator. The model stays loaded between recordings, including live
preview passes. GPU shaders are warmed before the worker reports ready,
so their first-use compilation does not time out the first live pass.

Before accepting a worker, the app decodes a bundled known
speech sample twice with the selected model and checks its words. This runs
locally and does not record the microphone. If the GPU produces incorrect
reference words, the app retries once without flash attention and cooperative matrix 2 kernels,
while keeping inference on the GPU. A running process that fails both checks
is rejected rather than being reported as a working transcription engine.

Windows dictation preserves natural voice speed and pitch. Legacy audio-speed
settings are ignored: shortening recordings by resampling changed the pitch
and made live and final decoding hear different speech. The app's speed comes
from the GPU and keeping the model loaded.

The legacy HTTP engine is still available under **Speech → Advanced → Local
engine → server**, or with `WHISPER_FLOW_LOCAL_ENGINE_TRANSPORT=server`.
Its Visual C++ runtime DLLs ship alongside the application and are copied
beside downloaded engines; there is no separate elevated runtime installer.
An explicit Server URL continues to use that external server.

If the worker fails, the app records the reason in
`%LOCALAPPDATA%\whisper-flow\resident-worker.log` and uses the existing
CLI fallback. It does not repeatedly download or relaunch the failed
worker. The worker remains subject to the machine's application and GPU
security policies; this design does not disable or alter them.

## How it works here, and how that differs from Linux

* **Hotkeys are read by polling; a small helper owns them while held.** A
  low-level keyboard hook inside the app would need Python's GIL in its
  callback, and while another thread held it Windows would block *all*
  system input - the mouse and keyboard freeze. So the app polls key state,
  and the keyboard hook lives in a separate helper process that does nothing
  else. It acts only once a hotkey's keys are all down, and then only on
  those keys - swallowing them until you let go, so Windows does not open
  Start or a menu while you dictate. Every other key passes through
  untouched; nothing is recorded, logged or sent anywhere.
* **The Windows key is taken out of the hold before anything is typed.**
  A held Win turns every injected character into a shell combination —
  Win+Down minimises the window, Win+D shows the desktop — so holding
  Win+Alt to dictate used to make the desktop do things on its own. The
  listener releases Win once, at the press, inside the no-op keystroke that
  stops Start opening, and never presses it back. It reads the end of the
  hold from the other key in the chord.
* **The overlay is composited by DWM** — acrylic backdrop, rounded corners,
  border — which is why the build floor is 22H2.

## Known limitations

* A key press shorter than about 16ms can be missed, since hotkeys are
  sampled at 60Hz. This does not matter for hold-to-talk.
* Applications running as administrator will not accept typed text unless
  whisper-flow also runs as administrator. That is a Windows security
  boundary, not something an application can work around.
* Only one copy runs at a time. A second is refused rather than started,
  because two hotkey listeners would record and type twice.

## When something is wrong

Right-click the tray icon and choose **Test Configuration**. It checks the
transcription backend, whether the server actually answers, the microphone,
and the hotkeys. If anything fails, the full report is copied to the
clipboard ready to paste into a bug report.

"""Configuration management for whisper-flow using Pydantic Settings."""

import os
import sys
from pathlib import Path
from typing import Literal

IS_WINDOWS = sys.platform == "win32"


def default_config_dir() -> Path:
    """Where settings live, per platform convention.

    Windows puts per-user application data under LOCALAPPDATA; a dotfile
    directory in the profile root is a Unix habit and looks misplaced there.
    """
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return Path(base) / "whisper-flow"
    return Path.home() / ".config" / "whisper-flow"


def default_hotkeys() -> dict[str, str]:
    """The same physical keys on every platform.

    Super+Alt, which is Win+Alt on a Windows keyboard. Windows briefly had
    Ctrl+Alt instead, on the grounds that releasing Win alone opens the Start
    menu - but muscle memory does not change at the OS boundary, and one
    binding to remember beats two. Alt is held with it, so the Start menu
    does not open on release.
    """
    return {
        "transcribe": "super+alt",
        # Single-press mode (speak until silence). A third modifier keeps it
        # from nesting inside push-to-talk super+alt or firing on any chord
        # that merely holds two of the three.
        "auto_transcribe": "ctrl+super+alt",
    }


_HOTKEYS = default_hotkeys()

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_env_file(config_dir=None) -> str | os.PathLike[str]:
    """Resolve a stable .env location.

    An explicit config directory owns its .env, even before the first save.
    Otherwise prefer the platform default, then project/CWD fallbacks.
    """
    explicit = config_dir if config_dir is not None else os.environ.get("WHISPER_FLOW_CONFIG_DIR")
    if explicit is not None:
        return Path(explicit).expanduser() / ".env"
    config_env = default_config_dir() / ".env"
    if config_env.exists():
        return config_env
    try:
        current_path = Path(__file__).resolve().parent
        max_levels = 8
        level = 0
        while level < max_levels:
            candidate = current_path / ".env"
            if candidate.exists():
                return candidate
            current_path = current_path.parent
            level += 1
    except Exception:
        pass
    return ".env"


class Config(BaseSettings):
    """Configuration manager for whisper-flow using Pydantic Settings."""

    model_config = SettingsConfigDict(
        env_prefix="WHISPER_FLOW_",
        env_file=_resolve_env_file(),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    def __init__(self, **values):
        # Resolve at construction, including an explicit config directory.
        # Otherwise settings can write one .env while startup reads another,
        # or a resident window keeps the pre-first-save path forever.
        if "_env_file" not in values:
            values["_env_file"] = _resolve_env_file(values.get("config_dir"))
        super().__init__(**values)

    # File paths
    config_dir: Path = Field(
        default_factory=default_config_dir,
        description="Configuration directory path",
    )

    # Audio configuration
    #
    # The four legacy short names (VAD_MODE, MIC_DEVICE_INDEX, SILENCE_TIMEOUT,
    # SAMPLE_RATE) come first in their alias lists because Field(env=...) is
    # silently ignored by pydantic-settings 2.x - for a long time only the
    # prefixed name worked, and anyone who set the short one was configuring
    # nothing. AliasChoices honours both.
    vad_mode: int = Field(
        default=2,
        ge=0,
        le=3,
        description="Voice Activity Detection mode (0-3)",
        validation_alias=AliasChoices("VAD_MODE", "WHISPER_FLOW_VAD_MODE"),
    )
    mic_device_index: int | None = Field(
        default=None,
        description="Microphone device index",
        validation_alias=AliasChoices(
            "MIC_DEVICE_INDEX", "WHISPER_FLOW_MIC_DEVICE_INDEX"),
    )
    # The name of the microphone mic_device_index was chosen as. On Windows
    # PortAudio numbers every device of every API in enumeration order, so
    # plugging in a headset - even an output - shifts the indices after it,
    # and a saved index alone recorded from whatever moved into its place.
    # Written by the settings window beside the index; see audio.pinned_index.
    mic_device_name: str | None = Field(
        default=None,
        description="Name of the chosen microphone",
        validation_alias=AliasChoices(
            "MIC_DEVICE_NAME", "WHISPER_FLOW_MIC_DEVICE_NAME"),
    )
    frame_ms: int = Field(
        default=30,
        gt=0,
        description="Audio frame duration in milliseconds",
    )
    silence_timeout: float = Field(
        default=1.5,
        gt=0.0,
        description="Silence timeout in seconds",
        validation_alias=AliasChoices(
            "SILENCE_TIMEOUT", "WHISPER_FLOW_SILENCE_TIMEOUT"),
    )
    sample_rate: int = Field(
        default=16000,
        gt=0,
        description="Audio sample rate in Hz",
        validation_alias=AliasChoices("SAMPLE_RATE", "WHISPER_FLOW_SAMPLE_RATE"),
    )
    speedup_audio: float = Field(
        default=1,
        description="Audio speed multiplier (1.0 = normal speed, 1.5 = 1.5x speed, etc.)",
        env="WHISPER_FLOW_SPEEDUP_AUDIO",
    )
    trim_silence: bool = Field(
        # Nothing to gain on a short dictation and 2.3x on a long one, where
        # the wait is actually felt. See audio.trim_silence.
        default=True,
        description="Drop silence either side of the speech before transcribing",
        env="WHISPER_FLOW_TRIM_SILENCE",
    )

    # UI configuration
    notification_timeout: int = Field(
        default=3000,
        description="Notification timeout in milliseconds",
        ge=1000,
        le=10000,
        env="WHISPER_FLOW_NOTIFICATION_TIMEOUT",
    )

    # Daemon Configuration
    daemon_enabled: bool = Field(
        default=True,
        description="Enable daemon mode with system tray",
        env="WHISPER_FLOW_DAEMON_ENABLED",
    )
    auto_stop_silence_duration: float = Field(
        # Long on purpose: auto-transcribe is for dictating at length, and a
        # pause to think must not end it. Escape or the stop button end it
        # sooner.
        default=100.0,
        description="Seconds of silence before auto-stopping recording",
        ge=0.5,
        le=600.0,
        validation_alias=AliasChoices(
            "WHISPER_FLOW_AUTO_STOP_SILENCE",
            "WHISPER_FLOW_AUTO_STOP_SILENCE_DURATION"),
    )
    pystray_backend: str = Field(
        default="gtk",
        description="Pystray backend for system tray (gtk, appindicator, xorg)",
        validation_alias=AliasChoices("PYSTRAY_BACKEND",
                                      "WHISPER_FLOW_PYSTRAY_BACKEND"),
    )

    # Stability and timeout configuration
    max_recording_duration: float = Field(
        default=400.0,
        description="Maximum recording duration in seconds before forced stop",
        ge=60.0,
        le=1800.0,  # 30 minutes max
        env="WHISPER_FLOW_MAX_RECORDING_DURATION",
    )
    processing_lock_timeout: float = Field(
        default=5.0,
        description="Timeout for acquiring processing lock in seconds",
        ge=1.0,
        le=30.0,
        env="WHISPER_FLOW_PROCESSING_LOCK_TIMEOUT",
    )
    watchdog_interval: float = Field(
        default=2.0,
        description="Watchdog check interval in seconds",
        ge=0.5,
        le=10.0,
        env="WHISPER_FLOW_WATCHDOG_INTERVAL",
    )
    queue_request_timeout: float = Field(
        default=30.0,
        description="Maximum age of queued requests in seconds before dropping",
        ge=10.0,
        le=300.0,
        env="WHISPER_FLOW_QUEUE_REQUEST_TIMEOUT",
    )

    notifications_enabled: bool = Field(
        default=True,
        description="Show desktop notifications at all",
        env="WHISPER_FLOW_NOTIFICATIONS_ENABLED",
    )
    sounds_enabled: bool = Field(
        default=True,
        description="A soft sound when dictation starts and when it stops",
        env="WHISPER_FLOW_SOUNDS_ENABLED",
    )
    notification_min_interval: float = Field(
        default=5.0,
        description="Seconds before the same notification may repeat",
        ge=0.0,
        le=3600.0,
        env="WHISPER_FLOW_NOTIFICATION_MIN_INTERVAL",
    )

    # Live (streaming) transcription
    live_transcription: bool = Field(
        default=True,
        description="Type text as you speak instead of all at once on release",
        env="WHISPER_FLOW_LIVE_TRANSCRIPTION",
    )
    keep_mic_hot: bool = Field(
        # Opening the capture stream is most of the wait between pressing the
        # hotkey and being able to speak, and the first open of a session is
        # the slowest. Held open and stopped between recordings, a press only
        # has to start it.
        #
        # On by default because the whole job of this app is to be ready when
        # asked. The cost is that the microphone stays reserved while idle
        # (it is not capturing - nothing is read or kept - but another app
        # wanting it exclusively will find it taken). Off releases it ninety
        # seconds after each recording, as before.
        default=True,
        description="Keep the microphone initialised so dictation starts at once",
        env="WHISPER_FLOW_KEEP_MIC_HOT",
    )
    lock_on_target: bool = Field(
        # Where dictation lands used to follow whatever was in front: the live
        # words were typed into the foreground window, or, if the user had
        # clicked away, the app dragged focus back to the window it started in
        # on every phrase. Locked on, the field focused when the dictation
        # began is the one it is delivered to, wherever the user goes next, and
        # without pulling focus around while they work somewhere else.
        default=False,
        description="Deliver dictation to the field it was started in, even if you click away",
        env="WHISPER_FLOW_LOCK_ON_TARGET",
    )
    live_interval: float = Field(
        default=0.5,
        description="Minimum seconds between live transcription passes",
        ge=0.3,
        le=5.0,
        env="WHISPER_FLOW_LIVE_INTERVAL",
    )

    # Managed local speech engine
    manage_local_server: bool = Field(
        default=True,
        description="Download and run a local whisper.cpp server automatically",
        env="WHISPER_FLOW_MANAGE_LOCAL_SERVER",
    )
    model_name: str = Field(
        # What ships with the build: the one model that keeps up with speech
        # on every machine, from a two-core laptop upwards. The setup window
        # offers better where the hardware allows it.
        default="ggml-base.en-q8_0",
        description="whisper.cpp model to download and run",
        env="WHISPER_FLOW_MODEL_NAME",
    )
    local_server_port: int = Field(
        default=8082,
        description="Port for the managed local server",
        ge=1024,
        le=65535,
        env="WHISPER_FLOW_LOCAL_SERVER_PORT",
    )
    local_engine_transport: Literal["auto", "server"] = Field(
        default="auto",
        description="Auto uses the resident Windows worker; server uses whisper.cpp HTTP",
        env="WHISPER_FLOW_LOCAL_ENGINE_TRANSPORT",
    )
    echo_cancellation: bool = Field(
        default=True,
        description=("Subtract what the computer is playing - headphone "
                     "leak, speakers - from the microphone while recording."),
        validation_alias=AliasChoices("WHISPER_FLOW_ECHO_CANCELLATION"),
    )
    smart_voice_amplification: bool = Field(
        default=True,
        description=("Prepare the mic signal for transcription: adaptive "
                     "noise handling, speech-band lift, and gain. One "
                     "toggle for all preprocessing."),
        # Legacy noise_filter env maps here so existing .env keeps working.
        validation_alias=AliasChoices(
            "WHISPER_FLOW_SMART_VOICE_AMPLIFICATION",
            "WHISPER_FLOW_NOISE_FILTER",
        ),
    )
    fast_encoder: bool = Field(
        # Whisper encodes a full 30 seconds whatever it was given, so a short
        # dictation spends most of its time on silence. Cutting the window to
        # the clip is worth 1.7-1.9x end to end - and it changes what comes
        # back. Measured against this server, "ask not what your country can
        # do for you" came back as "asked not" on two clips of five, at every
        # window size short enough to be worth setting.
        #
        # So it is off. A dictation tool that is half a second quicker and
        # occasionally types a different word than was said has not got
        # faster, it has got worse, and the person dictating cannot see which
        # words it changed. Anyone who wants the speed can have it from the
        # settings window. See transcription.audio_context.
        default=False,
        description="Match the encoder window to the length of each recording",
        env="WHISPER_FLOW_FAST_ENCODER",
    )

    # --- Decode knobs -------------------------------------------------------
    # Passed to the server per request, so no restart applies them. The
    # managed whisper.cpp server is started once and never restarted just to
    # change how it decodes; these become form fields on the /inference post.
    #
    # Beam search (beam_size > 1) keeps several candidate paths and picks the
    # best-scoring one. It is more stable than greedy on noisy input, but
    # measured against the café captures it traded one hallucination for
    # another rather than recovering words - so 1 (greedy) stays the default.
    beam_size: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Beam search width (1 = greedy; 5+ explores alternatives)",
        env="WHISPER_FLOW_BEAM_SIZE",
    )
    best_of: int = Field(
        default=2,
        ge=1,
        le=16,
        description="Candidate paths kept at each greedy step",
        env="WHISPER_FLOW_BEST_OF",
    )
    repeat_decode: str = Field(
        # whisper.cpp decodes audio it is unsure of again, at rising
        # temperatures, up to five more times. It rescues the odd noisy
        # sentence, and it is also how a live pass over forty seconds of audio
        # came to take thirty (#24). "final" keeps it for the closing
        # transcript, where accuracy is the point, and lets the live passes,
        # which are superseded anyway, decode once.
        default="final",
        description="Re-decode unsure audio: final transcript only, always, or off",
        env="WHISPER_FLOW_REPEAT_DECODE",
    )
    no_speech_thold: float = Field(
        # Lower means the decoder tries harder on quiet clips instead of
        # calling them "no speech". 0.4 is the app's long-standing value.
        default=0.4,
        ge=0.0,
        le=1.0,
        description="No-speech probability threshold (lower tries harder)",
        env="WHISPER_FLOW_NO_SPEECH_THOLD",
    )
    suppress_nst: bool = Field(
        # Experimental. Suppressing non-speech tokens stops [MUSIC] tags -
        # but measured against real captures it replaced the tags with word
        # fillers ("Thank you.", "Bye, guys.") that read as dictation and get
        # pasted. Off unless someone is testing it.
        default=False,
        description="Suppress non-speech tokens (experimental)",
        env="WHISPER_FLOW_SUPPRESS_NST",
    )

    # Local whisper.cpp configuration
    local_whisper_url: str | None = Field(
        default=None,
        description="URL for local whisper.cpp server (e.g. http://localhost:8082)",
        env="WHISPER_FLOW_LOCAL_WHISPER_URL",
    )

    # Hotkey Configuration
    hotkey_transcribe: str = Field(
        default_factory=lambda: _HOTKEYS["transcribe"],
        description="Hotkey for push-to-talk transcription",
        env="WHISPER_FLOW_HOTKEY_TRANSCRIBE",
    )
    hotkey_auto_transcribe: str = Field(
        default_factory=lambda: _HOTKEYS["auto_transcribe"],
        description="Hotkey for auto-stop transcription",
        env="WHISPER_FLOW_HOTKEY_AUTO_TRANSCRIBE",
    )

    # Logging configuration
    logging_enabled: bool = Field(
        default=False,  # Disable debug logging now that hotkeys work
        description="Enable debug logging and print statements",
        env="WHISPER_FLOW_LOGGING_ENABLED",
    )

    # Leave the last recording on disk. Off: the audio exists only while its
    # dictation runs (the retries re-read it) and is removed afterwards, so
    # no speech is left behind. On: audio-debug/last/ holds the newest
    # dictation's audio and report, and blank ones are kept under fail-*.
    keep_debug_audio: bool = Field(
        default=False,
        description="Keep the last recording on disk for troubleshooting",
        env="WHISPER_FLOW_KEEP_DEBUG_AUDIO",
    )

    # Keep a copy of every capture, not just the ones Whisper blanked.
    # The failure ring already archives blanks under audio-debug/fail-*;
    # this archives *everything* under audio-debug/samples/, so a week of
    # café dictation becomes a corpus for testing denoise and decode
    # changes against real recordings.
    keep_all_captures: bool = Field(
        default=False,
        description="Archive every capture to the samples library",
        env="WHISPER_FLOW_KEEP_ALL_CAPTURES",
    )

    @field_validator("hotkey_auto_transcribe", mode="before")
    @classmethod
    def retire_old_auto_default(cls, v):
        """Ctrl+Alt+Space was the default until Ctrl+Super+Alt took over.

        Settings writes a shortcut to .env only when it is changed, but a
        copy that saved the old default kept it there for good, and went on
        answering to Ctrl+Alt+Space after the default moved. It was never
        anyone's choice so much as what the app shipped with, so it follows
        the default now.
        """
        if isinstance(v, str) and "+".join(
                sorted(v.lower().replace(" ", "").split("+"))) == "alt+ctrl+space":
            return _HOTKEYS["auto_transcribe"]
        return v

    @field_validator("config_dir", mode="before")
    @classmethod
    def expand_config_dir(cls, v):
        """Expand config directory path and ensure it exists."""
        if isinstance(v, str):
            path = Path(os.path.expanduser(v))
        else:
            path = v
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_config_files(self):
        """Ensure configuration files exist with default content.

        Creating the config directory is all there is to it: every setting
        lives in the environment or the .env file, so nothing is written here.
        """


def reload_config(config_dir: Path | None = None) -> Config:
    """Read the current environment and settings file again."""
    return Config(config_dir=config_dir) if config_dir is not None else Config()

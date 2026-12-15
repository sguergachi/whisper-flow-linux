"""The settings schema: which knobs exist, and which .env key feeds each one.

Kept free of tkinter so the rules can be tested without a display. The
critical property this module owns is the mapping from a Config attribute to
the environment variable that actually sets it - the fields do not all use
the WHISPER_FLOW_ prefix (VAD_MODE, MIC_DEVICE_INDEX, SILENCE_TIMEOUT and
SAMPLE_RATE predate it), and writing the wrong name would save a setting
that silently never applies.

Clearing a field resets it: an empty value removes the key from the file, so
the default comes back. That is also the only safe way to unset keys that
must parse as numbers - an empty MIC_DEVICE_INDEX= line would fail to parse
and take the whole config down with it.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    key: str            # Config attribute
    env: str            # .env variable that feeds it
    label: str
    section: str
    kind: str = "str"   # str | password | bool | int | float | choice
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple = ()
    help: str = ""
    # Which titled group inside the page this belongs to. Layout lives here
    # rather than in the window because this module is the part that can be
    # tested without a display, and because a page that lists every field of
    # a section in one undivided column - which is what there was - stops
    # being readable at about six rows. Dictation had ten.
    group: str = ""
    # Real but rarely touched: watchdog intervals, frame sizes, lock
    # timeouts. Shown behind one expander so the page opens on the settings
    # people actually came for, without hiding anything from those who did.
    advanced: bool = False
    # Read by the daemon as it goes - at the start of each recording, or each
    # time it is needed - rather than once at startup, so a saved change is
    # taken up without restarting it. See needs_restart.
    live: bool = False


SECTIONS = ("Model", "Hotkeys", "Dictation", "General")

# One line per group, only where its rows do not already say it. A
# description that repeats the rows below it is noise, and said each thing
# twice.
GROUP_HELP = {
    ("Hotkeys", "Shortcuts"): "Click a shortcut, then press the new keys.",
}

ADVANCED_HELP = ""

# What a collapsed, all-advanced group holds, said on the row itself.
ADVANCED_SUBTITLES = {
    "Engine": "Server and decoding, for troubleshooting",
}

# What the window offers. Not every Config field: a key the window does not
# show is still read from the .env file, so anything here can go without
# breaking a setup that relies on it. What is left out, and why:
#
#   internal timers   processing lock, watchdog, queue expiry - tuned in the
#                     code, never a preference
#   audio plumbing    sample rate, frame size, voice-detection mode - the
#                     engine wants 16 kHz and the rest is tuned to it
#   legacy            silence timeout (read by nothing), audio speed (changes
#                     pitch; Windows ignores it), trim silence
#   footguns          the daemon switch (off stops the app), the tray backend
#                     (decided at import, before the config is read)
#   testing           keep every capture
#   notification fine print, the local server's port and whether to run it
#   decoding          beam width, best-of, the no-speech threshold and hiding
#                     non-speech tags - each measured against real captures,
#                     and each trades one failure for another; the defaults
#                     are the measured best
FIELDS = (
    # --------------------------------------------------------------- Hotkeys
    # Two bindings, two behaviours. Push-to-talk is hold-to-speak.
    # Auto-transcribe is single-press hands-free: tap -> speak -> silence ends
    # -> paste. There used to be a second hands-free chord (a leftover from
    # the cloud "command" mode); one key is one thing to remember, so it is
    # gone and the auto shortcut keeps the three-modifier chord.
    Field("hotkey_transcribe", "WHISPER_FLOW_HOTKEY_TRANSCRIBE",
          "Push to talk", "Hotkeys", group="Shortcuts",
          help="Hold to speak, release to paste"),
    Field("hotkey_auto_transcribe", "WHISPER_FLOW_HOTKEY_AUTO_TRANSCRIBE",
          "Auto-transcribe", "Hotkeys", group="Shortcuts",
          help="Tap, then speak. Stops on silence"),

    # ------------------------------------------------------------- Dictation
    Field("mic_device_index", "MIC_DEVICE_INDEX", "Microphone",
          "Dictation", "choice",   # choices filled in from the device list
          help="System default follows your system",
          group="Microphone"),
    Field("keep_mic_hot", "WHISPER_FLOW_KEEP_MIC_HOT",
          "Keep mic ready", "Dictation", "bool",
          help="Starts recording instantly",
          group="Microphone"),
    Field("smart_voice_amplification",
          "WHISPER_FLOW_SMART_VOICE_AMPLIFICATION",
          "Boost voice", "Dictation", "bool",
          help="Cleans up and levels quiet speech",
          group="Microphone"),

    Field("echo_cancellation", "WHISPER_FLOW_ECHO_CANCELLATION",
          "Cancel echo", "Dictation", "bool",
          help="Removes what your computer is playing",
          group="Microphone"),

    Field("live_transcription", "WHISPER_FLOW_LIVE_TRANSCRIPTION",
          "Live typing", "Dictation", "bool",
          help="Types while you speak",
          group="Typing", live=True),
    Field("live_interval", "WHISPER_FLOW_LIVE_INTERVAL",
          "Update interval (s)", "Dictation", "float", 0.3, 5.0,
          help="Lower is snappier, uses more CPU",
          group="Typing", live=True),
    Field("lock_on_target", "WHISPER_FLOW_LOCK_ON_TARGET",
          "Lock to starting field", "Dictation", "bool",
          help="Even if you switch windows",
          group="Typing", live=True),

    Field("auto_stop_silence_duration", "WHISPER_FLOW_AUTO_STOP_SILENCE",
          "Silence to stop (s)", "Dictation", "float", 0.5, 600.0,
          help="Auto-transcribe only",
          group="Stopping", live=True),
    Field("max_recording_duration", "WHISPER_FLOW_MAX_RECORDING_DURATION",
          "Max recording (s)", "Dictation", "float", 60.0, 1800.0,
          group="Stopping", live=True),

    # The engine: kept out of sight. Its defaults are what nearly everyone
    # wants, so it sits collapsed at the foot of Dictation.
    Field("local_whisper_url", "WHISPER_FLOW_LOCAL_WHISPER_URL",
          "Server URL", "Dictation",
          help="Empty uses the built-in one",
          group="Engine", advanced=True),
    Field("local_engine_transport", "WHISPER_FLOW_LOCAL_ENGINE_TRANSPORT",
          "Local engine", "Dictation", "choice", choices=("auto", "server"),
          help="Auto keeps the model loaded",
          group="Engine", advanced=True),
    Field("fast_encoder", "WHISPER_FLOW_FAST_ENCODER",
          "Fast encoder", "Dictation", "bool",
          help="Faster, less accurate",
          group="Engine", advanced=True),
    Field("repeat_decode", "WHISPER_FLOW_REPEAT_DECODE",
          "Retry unsure audio", "Dictation", "choice",
          choices=("final", "always", "off"),
          help="Final only keeps live typing fast",
          group="Engine", advanced=True),

    # --------------------------------------------------------------- General
    Field("notifications_enabled", "WHISPER_FLOW_NOTIFICATIONS_ENABLED",
          "Notifications", "General", "bool", group="App", live=True),
    Field("sounds_enabled", "WHISPER_FLOW_SOUNDS_ENABLED",
          "Sounds", "General", "bool",
          help="When dictation starts and stops",
          group="App", live=True),
    Field("logging_enabled", "WHISPER_FLOW_LOGGING_ENABLED",
          "Debug logging", "General", "bool",
          help="Used by Copy log",
          group="App", live=True),
    Field("keep_debug_audio", "WHISPER_FLOW_KEEP_DEBUG_AUDIO",
          "Keep last recording", "General", "bool",
          help="Saves your last audio, to troubleshoot",
          group="App", live=True),
)


# The Config attributes a running daemon takes from the file without a restart.
LIVE_KEYS = frozenset(field.key for field in FIELDS if field.live)
_LIVE_ENV = frozenset(field.env for field in FIELDS if field.live)


def needs_restart(updates) -> bool:
    """Whether saving these .env writes needs the daemon restarted.

    A restart is the riskiest thing Save does - the app goes away and has to
    come back - and most of what people change does not need one: how long
    silence runs before stopping, live typing, sounds. Those the daemon reads
    from the file again at its next recording. Only what is set up once, at
    startup - the hotkeys, the microphone, the engine, the model - is worth
    taking it down for.
    """
    return any(env not in _LIVE_ENV for env in updates)


def serialize(value) -> str:
    """A Python value as its .env representation."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def updates_from(values: dict, current: dict) -> dict[str, str | None]:
    """The .env writes needed to take `current` to `values`.

    Only changed keys are written. A field cleared to empty removes its key
    from the file, resetting it to the default - never an empty value, which
    for numeric keys would be a parse error at the next launch.
    """
    updates: dict[str, str | None] = {}
    for field in FIELDS:
        if field.key not in values:
            continue
        raw, old = values[field.key], current.get(field.key)
        if field.kind == "bool":
            if bool(raw) != bool(old):
                updates[field.env] = serialize(bool(raw))
            continue
        raw = str(raw).strip()
        if raw == "":
            if old is not None and str(old) != "":
                updates[field.env] = None
            continue
        if field.kind in ("int", "float"):
            try:
                if old is not None and float(raw) == float(old):
                    continue
            except (TypeError, ValueError):
                pass
            number = float(raw)
            updates[field.env] = serialize(
                number if field.kind == "float" else int(number))
        elif old is None or raw != str(old):
            updates[field.env] = raw
    return updates


# Canonical order for modifiers in a saved hotkey string. Parsing treats the
# combination as a set, but the UI and the .env file stay readable if every
# capture writes them in the same order.
# Super before alt so a Linux default chord still reads "super+alt", not
# "alt+super", when re-recorded from the settings window.
_HOTKEY_MOD_ORDER = ("ctrl", "super", "alt", "shift")


def format_hotkey(parts) -> str:
    """Join key names into the config form: ``ctrl+alt+k``, ``super+alt``.

    Modifiers first in a fixed order, then the rest alphabetically. Empty
    input becomes an empty string (cleared shortcut).
    """
    names = {str(p).strip().lower() for p in parts if str(p).strip()}
    # Config and both platform listeners treat these as the same key.
    if "cmd" in names or "win" in names or "meta" in names:
        names.discard("cmd")
        names.discard("win")
        names.discard("meta")
        names.add("super")
    if "control" in names:
        names.discard("control")
        names.add("ctrl")
    mods = [m for m in _HOTKEY_MOD_ORDER if m in names]
    rest = sorted(names - set(_HOTKEY_MOD_ORDER))
    return "+".join(mods + rest)


def validate_hotkey(value: str) -> str | None:
    """Why a hotkey combination is not usable, or None if it is."""
    for part in value.split("+"):
        if not part.strip():
            return f"'{value}' has an empty key name"
    return None


def validate(values: dict) -> str | None:
    """The first thing wrong with these values, or None if they can be saved."""
    for field in FIELDS:
        if field.key not in values or field.kind == "bool":
            continue
        raw = str(values[field.key]).strip()
        if raw == "":
            continue                # cleared: resets to the default
        if field.kind in ("int", "float"):
            try:
                number = float(raw)
            except ValueError:
                return f"{field.label}: '{raw}' is not a number"
            if field.minimum is not None and number < field.minimum:
                return f"{field.label}: must be at least {field.minimum:g}"
            if field.maximum is not None and number > field.maximum:
                return f"{field.label}: must be at most {field.maximum:g}"
        if field.key.startswith("hotkey_"):
            problem = validate_hotkey(raw)
            if problem:
                return f"{field.label}: {problem}"
            # One or two modifiers alone - Win, say - used to be refused
            # here ("needs a key beyond the modifiers"), because firing as
            # they go down would fire on every chord that holds them. They
            # fire on a tap now, pressed and let go with nothing between
            # (hotkey_tap), so Win+E stays Win+E.
    return None


# What a dropdown shows for each saved value. The .env keeps the raw word
# ("final"); the row shows it as a person would write it ("Final only").
CHOICE_LABELS = {
    "local_engine_transport": {"auto": "Auto", "server": "Server"},
    "repeat_decode": {"final": "Final only", "always": "Always", "off": "Off"},
}


def choice_label(key: str, raw: str) -> str:
    return CHOICE_LABELS.get(key, {}).get(raw, raw)


def choice_raw(key: str, label: str) -> str:
    for raw, shown in CHOICE_LABELS.get(key, {}).items():
        if shown == label:
            return raw
    return label


def _mb(mb: int) -> str:
    return f"{mb} MB" if mb < 1000 else f"{mb / 1000:.1f} GB"


def model_sizes(item: dict) -> str:
    """'264 MB download · 545 MB RAM', or on a GPU '... · 745 MB VRAM, 560 MB RAM'."""
    text = f"{_mb(item['size_mb'])} download"
    memory = [f"{_mb(mb)} {kind}"
              for mb, kind in ((item.get("vram_mb"), "VRAM"),
                               (item.get("ram_mb"), "RAM")) if mb]
    return text + (" · " + ", ".join(memory) if memory else "")


# The names the model list shows. The file names say how each was built
# (ggml, q8_0) and which languages it knows (.en) in a form nobody reads;
# the list says which model it is, and the row's second line the rest.
_MODEL_NAMES = {
    "ggml-large-v3-turbo": ("Large v3 Turbo", "Multilingual"),
    "cohere-transcribe-2.0-Q4_K_M": ("Cohere Transcribe 2", "14 languages"),
    "cohere-transcribe-2.0-nano-Q8_0": ("Cohere Transcribe 2 Nano", "14 languages"),
    "ggml-parakeet-tdt-0.6b-v3-q8_0": ("Parakeet v3", "25 languages"),
    "ggml-medium.en-q8_0": ("Medium", "English"),
    "ggml-small.en-q8_0": ("Small", "English"),
    "ggml-base.en-q8_0": ("Base", "English"),
    "ggml-tiny.en-q8_0": ("Tiny", "English"),
}


def model_title(name: str) -> str:
    """'Small' for ggml-small.en-q8_0; a model we do not know keeps its name."""
    known = _MODEL_NAMES.get(name)
    return known[0] if known else name.replace("ggml-", "")


# How the models compare, for the Speed and Accuracy columns: a rank from
# 1 to 5 against the others in this list, not a measurement. Accuracy
# follows the published word error rates (the Open ASR leaderboard,
# Cohere's Transcribe 2 report, Whisper's own paper): Cohere Transcribe 2
# alone at the top - 4.39% English WER, and ahead on every noisy,
# accented, long-form and multilingual set. The Nano (5.22%), Parakeet v3
# (6.38%) and Large v3 Turbo (Large v3: 7.84%) a step under it: the Nano
# makes a fifth more errors than the 2B in English, half again as many in
# other languages and twice as many when a speaker switches language. Then
# Medium, Small, Base and Tiny in that order. A short clean clip all of
# them get right says nothing here; that is how the Nano got a 5 at first. Speed depends on what runs the model, so it has two
# ranks: on a GPU everything up to Medium keeps up with speech and Large v3
# Turbo is close; on a processor the big Whisper models fall far behind,
# Cohere Transcribe 2 keeps up at about eight times speech on six cores, and
# Parakeet and the Cohere Nano, built for it, are faster still.
#                                   speed on GPU, on CPU, accuracy
_MODEL_TRAITS = {
    "cohere-transcribe-2.0-Q4_K_M":    (4, 3, 5),
    "cohere-transcribe-2.0-nano-Q8_0": (5, 5, 4),
    "ggml-large-v3-turbo":            (4, 1, 4),
    "ggml-parakeet-tdt-0.6b-v3-q8_0": (5, 4, 4),
    "ggml-medium.en-q8_0":            (3, 2, 4),
    "ggml-small.en-q8_0":             (5, 3, 3),
    "ggml-base.en-q8_0":              (5, 4, 2),
    "ggml-tiny.en-q8_0":              (5, 5, 1),
}
SPEED_WORDS = ("Slowest", "Slow", "Steady", "Fast", "Fastest")
ACCURACY_WORDS = ("Rough", "Fair", "Good", "Very good", "Best")

# How heavy each model sits on the machine while it works: the memory it
# holds and the compute a recording costs, 1 light to 5 heavy. On the GPU
# most of that is video memory, and the processor stays free for whatever
# else is running; on the processor a large model takes every core it is
# given for as long as it transcribes, and its weights in RAM besides.
#                                   on GPU, on CPU
_MODEL_LOAD = {
    "cohere-transcribe-2.0-Q4_K_M":    (4, 5),
    "cohere-transcribe-2.0-nano-Q8_0": (2, 2),
    "ggml-large-v3-turbo":            (4, 5),
    "ggml-parakeet-tdt-0.6b-v3-q8_0": (3, 3),
    "ggml-medium.en-q8_0":            (3, 4),
    "ggml-small.en-q8_0":             (2, 3),
    "ggml-base.en-q8_0":              (1, 2),
    "ggml-tiny.en-q8_0":              (1, 1),
}
LOAD_WORDS = ("Very light", "Light", "Moderate", "Heavy", "Very heavy")


def model_traits(item: dict) -> tuple[int, int] | None:
    """(speed, accuracy), each 1-5, as the model would run here.

    None for a model not in the catalogue: a hand-placed file could be
    anything, and a meter that guessed would be a meter that lies.
    """
    traits = _MODEL_TRAITS.get(item["name"])
    if traits is None:
        return None
    gpu, cpu, accuracy = traits
    return (gpu if item.get("accelerated") else cpu), accuracy


# The model list, most accurate first, by the same published error rates
# the Accuracy meter is ranked from - finer than its five bars, so models
# sharing a rank still come in the order of their numbers: Transcribe 2
# 4.39%, its Nano 5.22, Parakeet v3 6.38, Large v3 Turbo about Large v3's
# 7.8, then Whisper's English models by size.
_ACCURACY_ORDER = (
    "cohere-transcribe-2.0-Q4_K_M",
    "cohere-transcribe-2.0-nano-Q8_0",
    "ggml-parakeet-tdt-0.6b-v3-q8_0",
    "ggml-large-v3-turbo",
    "ggml-medium.en-q8_0",
    "ggml-small.en-q8_0",
    "ggml-base.en-q8_0",
    "ggml-tiny.en-q8_0",
)


def by_accuracy(items: list[dict]) -> list[dict]:
    """The model list, most accurate first.

    A model not in the catalogue - a bundled or hand-placed file the app is
    using - stays at the top, where the inventory puts it: it is the one
    that is true now, and there is no rank to place it by.
    """
    def rank(item):
        try:
            return _ACCURACY_ORDER.index(item["name"])
        except ValueError:
            return -1
    return sorted(items, key=rank)


def model_load(item: dict) -> int | None:
    """How heavy the model is on this machine, 1 light to 5 heavy.

    None for a model not in the catalogue, as for its other meters.
    """
    load = _MODEL_LOAD.get(item["name"])
    if load is None:
        return None
    gpu, cpu = load
    return gpu if item.get("accelerated") else cpu


def model_facts(item: dict, on_cpu: bool = False) -> str:
    """The model row's second line: 'Multilingual · 1.6 GB'.

    What it understands and what it costs to fetch. Recommended is said
    beside the name, and how fast and how accurate in the row's meters;
    the memory figures wait in the tooltip (model_sizes). `on_cpu` marks
    the one model that runs on the processor while the rest of the list
    runs on the GPU - the exception, said where it applies.
    """
    parts = []
    known = _MODEL_NAMES.get(item["name"])
    if known:
        parts.append(known[1])
    if item.get("size_mb"):
        parts.append(_mb(item["size_mb"]))
    if on_cpu:
        parts.append("Processor only")
    return " · ".join(parts)


# How the hotkey rows draw each key. The saved form stays lower case
# (ctrl+alt+space); this is only what the keycaps say.
_KEY_NAMES = {"ctrl": "Ctrl", "alt": "Alt", "shift": "Shift",
              "space": "Space", "enter": "Enter", "tab": "Tab",
              "esc": "Esc", "escape": "Esc", "backspace": "Backspace",
              "capslock": "Caps Lock", "insert": "Insert",
              "delete": "Delete", "home": "Home", "end": "End",
              "page_up": "Page Up", "page_down": "Page Down"}


def hotkey_caps(value: str, windows: bool = False) -> list[str]:
    """['Ctrl', 'Alt', 'Space'] for ctrl+alt+space: one keycap per key."""
    caps = []
    for part in (value or "").split("+"):
        part = part.strip().lower()
        if not part:
            continue
        if part in ("super", "cmd", "win", "meta"):
            caps.append("Win" if windows else "Super")
        elif part in _KEY_NAMES:
            caps.append(_KEY_NAMES[part])
        elif len(part) == 1:
            caps.append(part.upper())
        elif part[0] == "f" and part[1:].isdigit():
            caps.append(part.upper())
        else:
            caps.append(part.replace("_", " ").title())
    return caps

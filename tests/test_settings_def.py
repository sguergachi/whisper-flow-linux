"""The settings schema, and its contract with Config.

The env names in the schema are the whole point: Config does not use the
WHISPER_FLOW_ prefix for every field (VAD_MODE, MIC_DEVICE_INDEX,
SILENCE_TIMEOUT, SAMPLE_RATE predate it), so a wrong name here saves a
setting that silently never applies. The first test feeds every single
schema key through a real Config to prove the mapping.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from whisper_flow import settings_def
from whisper_flow.config import Config

# A distinctive, valid value per constrained field. Anything not listed gets
# a plain string, which every unconstrained field accepts.
_PROBE = {
    "vad_mode": ("3", 3),
    "mic_device_index": ("5", 5),
    "sample_rate": ("48000", 48000),
    "frame_ms": ("20", 20),
    "pystray_backend": ("xorg", "xorg"),
    "local_server_port": ("18081", 18081),
    "local_engine_transport": ("server", "server"),
    "notification_timeout": ("5000", 5000),
    "live_interval": ("1.7", 1.7),
    "silence_timeout": ("2.5", 2.5),
    "auto_stop_silence_duration": ("3.5", 3.5),
    "speedup_audio": ("1.5", 1.5),
    "max_recording_duration": ("120.0", 120.0),
    "notification_min_interval": ("7.5", 7.5),
    "processing_lock_timeout": ("7.0", 7.0),
    "watchdog_interval": ("1.5", 1.5),
    "queue_request_timeout": ("60.0", 60.0),
    "beam_size": ("5", 5),
    "best_of": ("4", 4),
    "no_speech_thold": ("0.5", 0.5),
}


@pytest.mark.parametrize("field", settings_def.FIELDS,
                         ids=lambda f: f.key)
def test_every_schema_env_name_actually_feeds_config(field, monkeypatch):
    for other in settings_def.FIELDS:
        monkeypatch.delenv(other.env, raising=False)
    if field.kind == "bool":
        raw, expected = "true", True
    elif field.key in _PROBE:
        raw, expected = _PROBE[field.key]
    elif field.kind in ("int", "float"):
        # Stay inside any min/max the field declares (noise floor is 1.2–5).
        number = 42.0
        if field.maximum is not None:
            number = min(number, float(field.maximum))
        if field.minimum is not None:
            number = max(number, float(field.minimum))
        if field.kind == "int":
            number = int(number)
        raw, expected = str(number), float(number) if field.kind == "float" else number
    else:
        raw, expected = "probe-value", "probe-value"
    monkeypatch.setenv(field.env, raw)

    config = Config(_env_file=None)

    assert getattr(config, field.key) == expected


# ------------------------------------------------------------------ updates
def test_updates_only_cover_what_changed():
    current = {"live_interval": "0.9", "logging_enabled": False}
    values = {"live_interval": "1.4", "logging_enabled": False}

    assert settings_def.updates_from(values, current) == {
        "WHISPER_FLOW_LIVE_INTERVAL": "1.4",
    }


def test_equivalent_numbers_are_not_a_change():
    """0.90 and 0.9 are the same setting; rewriting it would be noise."""
    assert settings_def.updates_from(
        {"live_interval": "0.90"}, {"live_interval": "0.9"}) == {}


def test_a_cleared_field_removes_the_key():
    """Empty means reset to default - the key goes, no empty value stays."""
    updates = settings_def.updates_from(
        {"mic_device_index": ""}, {"mic_device_index": "3"})
    assert updates == {"MIC_DEVICE_INDEX": None}


def test_bools_serialize_the_way_pydantic_reads_them():
    assert settings_def.updates_from(
        {"logging_enabled": True}, {"logging_enabled": False}) == {
        "WHISPER_FLOW_LOGGING_ENABLED": "true",
    }


# ---------------------------------------------------------------- validation
def test_validate_accepts_good_values():
    assert settings_def.validate({
        "live_interval": "1.2",
        "hotkey_transcribe": "super+alt",
        "mic_device_index": "",          # cleared: back to the default device
    }) is None


def test_validate_rejects_non_numbers_and_out_of_range():
    assert "not a number" in settings_def.validate({"live_interval": "fast"})
    assert "at most" in settings_def.validate({"live_interval": "99"})
    assert "at least" in settings_def.validate({"live_interval": "0.1"})


def test_validate_rejects_a_hotkey_with_an_empty_part():
    problem = settings_def.validate({"hotkey_transcribe": "super++alt"})
    assert "empty key name" in problem


def test_validate_rejects_a_two_modifier_single_press_hotkey():
    """ctrl+shift is held by dozens of shortcuts; it must never be a
    single-press binding (the usual cause is the layout-switch shortcut
    eating the Space out of Ctrl+Shift+Space during capture)."""
    problem = settings_def.validate({"hotkey_auto_transcribe": "ctrl+shift"})
    assert "beyond the modifiers" in problem
    problem = settings_def.validate({"hotkey_auto_transcribe": "alt+shift"})
    assert "beyond the modifiers" in problem
    problem = settings_def.validate({"hotkey_auto_transcribe": "ctrl"})
    assert "beyond the modifiers" in problem


def test_validate_allows_three_modifier_single_press_hotkeys():
    """ctrl+super+alt is the shipped auto-transcribe hotkey: three modifiers
    are distinctive enough to be a real shortcut, and it must stay saveable."""
    assert settings_def.validate({"hotkey_auto_transcribe": "ctrl+super+alt"}) is None


def test_validate_allows_the_modifiers_only_push_to_talk_default():
    """super+alt push-to-talk is the shipped default; it must stay saveable."""
    assert settings_def.validate({"hotkey_transcribe": "super+alt"}) is None
    assert settings_def.validate(
        {"hotkey_auto_transcribe": "ctrl+shift+space"}) is None


def test_format_hotkey_orders_modifiers_then_keys():
    assert settings_def.format_hotkey({"k", "alt", "ctrl"}) == "ctrl+alt+k"
    assert settings_def.format_hotkey(["super", "alt"]) == "super+alt"
    assert settings_def.format_hotkey([]) == ""


def test_format_hotkey_normalises_cmd_and_control_aliases():
    assert settings_def.format_hotkey({"cmd", "alt"}) == "super+alt"
    assert settings_def.format_hotkey({"control", "shift", "a"}) == "ctrl+shift+a"


# ------------------------------------------------------------------- layout
def test_every_field_names_a_group():
    """A field with no group renders in an untitled block above the rest.

    That is how the pages looked before they were grouped: one undivided
    column per section, ten rows deep on Dictation. A new field must not be
    able to reintroduce it by omission.
    """
    ungrouped = [f.key for f in settings_def.FIELDS if not f.group]
    assert not ungrouped, f"no group set for: {', '.join(ungrouped)}"


def test_each_group_keeps_a_readable_number_of_ordinary_rows():
    """The reason for grouping in the first place, held to a number.

    Expert rows sit behind an expander and do not count against this: they
    are one row until someone opens them.
    """
    from collections import Counter

    counts = Counter((f.section, f.group)
                     for f in settings_def.FIELDS if not f.advanced)
    too_long = {key: n for key, n in counts.items() if n > 5}
    assert not too_long, f"groups needing a split: {too_long}"


def test_an_all_advanced_group_is_one_collapsed_row():
    """Not a heading over a lone Advanced expander: the window folds such a
    group (the engine) into a single expander named for it."""
    from collections import defaultdict

    kinds = defaultdict(set)
    for field in settings_def.FIELDS:
        kinds[(field.section, field.group)].add(field.advanced)
    hidden = {key for key, seen in kinds.items() if seen == {True}}
    assert hidden == {("Dictation", "Engine")}
    source = (Path(__file__).resolve().parents[1]
              / "src/whisper_flow/settings_gtk.py").read_text(encoding="utf-8")
    assert "settings_def.ADVANCED_SUBTITLES.get(" in source
    assert set(settings_def.ADVANCED_SUBTITLES) <= {g for _, g in hidden}


def test_the_engine_settings_are_out_of_the_model_page():
    assert not [f.key for f in settings_def.FIELDS if f.section == "Model"]


def test_group_help_refers_to_groups_that_exist():
    """A typo in a heading would silently drop its description."""
    real = {(f.section, f.group) for f in settings_def.FIELDS}
    assert set(settings_def.GROUP_HELP) <= real


def test_hotkey_fields_explain_hold_vs_tap():
    """Settings once listed two identical auto shortcuts with blank help.

    One row each now, and the labels and help must still say how the two
    modes differ: hold-to-speak vs tap-then-silence.
    """
    by_key = {f.key: f for f in settings_def.FIELDS}
    ptt = by_key["hotkey_transcribe"]
    auto = by_key["hotkey_auto_transcribe"]

    assert "hold" in ptt.help.lower()
    assert "release" in ptt.help.lower() or "paste" in ptt.help.lower()

    assert "tap" in auto.help.lower()
    assert "silence" in auto.help.lower()



def test_no_group_description_repeats_its_rows():
    """Each thing is said once: a group description that restates the hints
    under it only doubles the reading."""
    for (section, group), text in settings_def.GROUP_HELP.items():
        words = {w.strip(".,").lower() for w in text.split() if len(w) > 4}
        for field in settings_def.FIELDS:
            if (field.section, field.group) == (section, group) and field.help:
                hint = {w.strip(".,").lower() for w in field.help.split()
                        if len(w) > 4}
                assert not (words & hint), (group, field.key, words & hint)


def test_hints_stay_short():
    for field in settings_def.FIELDS:
        assert len(field.help) <= 40, (field.key, field.help)
        assert len(field.label) <= 24, (field.key, field.label)


def test_model_rows_say_download_and_memory_apart():
    """'350MB' alone did not say whether that was disk or memory."""
    cpu = {"size_mb": 264, "vram_mb": None, "ram_mb": 545}
    assert settings_def.model_sizes(cpu) == "264 MB download · 545 MB RAM"
    # On a GPU a model takes video memory and the GPU runtime's main memory.
    gpu = {"size_mb": 1624, "vram_mb": 2060, "ram_mb": 590}
    assert (settings_def.model_sizes(gpu)
            == "1.6 GB download · 2.1 GB VRAM, 590 MB RAM")
    # A model outside the catalogue has no measured memory; none is invented.
    unknown = {"size_mb": 82, "vram_mb": None, "ram_mb": None}
    assert settings_def.model_sizes(unknown) == "82 MB download"


def test_the_window_leaves_out_what_nobody_should_need_to_change():
    """Internal timers, audio plumbing, legacy and footgun switches are not
    offered. Config still reads each from the .env, so a setup that relies
    on one keeps working."""
    offered = {f.key for f in settings_def.FIELDS}
    gone = {"silence_timeout", "speedup_audio", "trim_silence", "sample_rate",
            "frame_ms", "vad_mode", "keep_all_captures", "daemon_enabled",
            "pystray_backend", "processing_lock_timeout", "watchdog_interval",
            "queue_request_timeout", "notification_min_interval",
            "notification_timeout", "local_server_port",
            "manage_local_server",
            # Decoding: each trades one failure for another.
            "beam_size", "best_of", "no_speech_thold", "suppress_nst"}
    assert not offered & gone, offered & gone
    for key in gone:
        assert key in Config.model_fields, f"{key} is no longer read at all"


def test_models_are_listed_by_name_not_by_file():
    from whisper_flow.backend import MODELS

    assert settings_def.model_title("ggml-small.en-q8_0") == "Small"
    assert settings_def.model_title("ggml-large-v3-turbo") == "Large v3 Turbo"
    # One we do not know keeps its own name, without the ggml- prefix.
    assert settings_def.model_title("ggml-hand-made") == "hand-made"
    # Every catalogued model has a name and a language line.
    for name in MODELS:
        assert settings_def.model_title(name) != name.replace("ggml-", ""), name
    item = {"name": "ggml-small.en-q8_0", "size_mb": 264, "ram_mb": 545}
    # The row's second line: what it understands and what it costs to
    # fetch. Recommended is beside the name, not repeated here.
    assert settings_def.model_facts(item) == "English · 264 MB"
    turbo = {"name": "ggml-large-v3-turbo", "size_mb": 1624,
             "recommended": True}
    assert settings_def.model_facts(turbo) == "Multilingual · 1.6 GB"
    # The one model off the GPU says so, in plain words; the rest do not.
    assert (settings_def.model_facts(item, on_cpu=True)
            == "English · 264 MB · Runs on your processor")


def test_every_catalogued_model_is_ranked_for_the_meters():
    from whisper_flow.backend import MODELS

    for name in MODELS:
        on_gpu = settings_def.model_traits({"name": name, "accelerated": True})
        on_cpu = settings_def.model_traits({"name": name, "accelerated": False})
        assert on_gpu and on_cpu, f"{name} has no meters"
        for level in (*on_gpu, *on_cpu):
            assert 1 <= level <= 5, (name, level)
        # Accuracy is the model's; only speed depends on what runs it.
        assert on_gpu[1] == on_cpu[1], name
        assert on_gpu[0] >= on_cpu[0], f"{name} is faster on the processor"
    # A file nobody catalogued gets no meters rather than invented ones.
    assert settings_def.model_traits({"name": "ggml-hand-made"}) is None
    # The ranks say what the list is for: the small models trade accuracy
    # for speed, and Turbo is only fast with a GPU behind it.
    tiny = settings_def.model_traits({"name": "ggml-tiny.en-q8_0",
                                      "accelerated": False})
    turbo = settings_def.model_traits({"name": "ggml-large-v3-turbo",
                                       "accelerated": False})
    assert tiny[0] > turbo[0] and tiny[1] < turbo[1]


def test_the_model_list_runs_from_most_accurate_down():
    from whisper_flow.backend import MODELS

    names = [item["name"] for item in settings_def.by_accuracy(
        [{"name": name} for name in MODELS])]
    assert set(names) == set(MODELS), "a catalogued model has no place"
    assert names[0] == "cohere-transcribe-2.0-Q4_K_M"
    assert names[-1] == "ggml-tiny.en-q8_0"
    # Never against the meter: a model above another has at least its bars.
    bars = [settings_def.model_traits({"name": n})[1] for n in names]
    assert bars == sorted(bars, reverse=True), list(zip(names, bars))
    # A file the app is using that nobody catalogued stays on top.
    mixed = [{"name": "ggml-tiny.en-q8_0"}, {"name": "my-own-model"},
             {"name": "cohere-transcribe-2.0-Q4_K_M"}]
    assert [i["name"] for i in settings_def.by_accuracy(mixed)] == [
        "my-own-model", "cohere-transcribe-2.0-Q4_K_M", "ggml-tiny.en-q8_0"]


def test_every_catalogued_model_says_how_heavy_it_is():
    from whisper_flow.backend import MODELS

    for name in MODELS:
        on_gpu = settings_def.model_load({"name": name, "accelerated": True})
        on_cpu = settings_def.model_load({"name": name, "accelerated": False})
        assert on_gpu and on_cpu, f"{name} has no load meter"
        assert 1 <= on_gpu <= on_cpu <= 5, (
            f"{name} is lighter on the processor than on the GPU")
    assert settings_def.model_load({"name": "ggml-hand-made"}) is None
    # The big models are the heavy ones, and Tiny is the lightest there is.
    tiny = settings_def.model_load({"name": "ggml-tiny.en-q8_0"})
    turbo = settings_def.model_load({"name": "ggml-large-v3-turbo"})
    assert tiny == 1 and turbo == 5
    assert len(settings_def.LOAD_WORDS) == 5


def test_shortcuts_are_drawn_as_keycaps():
    assert settings_def.hotkey_caps("ctrl+alt+space") == ["Ctrl", "Alt", "Space"]
    assert settings_def.hotkey_caps("super+alt") == ["Super", "Alt"]
    assert settings_def.hotkey_caps("super+alt", windows=True) == ["Win", "Alt"]
    assert settings_def.hotkey_caps("ctrl+shift+k") == ["Ctrl", "Shift", "K"]
    assert settings_def.hotkey_caps("f9") == ["F9"]
    assert settings_def.hotkey_caps("capslock") == ["Caps Lock"]
    assert settings_def.hotkey_caps("") == []


def test_dropdowns_show_words_and_save_the_raw_value():
    """The row says "Final only"; the .env still says "final"."""
    for field in settings_def.FIELDS:
        for raw in field.choices or ():
            shown = settings_def.choice_label(field.key, raw)
            assert settings_def.choice_raw(field.key, shown) == raw
            assert shown[:1].isupper(), (field.key, shown)

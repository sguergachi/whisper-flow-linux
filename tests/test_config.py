"""Settings must be read from the same directory that Save writes to."""

from whisper_flow import config as config_module
from whisper_flow.config import Config, reload_config


def test_explicit_directory_does_not_read_personal_settings(tmp_path, monkeypatch):
    personal = tmp_path / 'personal'
    personal.mkdir()
    (personal / '.env').write_text('MIC_DEVICE_INDEX=12\n')
    monkeypatch.setattr(config_module, 'default_config_dir', lambda: personal)
    assert Config(config_dir=tmp_path / 'other').mic_device_index is None


def test_explicit_directory_loads_its_own_settings(tmp_path):
    (tmp_path / '.env').write_text('MIC_DEVICE_INDEX=7\n')
    assert Config(config_dir=tmp_path).mic_device_index == 7


def test_environment_directory_is_used_on_reload(tmp_path, monkeypatch):
    monkeypatch.setenv('WHISPER_FLOW_CONFIG_DIR', str(tmp_path))
    assert reload_config().mic_device_index is None
    (tmp_path / '.env').write_text('MIC_DEVICE_INDEX=9\n')
    assert reload_config().mic_device_index == 9


def test_explicit_env_file_none_still_disables_file_loading(tmp_path):
    (tmp_path / '.env').write_text('MIC_DEVICE_INDEX=7\n')
    assert Config(config_dir=tmp_path, _env_file=None).mic_device_index is None


def test_reload_keeps_an_explicit_directory(tmp_path):
    config = Config(config_dir=tmp_path)
    (tmp_path / '.env').write_text('MIC_DEVICE_INDEX=6\n')
    assert reload_config(config.config_dir).mic_device_index == 6


def test_auto_transcribe_defaults_to_ctrl_super_alt(tmp_path, monkeypatch):
    """Ctrl+Win+Alt on a Windows keyboard."""
    monkeypatch.delenv('WHISPER_FLOW_HOTKEY_AUTO_TRANSCRIBE', raising=False)
    assert Config(config_dir=tmp_path).hotkey_auto_transcribe == 'ctrl+super+alt'


def test_a_saved_old_default_follows_the_new_one(tmp_path, monkeypatch):
    """A copy that saved Ctrl+Alt+Space when it was the default kept it in
    .env, and kept answering to it after the default moved."""
    monkeypatch.delenv('WHISPER_FLOW_HOTKEY_AUTO_TRANSCRIBE', raising=False)
    for saved in ('ctrl+alt+space', 'alt+ctrl+space', 'Ctrl+Alt+Space'):
        (tmp_path / '.env').write_text(
            f'WHISPER_FLOW_HOTKEY_AUTO_TRANSCRIBE={saved}\n')
        assert Config(config_dir=tmp_path).hotkey_auto_transcribe == \
            'ctrl+super+alt', saved
    # A shortcut the user chose is theirs.
    (tmp_path / '.env').write_text(
        'WHISPER_FLOW_HOTKEY_AUTO_TRANSCRIBE=ctrl+shift+d\n')
    assert Config(config_dir=tmp_path).hotkey_auto_transcribe == 'ctrl+shift+d'

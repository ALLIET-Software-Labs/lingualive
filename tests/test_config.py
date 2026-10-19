from lingualive.config import Settings
from lingualive.errors import humanize_error
from lingualive.hotkey import display_hotkey, normalize_hotkey, to_pynput
from lingualive.startup import startup_command
import pytest


def test_settings_roundtrip_ignores_unknown_keys(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        '{"model_preset": "high", "font_size": 99, "mystery": true, "opacity": 0.1}',
        encoding="utf-8",
    )
    loaded = Settings.load(path)
    assert loaded.model_preset == "high"
    assert loaded.font_size == 48
    assert loaded.opacity == 0.55
    assert not hasattr(loaded, "mystery")
    loaded.hotkey = "ctrl+alt+s"
    loaded.save(path)
    again = Settings.load(path)
    assert again.hotkey == "ctrl+alt+s"
    assert again.model_preset == "high"


def test_broken_settings_fall_back(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{", encoding="utf-8")
    assert Settings.load(path).model_preset == "medium"


def test_hotkey_requires_a_modifier():
    assert to_pynput("ctrl+shift+l") == "<ctrl>+<shift>+l"
    assert display_hotkey("ctrl+shift+l") == "Ctrl+Shift+L"
    assert normalize_hotkey("Ctrl+Shift+L") == "ctrl+shift+l"
    with pytest.raises(ValueError):
        to_pynput("l")


def test_errors_are_actionable():
    assert "GPU" in humanize_error(RuntimeError("CUDA out of memory"))
    assert "audio device" in humanize_error(RuntimeError("PortAudio invalid device")).lower()
    assert "offline" in humanize_error(RuntimeError("LocalEntryNotFoundError: model")).lower()


def test_startup_command_uses_this_interpreter():
    command = startup_command()
    assert command.startswith('"')
    assert "-m lingualive" in command


def test_device_list_hides_windows_driver_paths():
    from lingualive.audio.devices import is_hidden_device

    assert is_hidden_device("Microsoft Sound Mapper - Input")
    assert is_hidden_device("Primary Sound Capture Driver")
    assert is_hidden_device(r"Input (@System32\drivers\bthhfenum.sys)")
    assert is_hidden_device("Input ()")
    assert not is_hidden_device("Headset (B31)")
    assert not is_hidden_device("Microphone (Realtek HD Audio Mic input)")

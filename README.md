# LinguaLive

Live English subtitles for speech in other languages. LinguaLive listens to your microphone, your computer's audio, or both, and shows a floating caption bar. Recognition and translation run on your machine. After a model is downloaded, it works offline.

Nothing you say is uploaded. Captions are not saved.

## What you need

- Windows 10 or later, or Linux with PulseAudio or PipeWire
- Python 3.11 or newer
- About 2 GB of free disk space for the recommended model
- Optional: an NVIDIA GPU. On Windows the installer includes the CUDA 12 libraries the speech engine needs, so you do not install the CUDA toolkit separately. A 6 GB card is enough for the Medium and High presets. If the GPU cannot be used, LinguaLive switches to the CPU.

## Install

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m lingualive
```

Linux:

```bash
sudo apt install python3-venv libportaudio2
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m lingualive
```

The first launch opens Settings. Download a speech model, pick an audio source, then press **Ctrl+Shift+L** (or the Start button). The shortcut is global, so it works while another window is focused. Closing Settings leaves LinguaLive in the system tray.

## Models

LinguaLive uses one open model for both recognition and translation into English (`faster-whisper`, Whisper's translate task). A second translation model would use more memory and add delay, which is the wrong trade for live captions.

| Preset | Model | Download | When to use it |
| --- | --- | --- | --- |
| Low | small | About 500 MB | Clear speech, fastest, lightest. Weaker on many Indian languages. |
| Medium | medium | About 1.5 GB | Recommended. Better across Indian and international languages, and comfortable on a 6 GB GPU. |
| High | large-v3-turbo | About 1.6 GB | Best live accuracy. Pin the spoken language if auto-detect misses. |

Processing can be Auto, GPU, or CPU. Auto uses the GPU when CUDA is available and otherwise uses the CPU. If the GPU runs out of memory, switch to Low or CPU.

## Audio

- **Microphone** listens to you or someone in the room.
- **System audio** listens to what the computer is playing (a video, a call, a browser). On Windows this is a WASAPI loopback of the selected speaker. On Linux it is the monitor source of that output. You do not need to enable Stereo Mix.
- **Both** mixes the two.

Auto-detect covers the languages Whisper was trained on, including Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, and Urdu, plus common international languages. Pin a language in Settings when the guess is wrong.

## Captions

The overlay stays above other windows and does not take keyboard focus. Drag it to move it. Provisional words are dimmer until a second pass agrees with them, so the line does not flicker every fraction of a second. After you stop speaking, the last sentence stays up for a few seconds, then the bar shrinks to a listening pill.

Click-through lets the overlay ignore the mouse. Turn that on only after you have placed it.

## Privacy

- Audio is processed only while listening is on.
- Transcripts are not written to disk.
- The log at `%APPDATA%\LinguaLive\lingualive.log` (or `~/.config/lingualive/lingualive.log`) records timings and errors, not the words.
- The network is used only when you download a model from Hugging Face. Telemetry from that library is disabled.
- Models are stored under the LinguaLive data folder.

## Develop

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m lingualive --list-devices
.\.venv\Scripts\python.exe -m lingualive --check-ui
```

`--check-ui` writes `build/ui-settings.png` and `build/ui-overlay.png`.

## If something goes wrong

- **No captions.** Confirm the model is downloaded, the right microphone or speaker is selected, and the input meter moves while someone is speaking.
- **The shortcut does nothing.** Another app may own it. Pick a different one under Shortcuts. On Wayland, global shortcuts are often blocked; use the tray menu.
- **Captions lag.** Use the Low preset, or Processing: GPU. Very long speech without a pause is trimmed so the model does not fall further behind.
- **Wrong language.** Pin it in the Spoken language menu. The High preset is fast but a weaker language detector than Medium.
- **GPU memory error.** Choose Low, or Processing: CPU. Stop listening to release the model.

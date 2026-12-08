# LinguaLive

**Live, local, private English subtitles for speech on your computer.**

An open-source desktop product by **[ALLIET Software Labs](https://alliet.company/)** · **Version 0.1.0** · **MIT License**

[Website](https://alliet.company/) · [GitHub](https://github.com/ALLIET-Software-Labs) · [Email (`contact@alliet.company`)](mailto:contact@alliet.company) · [X](https://x.com/allietlabs) · [LinkedIn](https://www.linkedin.com/company/alliet-software-labs) · [Instagram](https://www.instagram.com/allietsoftwarelabs/) · [Facebook](https://www.facebook.com/people/Alliet-Software-Labs/61595647765690/)

---

LinguaLive listens to your microphone, whatever your computer is playing, or both, and displays live English captions in a floating overlay bar while the speaker is still talking.

Recognition and translation run completely on your machine. There is no account, no cloud upload, and no transcript saved to disk. After a speech model is downloaded, LinguaLive works with the network off.

## What it does

- **Speech-to-English live captions:** English is transcribed directly; other languages are translated into English by the same local model.
- **Flexible audio capture:** Listens to your microphone, system audio (a video, a call, a browser), or both mixed together. On Windows, system audio uses a WASAPI loopback of the selected output device (Stereo Mix is not required). On Linux, it uses that output's monitor source.
- **Always-on-top floating bar:** Stays above other windows without stealing keyboard focus. Drag anywhere to move it, or drag an edge/corner to resize it; the shape stays fixed while words update.
- **Readable two-line rolling display:** Words appear as they are recognized. When a third line starts, the oldest line leaves.
- **Customizable appearance:** Configure font, text color, opacity, position, language badge, and optional click-through mode.
- **Global shortcut & tray app:** Start and stop listening from any window with **Ctrl+Shift+L**. Closing Settings keeps LinguaLive running in the system tray (single-instance).
- **Optional launch at login:** Starts quietly in the tray when you sign in (no account or cloud sign-in).
- **Three model presets:** Low (`small`), Medium (`medium`, default), and High (`large-v3-turbo`).

## Windows installers

Two per-user Windows installers are built in `dist/` (no administrator password required; Start menu and desktop shortcuts included):

| Installer | File | Best for |
| --- | --- | --- |
| **GPU** | `dist/LinguaLive-Setup-GPU.exe` (~1.0 GB) | PCs with an NVIDIA GPU. Bundles the CUDA 12 (`cuBLAS` + `cuDNN 9`) libraries so captions stay fast without installing the CUDA Toolkit separately. |
| **CPU** | `dist/LinguaLive-Setup-CPU.exe` (~90 MB) | PCs without an NVIDIA GPU, or when you want a smaller download. Runs inference on the CPU (slower than GPU). |

The speech model is not bundled inside the installer. On first launch, open **Models** in Settings and download Low, Medium, or High (any model already cached on the PC is detected automatically).

> **Windows SmartScreen note:** Because the installers are not yet code-signed, Windows may show a SmartScreen prompt. Click **More info**, then **Run anyway**.

## System requirements

### Minimum (CPU build + Low preset)

- **OS:** Windows 10 or later (**64-bit / x64 only**), or Linux (64-bit) with PulseAudio or PipeWire
- **CPU:** 64-bit multi-core processor (4+ threads recommended)
- **RAM:** **4 GB** minimum for **Low** (`small`, `int8`); **8 GB** minimum for **Medium** or **High** on CPU
- **GPU:** Not required (CPU fallback/CPU build supported, though live captions will lag behind fast speech on older CPUs)
- **Disk space:** **~1.5 GB free** for the CPU build (~335 MB installed) + Low model (~500 MB)

### Recommended (GPU build + Medium/High preset)

- **OS:** Windows 10 or Windows 11 (**64-bit / x64**)
- **RAM:** **16 GB**
- **GPU:** **NVIDIA GPU with 6 GB+ VRAM** (supports **Medium** and **High** comfortably; 2–4 GB VRAM cards can run **Low** or fall back to CPU) with an NVIDIA driver supporting **CUDA 12**
- **Disk space:** **~4–5 GB free** for the GPU build (~2.3 GB installed) + Medium/High model (~1.5–1.6 GB)

### Building or running from source

- **Python:** 3.11 or newer

## Models

One open model performs both speech recognition and translation into English (`faster-whisper`, Whisper's `translate` task for non-English speech).

| Preset | Model | Download | Compute (GPU / CPU) | When to use it |
| --- | --- | --- | --- | --- |
| **Low** | `small` | ~500 MB | `int8_float16` / `int8` | Fastest and lightest. Good for clear speech in common languages; weaker on many Indian languages. |
| **Medium** *(default)* | `medium` | ~1.5 GB | `int8_float16` / `int8` | Recommended default. Strong across Indian and international languages; comfortable on a 6 GB GPU. |
| **High** | `large-v3-turbo` | ~1.6 GB | `float16` / `int8_float16` | Highest live accuracy. Pin the spoken language in Settings if auto-detect misses. |

Processing mode can be **Auto**, **GPU**, or **CPU**. **Auto** uses CUDA when available and falls back to CPU if CUDA is unavailable or runs out of memory.

- **Models cache (Windows):** `%APPDATA%\LinguaLive\models`
- **Config file (Windows):** `%APPDATA%\LinguaLive\config.json`

## Audio and languages

- **Microphone:** Listens to you or someone in the room.
- **System audio:** Listens to what the computer is playing.
- **Both:** Mixes microphone and system audio.

Auto-detect covers the languages Whisper supports, including Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, and Urdu, along with major international languages. Pin a spoken language in Settings whenever auto-detect guesses wrong (pinning helps most for non-English speech).

## Captions

- Drag anywhere on the bar to move it, or drag an edge/corner to resize it. Position and size are saved on release.
- Words accumulate in place; the top line only scrolls out when a third line starts.
- Normal pauses keep the bar visible; after ~20 seconds of silence, the bar clears.
- **Click-through** makes the overlay ignore mouse clicks (enable it only after positioning the bar; while active, drag, resize, settings, and close on the bar are disabled).

## Privacy

- Audio is processed in memory only while listening is active.
- Transcripts are never written to disk or uploaded.
- Logs at `%APPDATA%\LinguaLive\lingualive.log` (or `~/.config/lingualive/lingualive.log` on Linux) record timings and errors only — never spoken words.
- Network access happens only when you choose to download a model from Hugging Face. Hugging Face telemetry is disabled.

## Install from source

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m lingualive
```

### Linux

```bash
sudo apt install python3-venv libportaudio2
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m lingualive
```

The first launch opens Settings. Download a speech model, choose an audio source, and press **Ctrl+Shift+L** (or click **Start**). Closing Settings leaves LinguaLive in the system tray.

After editing source files, quit LinguaLive from the tray and relaunch it so changes take effect.

## Develop & test

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m lingualive --list-devices
.\.venv\Scripts\python.exe -m lingualive --check-ui
```

`--check-ui` writes UI preview renders to `build/ui-settings.png` and `build/ui-overlay.png`.

To return the source to the saved live-caption baseline:

```powershell
git checkout perfect
```

## Open-source stack

LinguaLive is built on these open-source projects (their respective licenses apply to their own code):

| Piece | Role |
| --- | --- |
| [OpenAI Whisper](https://github.com/openai/whisper) | Speech recognition and translation model |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Local Whisper inference wrapper via CTranslate2 |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | Fast C++ inference engine on GPU and CPU |
| [PySide6](https://doc.qt.io/qtforpython/) | Settings UI, system tray icon, and floating caption overlay |
| [sounddevice](https://github.com/spatialaudio/python-sounddevice) | Microphone capture through PortAudio |
| [SoundCard](https://github.com/bastibe/SoundCard) | System-audio WASAPI / monitor loopback capture |
| [soxr](https://github.com/dofuuz/python-soxr) | High-quality resampling to 16 kHz mono |
| [pynput](https://github.com/moses-palmer/pynput) | Global keyboard shortcuts |
| [NumPy](https://numpy.org/) | Audio buffer processing |
| [pytest](https://github.com/pytest-dev/pytest) | Automated test suite |

On Windows, the GPU build bundles NVIDIA `cuBLAS` and `cuDNN` runtime libraries from their official pip packages (governed by NVIDIA's software license, separate from LinguaLive's MIT license).

## What already works well

- Captions appear while speech is still ongoing (~0.5 s after each phrase), rather than waiting until the speaker finishes.
- Lines stay readable: landed words are not rewritten, repeated loops are collapsed, and common Whisper outro hallucinations (e.g., *"thanks for watching"*) are filtered while genuine *"thank you"* phrases are kept.
- Graceful GPU-to-CPU fallback if CUDA cannot run a pass.

## Roadmap & open areas

Contributions are welcome on these next steps:

- **Non-English accuracy & latency tuning:** Pinning the spoken language and using the High preset already help. A longer listen window specifically for non-English speech would improve translation smoothness at the cost of a small extra delay.
- **Short-clip language stabilization:** Auto-detect on ~1 second of audio can confuse nearby languages; locking the language once confident would recover dropped words.
- **Signed Windows installer & Linux/macOS packages:** Code-signing the Windows installers and packaging native releases for Linux and macOS.
- **Linux audio & Wayland shortcuts:** Deeper testing and fixes for PipeWire/PulseAudio monitor sources and Wayland global shortcut support.

## Known limitations

These are inherent trade-offs of a fast local live model:

- A word cannot appear before it is spoken, and a pass on a mid-range GPU takes ~0.3 s, so captions trail speech slightly.
- English transcription will remain more accurate than short-window live translation from other languages.
- The **High** preset (`large-v3-turbo`) is more accurate than **Medium**, but weaker at automatic language detection — pin the spoken language when needed.
- Captions are intentionally never saved; there is no transcript export.
- While **Click-through** is enabled, the overlay ignores all mouse actions (drag, resize, settings, close).
- On Wayland, global hotkeys are often restricted by the compositor; use the tray menu instead.

## Contributing

We welcome bug reports, language accuracy feedback, UI/audio improvements, and pull requests from the community.

Helpful ways to contribute:

- **Report language issues:** Note the spoken language, preset (**Low**, **Medium**, or **High**), and whether it was **Auto** or pinned, along with a brief description of what was said vs. shown (please do not paste private third-party transcripts).
- **Add or update tests:** Add coverage in `tests/` when changing caption or audio rules and run `pytest` before submitting.
- **Improve Linux support:** Help refine PipeWire/PulseAudio monitor capture and Wayland shortcut behavior.
- **Refine caption readability or translations:** Help improve phrasing/stabilization or update language names in [src/lingualive/languages.py](src/lingualive/languages.py).

Design principles to preserve (please discuss before changing):

- Keep LinguaLive **100% local and account-free** — never upload audio or captions.
- Keep **multilingual-to-English translation** support (do not replace with an English-only model).
- Do not re-enable word timestamps or buffer completed words behind a queue before painting them (both add noticeable caption lag).
- Do not overwrite already-committed on-screen words with later rephrases.

The known-good live-caption snapshot is tagged `perfect` in git.

## Troubleshooting

- **No captions appear:** Verify a model is downloaded, the correct mic/speaker is selected, and the input level meter moves when audio plays.
- **Shortcut does nothing:** Another application may have claimed `Ctrl+Shift+L`; assign a different shortcut under **Shortcuts** (or use the system tray menu on Wayland).
- **Captions lag behind:** Switch to the **Low** preset or set **Processing** to **GPU**. Long uninterrupted speech is automatically trimmed to prevent runaway delay.
- **Missing words in non-English speech:** Pin the spoken language in Settings, and try the **High** preset.
- **GPU out-of-memory error:** Switch to **Low** or set **Processing** to **CPU**. Stop listening to release VRAM.

## License

LinguaLive is open-source software released under the **[MIT License](LICENSE)**.

---

## About ALLIET Software Labs

LinguaLive is built and open-sourced by **[ALLIET Software Labs](https://alliet.company/)**, an independent engineering and product studio based in Hyderabad, India, building AI systems, web products, and automation software.

- **Website:** [https://alliet.company/](https://alliet.company/)
- **Email:** [contact@alliet.company](mailto:contact@alliet.company)
- **GitHub:** [https://github.com/ALLIET-Software-Labs](https://github.com/ALLIET-Software-Labs)
- **X (Twitter):** [https://x.com/allietlabs](https://x.com/allietlabs)
- **LinkedIn:** [https://www.linkedin.com/company/alliet-software-labs](https://www.linkedin.com/company/alliet-software-labs)
- **Instagram:** [https://www.instagram.com/allietsoftwarelabs/](https://www.instagram.com/allietsoftwarelabs/)
- **Facebook:** [https://www.facebook.com/people/Alliet-Software-Labs/61595647765690/](https://www.facebook.com/people/Alliet-Software-Labs/61595647765690/)

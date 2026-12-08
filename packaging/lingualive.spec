# -*- mode: python ; coding: utf-8 -*-
"""Windows build of LinguaLive.

Set LINGUALIVE_GPU=1 to include the NVIDIA libraries. Set it to 0 for the
smaller CPU installer. The speech models are not bundled; the app downloads
the one the user picks.
"""

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).resolve().parent
gpu = os.environ.get("LINGUALIVE_GPU", "1") == "1"
folder = "LinguaLive-GPU" if gpu else "LinguaLive-CPU"

datas = [
    (str(root / "assets" / "lingualive-icon.jpg"), "assets"),
]
binaries = []
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("sounddevice")
binaries += collect_dynamic_libs("soxr")
datas += collect_data_files("faster_whisper")
datas += collect_data_files("soundcard")

hidden = [
    "faster_whisper",
    "ctranslate2",
    "sounddevice",
    "soundcard",
    "soxr",
    "numpy",
    "pynput",
    "pynput.keyboard",
    "pynput.mouse",
    "huggingface_hub",
    "tokenizers",
    "tqdm",
    "yaml",
    "av",
    "onnxruntime",
]

if gpu:
    hidden += ["nvidia.cublas", "nvidia.cudnn"]
    nvidia = root / ".venv" / "Lib" / "site-packages" / "nvidia"
    for dll in nvidia.glob("*/bin/*.dll"):
        binaries.append((str(dll), str(Path("nvidia") / dll.relative_to(nvidia).parent)))

excludes = [
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtPdf",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "tkinter",
    "pytest",
    "IPython",
]
if not gpu:
    excludes += ["nvidia", "nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"]

a = Analysis(
    [str(root / "src" / "lingualive" / "__main__.py")],
    pathex=[str(root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LinguaLive",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=str(root / "assets" / "lingualive.ico"),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=folder,
)

# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec cho Auto Generate Chart PIU (ban dong goi doc lap Windows .exe).
- Che do --onedir: khoi dong nhanh (~2-3s), khong giai nen 700MB vao %TEMP% moi lan mo.
- Toan bo ma nguon src/*.py duoc bien dich thanh bytecode ben trong file .exe.
- Tuyet doi KHONG dong goi file API key ca nhan (ai_keys.json, gemini_key.json).
"""

import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

block_cipher = None
ROOT = os.path.abspath(SPECPATH)

# 1. Gom thu vien audio/AI (native MP3 decoding qua libsndfile + librosa lazy_loader + SSL certifi)
datas = []
binaries = []
hiddenimports = [
    "scipy.ndimage",
    "scipy.signal",
    "scipy.fft",
    "scipy.special._cdflib",
    "scipy._lib.messagestream",
    "sklearn.utils._typedefs",
    "sklearn.neighbors._typedefs",
    "audioread.ffdec",
    "audioread.rawread",
]

for pkg in ("soundfile", "certifi"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

datas += collect_data_files("librosa")
datas += collect_data_files("lazy_loader")
hiddenimports += collect_submodules("librosa")
hiddenimports += collect_submodules("audioread")

try:
    d, b, h = collect_all("soxr")
    datas += d
    binaries += b
    hiddenimports += h
except Exception:
    pass

# 2. Gom assets/ (config, models, patterns) - LOAI TRU TUYET DOI file API key ca nhan!
EXCLUDED_FILENAMES = {
    "ai_keys.json",
    "gemini_key.json",
    "ai_keys.example.json",
}

for sub in ("config", "models", "patterns"):
    src_dir = os.path.join(ROOT, "assets", sub)
    if not os.path.isdir(src_dir):
        continue
    for dirpath, _, filenames in os.walk(src_dir):
        rel_dir = os.path.relpath(dirpath, ROOT)
        for fn in sorted(filenames):
            if fn.lower() in EXCLUDED_FILENAMES:
                continue
            full_path = os.path.join(dirpath, fn)
            datas.append((full_path, rel_dir))

# 3. Loai bo cac thu vien nang khong dung trong app de giam dung luong goi .exe
EXCLUDES = [
    "matplotlib",
    "PIL",
    "Pillow",
    "cv2",
    "pandas",
    "IPython",
    "jupyter",
    "notebook",
    "ipykernel",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "tornado",
    "sphinx",
    "docutils",
    "pytest",
    "tensorboard",
    "onnx",
    "tkinter.test",
    "test",
]

a = Analysis(
    [os.path.join(ROOT, "app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=1,
    module_collection_mode={
        "librosa": "pyz+py",
    },
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AutoGenerateChartPIU",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AutoGenerateChartPIU",
)

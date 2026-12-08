# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules


datas = collect_data_files("eidory", includes=["db/*.sql", "ui/icons/*.svg", "ui/icons/*.png"])
hiddenimports = []
hiddenimports += collect_submodules("transformers.models.metaclip_2")
helper_binaries = []
overlay_helper = Path("build/helpers/EidoryOverlayHelper")
if overlay_helper.exists():
    helper_binaries.append((str(overlay_helper), "."))

from subprocess import run
ocr_helper = Path("build/helpers/EidoryText")
ocr_source = Path("tools/vision_text/EidoryText.swift")
ocr_helper.parent.mkdir(parents=True, exist_ok=True)
if not ocr_helper.exists() or ocr_helper.stat().st_mtime < ocr_source.stat().st_mtime:
    run(["xcrun", "swiftc", str(ocr_source), "-O", "-o", str(ocr_helper)], check=True)
helper_binaries.append((str(ocr_helper), "."))

a = Analysis(
    ["src/eidory/main.py"],
    pathex=["."],
    binaries=helper_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Eidory",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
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
    upx=True,
    upx_exclude=[],
    name="Eidory",
)
app = BUNDLE(
    coll,
    name="Eidory.app",
    icon="assets/app_icon.icns",
    bundle_identifier="local.eidory",
    info_plist={
        "CFBundleName": "Eidory",
        "CFBundleDisplayName": "Eidory",
        "CFBundleShortVersionString": "0.1.54",
        "CFBundleVersion": "20261208.1",
        "NSHighResolutionCapable": "True",
    },
)

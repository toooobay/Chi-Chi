r"""Build a standalone Chi-Chi app bundle for Windows (.exe) or macOS (.app) and package a shareable zip.

Usage (from application_tamagotchi/):
    Windows: ..\.venv\Scripts\python.exe build_exe.py
    macOS  : ./build_mac.sh   (or: python3 build_exe.py)
"""

from __future__ import annotations

import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"


def _make_ico(logo_png: Path, ico_path: Path) -> None:
    """Create a crisp nearest-neighbor multi-size Windows .ico from assets/splash/logo.png."""
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(logo_png).convert("RGBA")
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    base = im.resize((256, 256), Image.Resampling.NEAREST)
    base.save(ico_path, format="ICO", sizes=sizes)


def _make_icns(logo_png: Path, icns_path: Path) -> Path:
    """Create a crisp nearest-neighbor macOS .icns icon using Apple's iconutil."""
    icns_path.parent.mkdir(parents=True, exist_ok=True)
    iconset = BUILD_DIR / "Chi-Chi.iconset"
    if iconset.exists():
        shutil.rmtree(iconset)
    iconset.mkdir(parents=True, exist_ok=True)

    im = Image.open(logo_png).convert("RGBA")
    entries = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]
    for fname, px in entries:
        im.resize((px, px), Image.Resampling.NEAREST).save(iconset / fname)

    res = subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)])
    if res.returncode == 0 and icns_path.exists():
        return icns_path
    # Fallback to PNG if iconutil is unavailable
    return logo_png


def _find_whisper_base_dir() -> Path:
    """Locate bundled models/whisper-base or cached Hugging Face faster-whisper-base snapshot."""
    local = ROOT / "models" / "whisper-base"
    if local.is_dir() and (local / "model.bin").exists():
        return local

    hub_base = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Systran--faster-whisper-base"
        / "snapshots"
    )
    if hub_base.is_dir():
        for snap in sorted(hub_base.iterdir(), reverse=True):
            if snap.is_dir() and (snap / "model.bin").exists():
                return snap

    # Auto-download faster-whisper-base once if not yet cached
    print("Downloading faster-whisper 'base' model for offline bundling ...")
    from faster_whisper import WhisperModel

    WhisperModel("base", device="cpu", compute_type="int8")
    if hub_base.is_dir():
        for snap in sorted(hub_base.iterdir(), reverse=True):
            if snap.is_dir() and (snap / "model.bin").exists():
                return snap

    raise FileNotFoundError(
        "Could not locate faster-whisper-base model. "
        "Place model files in application_tamagotchi/models/whisper-base/."
    )


def _find_emotion_model() -> tuple[Path, Path]:
    for cand in (
        ROOT / "models" / "emotion_int8.onnx",
        ROOT.parent / "application" / "models" / "emotion_int8.onnx",
    ):
        if cand.exists():
            meta = cand.parent / "emotion_meta.json"
            if not meta.exists():
                meta = ROOT / "models" / "emotion_meta.json"
            return cand, meta
    raise FileNotFoundError("emotion_int8.onnx not found in models/.")


def _patch_macos_plist(app_bundle: Path) -> None:
    """Inject NSMicrophoneUsageDescription and Retina HiDPI keys into Chi-Chi.app/Contents/Info.plist."""
    plist_path = app_bundle / "Contents" / "Info.plist"
    if not plist_path.exists():
        return
    with plist_path.open("rb") as fh:
        data = plistlib.load(fh)
    data["NSMicrophoneUsageDescription"] = (
        "Chi-Chi listens to your microphone locally on your Mac to estimate vocal emotion "
        "and display live speech captions. No audio leaves your device."
    )
    data["NSHighResolutionCapable"] = True
    data["CFBundleDisplayName"] = "Chi-Chi"
    data["CFBundleShortVersionString"] = "1.0.0"
    with plist_path.open("wb") as fh:
        plistlib.dump(data, fh)


def main() -> int:
    is_mac = sys.platform == "darwin"
    emotion_onnx, emotion_meta = _find_emotion_model()
    whisper_dir = _find_whisper_base_dir()
    logo_png = ROOT / "assets" / "splash" / "logo.png"

    if is_mac:
        icon_path = _make_icns(logo_png, BUILD_DIR / "Chi-Chi.icns")
    else:
        icon_path = BUILD_DIR / "Chi-Chi.ico"
        _make_ico(logo_png, icon_path)

    sep = ";" if os.name == "nt" else ":"

    # Exclude unrelated training/web packages installed in shared venvs to keep the bundle lean
    excludes = [
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "scipy",
        "pandas",
        "sklearn",
        "scikit-learn",
        "lightgbm",
        "matplotlib",
        "opensmile",
        "audinterface",
        "audformat",
        "audobject",
        "pyarrow",
        "fastapi",
        "uvicorn",
        "starlette",
        "pytest",
        "PIL",
        "silero_vad",
        "jiwer",
        "onnx",
        "onnxscript",
        "sympy",
        "networkx",
        "tkinter",
        "IPython",
        "jupyter",
    ]

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onedir",
        "--windowed",
        "--clean",
        "--noconfirm",
        "--name",
        "Chi-Chi",
        "--icon",
        str(icon_path),
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR / "work"),
        "--specpath",
        str(BUILD_DIR),
        # Bundle visual assets, Pixelify Sans font, ONNX emotion model, and offline Whisper base
        "--add-data",
        f"{ROOT / 'assets'}{sep}assets",
        "--add-data",
        f"{emotion_onnx}{sep}models",
        "--add-data",
        f"{emotion_meta}{sep}models",
        "--add-data",
        f"{whisper_dir}{sep}models/whisper-base",
        "--add-data",
        f"{ROOT / 'config.json'}{sep}.",
        # Collect required native libraries and package data
        "--collect-all",
        "_sounddevice_data",
        "--collect-binaries",
        "onnxruntime",
        "--collect-data",
        "onnxruntime",
        "--collect-binaries",
        "ctranslate2",
        "--collect-data",
        "ctranslate2",
        "--collect-data",
        "faster_whisper",
        "--collect-binaries",
        "tokenizers",
        "--collect-binaries",
        "av",
        "--hidden-import",
        "sounddevice",
        "--hidden-import",
        "onnxruntime",
        "--hidden-import",
        "faster_whisper",
    ]
    if is_mac:
        cmd.extend(["--osx-bundle-identifier", "com.chichi.emotionpet"])
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "main.py"))

    print("Running PyInstaller ...")
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        return res.returncode

    if is_mac:
        app_bundle = DIST_DIR / "Chi-Chi.app"
        _patch_macos_plist(app_bundle)

        # Ad-hoc sign so Apple Silicon macOS launches Chi-Chi.app cleanly
        print("Ad-hoc signing Chi-Chi.app ...")
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app_bundle)], check=False)

        zip_path = DIST_DIR / "Chi-Chi-macOS.zip"
        if zip_path.exists():
            zip_path.unlink()
        print(f"Creating {zip_path} ...")
        # Use macOS ditto so symlinks and executable permissions inside .app are preserved
        subprocess.run(
            ["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app_bundle), str(zip_path)],
            check=True,
        )
        zip_mb = zip_path.stat().st_size / 1e6
        print("\nmacOS build complete!")
        print(f"  App bundle: {app_bundle}")
        print(f"  Share zip : {zip_path} ({zip_mb:.1f} MB)")
        print("  Run now   : open dist/Chi-Chi.app")
        return 0

    # Windows packaging
    app_dist = DIST_DIR / "Chi-Chi"
    zip_path = DIST_DIR / "Chi-Chi-Windows.zip"
    shutil.copy2(ROOT / "config.json", app_dist / "config.json")
    (app_dist / "HOW_TO_RUN.txt").write_text(
        "Chi-Chi Tamagotchi Emotion Pet\n"
        "==============================\n\n"
        "1. Double-click Chi-Chi.exe to start (keep it inside this folder alongside _internal/).\n"
        "2. Click the center microphone button (or press M / Space) to start live emotion & speech detection.\n"
        "3. Hover over Chi-Chi to reveal the Setting (gear) and Resize buttons on the bottom-right.\n"
        "   - Click the gear button to pick your microphone.\n"
        "   - Drag or click the resize button to scale Chi-Chi.\n"
        "4. Drag anywhere on Chi-Chi's shell to move it across monitors.\n"
        "5. Click the red button on the bottom-right of the shell to close cleanly.\n",
        encoding="utf-8",
    )

    if zip_path.exists():
        zip_path.unlink()
    print(f"Creating {zip_path} ...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(app_dist.rglob("*")):
            if file_path.is_file():
                arcname = Path("Chi-Chi") / file_path.relative_to(app_dist)
                zf.write(file_path, arcname.as_posix())

    dir_mb = sum(p.stat().st_size for p in app_dist.rglob("*") if p.is_file()) / 1e6
    zip_mb = zip_path.stat().st_size / 1e6
    print("\nWindows build complete!")
    print(f"  Executable : {app_dist / 'Chi-Chi.exe'}")
    print(f"  Folder size: {dir_mb:.1f} MB")
    print(f"  Share zip  : {zip_path} ({zip_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

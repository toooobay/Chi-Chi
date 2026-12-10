"""Entry point for the Chi-Chi Tamagotchi Emotion Pet desktop application."""

from __future__ import annotations

import argparse
import ctypes
import logging
from pathlib import Path
import signal
import sys
from typing import Optional, Sequence

from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import QApplication

from chichi.asset_loader import AssetLoader
from chichi.config import AppConfig
from chichi.predictor import EmotionPredictor, MockEmotionPredictor, OnnxEmotionPredictor
from chichi.splash import SplashScreenWindow
from chichi.state_machine import PetStateMachine
from chichi.transcriber import RealtimeTranscriber
from chichi.window import TamagotchiWindow


def get_resource_root() -> Path:
    """Directory holding bundled read-only assets/ and models/ (supports PyInstaller builds)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def get_app_dir() -> Path:
    """Writable directory for config.json (Application Support on macOS .app, exe dir on Windows)."""
    if getattr(sys, "frozen", False):
        if sys.platform == "darwin":
            app_support = Path.home() / "Library" / "Application Support" / "Chi-Chi"
            app_support.mkdir(parents=True, exist_ok=True)
            return app_support
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    elif verbose:
        try:
            handlers.append(logging.FileHandler(get_app_dir() / "chichi.log", encoding="utf-8"))
        except Exception:
            pass
    if not handlers:
        handlers.append(logging.NullHandler())
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def _configure_windows_app_id() -> None:
    """Assign an explicit Windows AppUserModelID so the taskbar uses logo.png instead of Python's icon."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "ChiChi.TamagotchiEmotionPet.1"
        )
    except Exception:
        pass


def _resolve_model_paths(root: Path, config: AppConfig) -> tuple[Optional[Path], Optional[Path]]:
    """Locate emotion_int8.onnx and emotion_meta.json inside frozen bundle, app dir, or sibling folders."""
    app_dir = get_app_dir()
    raw_model = Path(config.model_path)
    model_candidates = (
        [raw_model]
        if raw_model.is_absolute()
        else [
            app_dir / raw_model,
            root / raw_model,
            app_dir / "models" / raw_model.name,
            root / "models" / raw_model.name,
            root.parent / "application" / "models" / raw_model.name,
            root.parent / "models" / raw_model.name,
        ]
    )
    resolved_model = next((p for p in model_candidates if p.exists()), None)
    if resolved_model is None:
        return None, None

    raw_meta = Path(config.model_meta_path)
    meta_candidates = (
        [raw_meta]
        if raw_meta.is_absolute()
        else [
            resolved_model.parent / raw_meta.name,
            app_dir / raw_meta,
            root / raw_meta,
            root.parent / "application" / "models" / raw_meta.name,
        ]
    )
    resolved_meta = next((p for p in meta_candidates if p.exists()), None)
    return resolved_model, resolved_meta


def build_default_predictor(
    root: Path,
    config: AppConfig,
    force_mock: bool = False,
) -> EmotionPredictor:
    """Create OnnxEmotionPredictor when available, falling back cleanly to MockEmotionPredictor."""
    log = logging.getLogger(__name__)
    if not force_mock and config.use_onnx_model:
        model_path, meta_path = _resolve_model_paths(root, config)
        if model_path is not None:
            try:
                return OnnxEmotionPredictor(
                    model_path=model_path,
                    meta_path=meta_path,
                    sample_rate=config.sample_rate,
                    chunk_duration_seconds=config.chunk_duration_seconds,
                    window_seconds=config.emotion_window_seconds,
                    min_speech_seconds=config.min_speech_seconds,
                    speech_rms_threshold=config.speech_rms_threshold,
                    ema_alpha=config.ema_alpha,
                    mood_hold_seconds=config.mood_hold_seconds,
                    happy_excited_threshold=config.happy_excited_threshold,
                    loudness_calibration_seconds=config.loudness_calibration_seconds,
                    onnx_threads=config.onnx_threads,
                    allow_synthetic_fallback=False,
                )
            except Exception as exc:
                log.warning(
                    "Failed to initialize ONNX emotion model (%s); falling back to MockEmotionPredictor.",
                    exc,
                )
        else:
            log.warning(
                "ONNX model %r not found; falling back to MockEmotionPredictor.",
                config.model_path,
            )

    return MockEmotionPredictor(
        sample_rate=config.sample_rate,
        chunk_duration_seconds=config.chunk_duration_seconds,
        dev_mode=config.dev_mode,
        auto_trigger_seconds=config.mock_auto_trigger_seconds,
        speech_rms_threshold=config.speech_rms_threshold,
    )


def _resolve_whisper_model(root: Path, config: AppConfig) -> str:
    """Use a bundled offline Whisper model folder when present, else pass the model size/path."""
    app_dir = get_app_dir()
    name = config.asr_model
    raw_path = Path(name)
    if raw_path.is_dir() and (raw_path / "model.bin").exists():
        return str(raw_path)
    for base_dir in (app_dir, root):
        for candidate in (
            base_dir / "models" / f"whisper-{name}",
            base_dir / "models" / name,
        ):
            if candidate.is_dir() and (candidate / "model.bin").exists():
                return str(candidate)
    return name


def build_default_transcriber(
    config: AppConfig,
    root: Optional[Path] = None,
) -> Optional[RealtimeTranscriber]:
    """Build background faster-whisper streaming transcriber when enabled in config."""
    if not config.enable_transcription:
        return None
    resource_root = root or get_resource_root()
    resolved_asr = _resolve_whisper_model(resource_root, config)
    return RealtimeTranscriber(
        model_name=resolved_asr,
        language=config.asr_language,
        compute_type=config.asr_compute_type,
        cpu_threads=config.asr_threads,
        sample_rate=config.sample_rate,
        speech_rms_threshold=config.speech_rms_threshold,
    )


def create_app_window(
    project_root: Optional[Path] = None,
    predictor: Optional[EmotionPredictor] = None,
    config_override: Optional[AppConfig] = None,
    force_mock: bool = False,
    transcriber: Optional[RealtimeTranscriber] = None,
) -> TamagotchiWindow:
    """Assemble configuration, assets, EmotionPredictor, RealtimeTranscriber, and main window."""
    root = project_root or get_resource_root()
    config = config_override or AppConfig.load(root / "config.json")

    assets = AssetLoader(
        assets_dir=root / "assets",
        scale=config.window_scale,
    ).load_all()

    active_predictor = predictor or build_default_predictor(root, config, force_mock=force_mock)
    if predictor is None and config.input_device:
        active_predictor.set_input_device(config.input_device)

    active_transcriber = (
        transcriber
        if transcriber is not None
        else (build_default_transcriber(config, root=root) if predictor is None else None)
    )

    state_machine = PetStateMachine(
        config=config,
        predictor=active_predictor,
        transcriber=active_transcriber,
    )
    window = TamagotchiWindow(
        config=config,
        assets=assets,
        state_machine=state_machine,
    )
    # Attach references so state_machine and asset bundle aren't garbage-collected independently
    window._retained_state_machine = state_machine  # type: ignore[attr-defined]
    window._retained_predictor = active_predictor  # type: ignore[attr-defined]
    window._retained_transcriber = active_transcriber  # type: ignore[attr-defined]
    window._retained_assets = assets  # type: ignore[attr-defined]
    return window


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chi-Chi Tamagotchi Emotion Pet")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to a custom config.json file.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Override window_scale from config.json (e.g., 1.0, 1.5, 2.0).",
    )
    parser.add_argument(
        "--no-splash",
        action="store_true",
        help="Skip the startup hatching splash animation.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to an ONNX emotion model (overrides model_path in config.json).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use MockEmotionPredictor instead of the ONNX emotion model.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Verify assets, ONNX emotion model, offline Whisper ASR, and audio stack, then exit.",
    )
    return parser.parse_args(argv)


def _run_self_check(window: TamagotchiWindow) -> int:
    """Automated verification mode for packaged Chi-Chi.exe builds."""
    import numpy as np
    from chichi.predictor import list_input_microphones

    report_lines: list[str] = []
    assets = window._retained_assets  # type: ignore[attr-defined]
    predictor = window._retained_predictor  # type: ignore[attr-defined]
    transcriber = getattr(window, "_retained_transcriber", None)

    assert assets.shell_animation.frame_count >= 6, "shell GIF did not decode"
    assert assets.pixel_font_family == "Pixelify Sans", f"font={assets.pixel_font_family}"
    assert isinstance(predictor, OnnxEmotionPredictor), f"predictor={type(predictor).__name__}"

    t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
    sample = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    mood = predictor.predict_from_audio(sample, 16000)
    report_lines.append(f"ONNX OK: mood={mood} latency={predictor.last_latency_ms:.1f}ms")

    assert transcriber is not None, "transcriber is None"
    loaded = transcriber._ensure_model_loaded()
    assert loaded, f"Whisper failed to load: {transcriber.model_name}"
    report_lines.append(f"WHISPER OK: model={transcriber.model_name}")

    mics = list_input_microphones()
    report_lines.append(f"AUDIO OK: devices={len(mics)}")
    report_lines.append(f"UI OK: font={assets.pixel_font_family} shell_frames={assets.shell_animation.frame_count}")

    out_file = get_app_dir() / "self_check_result.txt"
    out_file.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    window.request_clean_exit()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)
    _configure_windows_app_id()

    # Ensure crisp HiDPI scaling behavior across Windows & macOS Retina displays
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    app.setApplicationName("Chi-Chi Emotion Pet")
    app.setQuitOnLastWindowClosed(True)

    root = get_resource_root()
    app_dir = get_app_dir()
    if args.config is not None:
        config_path = args.config
    else:
        config_path = app_dir / "config.json"
        if not config_path.exists() and (root / "config.json").exists():
            try:
                config_path.write_text((root / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            except Exception:
                config_path = root / "config.json"
    config = AppConfig.load(config_path)
    if args.scale is not None:
        config.window_scale = max(0.25, args.scale)
    if args.model is not None:
        config.model_path = str(args.model)

    window = create_app_window(
        project_root=root,
        config_override=config,
        force_mock=args.mock,
    )
    if args.self_check:
        return _run_self_check(window)
    retained_transcriber = getattr(window, "_retained_transcriber", None)
    if retained_transcriber is not None:
        retained_transcriber.warmup_async()
    assets = window._retained_assets  # type: ignore[attr-defined]
    if not assets.app_icon.isNull():
        app.setWindowIcon(assets.app_icon)

    splash: Optional[SplashScreenWindow] = None
    if config.show_splash and not args.no_splash and assets.splash_animation is not None:
        splash = SplashScreenWindow(
            animation=assets.splash_animation,
            app_icon=assets.app_icon,
            scale=config.window_scale,
            fade_out_ms=max(120, config.transition_duration_ms),
        )

        def _handoff_to_pet() -> None:
            # Show main window BEFORE closing splash so quitOnLastWindowClosed never fires early
            window.show_with_fade_in(duration_ms=max(120, config.transition_duration_ms))
            window.activateWindow()
            if splash is not None:
                splash.close()

        splash.finished.connect(_handoff_to_pet)
        splash.start()
    else:
        window.show()

    if config.dev_mode:
        logging.getLogger(__name__).info(
            "Dev/Test Mode ACTIVE: focus Chi-Chi and press keys 1-7 to test states, "
            "or M/Space (or click the center button) to toggle microphone listening."
        )

    def _handle_sigint(*_: object) -> None:
        if splash is not None and splash.isVisible():
            splash.stop()
            splash.close()
        window.request_clean_exit()

    # Allow clean Ctrl+C termination from terminal
    sigint_timer = QTimer()
    sigint_timer.start(250)
    sigint_timer.timeout.connect(lambda: None)
    signal.signal(signal.SIGINT, _handle_sigint)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

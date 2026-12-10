"""Configuration loading and validation for Chi-Chi."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class AppConfig:
    """Runtime configuration backed by config.json."""

    silence_timeout_seconds: float = 4.0
    transition_duration_ms: int = 200
    window_scale: float = 1.0
    dev_mode: bool = True
    show_splash: bool = True
    # Optional audio/mock tuning parameters (safe defaults if omitted from config.json)
    sample_rate: int = 16000
    chunk_duration_seconds: float = 0.5
    mock_auto_trigger_seconds: float = 6.5
    speech_rms_threshold: float = 0.015
    # Real-time ONNX speech emotion model parameters
    use_onnx_model: bool = True
    model_path: str = "models/emotion_int8.onnx"
    model_meta_path: str = "models/emotion_meta.json"
    emotion_window_seconds: float = 3.0
    min_speech_seconds: float = 0.45
    ema_alpha: float = 0.35
    mood_hold_seconds: float = 1.0
    happy_excited_threshold: float = 0.6
    loudness_calibration_seconds: float = 30.0
    onnx_threads: int = 2
    # Real-time Speech Transcription (faster-whisper) parameters
    enable_transcription: bool = True
    asr_model: str = "base"
    asr_language: str = "en"
    asr_compute_type: str = "int8"
    asr_threads: int = 4
    transcript_hold_seconds: float = 4.5
    # Selected microphone name (None = System Default)
    input_device: Optional[str] = None
    _config_path: Optional[Path] = field(default=None, repr=False, compare=False)

    def save_input_device(self, device_name: Optional[str]) -> None:
        """Update selected input microphone and persist to config.json if loaded from disk."""
        cleaned = device_name.strip() if isinstance(device_name, str) else None
        if not cleaned or cleaned.lower() == "system default":
            cleaned = None
        self.input_device = cleaned

        if self._config_path is None:
            return
        try:
            raw: Dict[str, Any] = {}
            if self._config_path.exists():
                raw = json.loads(self._config_path.read_text(encoding="utf-8"))
            if cleaned is None:
                raw.pop("input_device", None)
            else:
                raw["input_device"] = cleaned
            self._config_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not persist input_device to %s: %s", self._config_path, exc)

    @classmethod
    def load(cls, config_path: Path) -> "AppConfig":
        """Load configuration from JSON file, falling back gracefully to defaults."""
        if not config_path.exists():
            logger.warning("Config file %s not found; using default configuration.", config_path)
            return cls()

        try:
            raw: Dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.error("Failed to parse %s (%s); using default configuration.", config_path, exc)
            return cls()

        def _float(key: str, default: float, minimum: float) -> float:
            try:
                return max(minimum, float(raw.get(key, default)))
            except (TypeError, ValueError):
                return default

        def _int(key: str, default: int, minimum: int) -> int:
            try:
                return max(minimum, int(raw.get(key, default)))
            except (TypeError, ValueError):
                return default

        silence_timeout = _float("silence_timeout_seconds", 4.0, 0.2)
        default_auto_trigger = max(silence_timeout + 2.5, 5.0)

        raw_device = raw.get("input_device")
        input_device = (
            raw_device.strip()
            if isinstance(raw_device, str) and raw_device.strip()
            else (str(raw_device) if isinstance(raw_device, int) else None)
        )

        return cls(
            silence_timeout_seconds=silence_timeout,
            transition_duration_ms=_int("transition_duration_ms", 200, 0),
            window_scale=_float("window_scale", 1.0, 0.25),
            dev_mode=bool(raw.get("dev_mode", True)),
            show_splash=bool(raw.get("show_splash", True)),
            sample_rate=_int("sample_rate", 16000, 8000),
            chunk_duration_seconds=_float("chunk_duration_seconds", 0.5, 0.1),
            mock_auto_trigger_seconds=_float("mock_auto_trigger_seconds", default_auto_trigger, 0.0),
            speech_rms_threshold=_float("speech_rms_threshold", 0.015, 0.001),
            use_onnx_model=bool(raw.get("use_onnx_model", True)),
            model_path=str(raw.get("model_path", "models/emotion_int8.onnx")),
            model_meta_path=str(raw.get("model_meta_path", "models/emotion_meta.json")),
            emotion_window_seconds=_float("emotion_window_seconds", 3.0, 1.0),
            min_speech_seconds=_float("min_speech_seconds", 0.45, 0.1),
            ema_alpha=min(1.0, _float("ema_alpha", 0.35, 0.05)),
            mood_hold_seconds=_float("mood_hold_seconds", 1.0, 0.0),
            happy_excited_threshold=min(1.0, _float("happy_excited_threshold", 0.6, 0.1)),
            loudness_calibration_seconds=_float("loudness_calibration_seconds", 30.0, 1.0),
            onnx_threads=_int("onnx_threads", 2, 1),
            enable_transcription=bool(raw.get("enable_transcription", True)),
            asr_model=str(raw.get("asr_model", "base")).strip() or "base",
            asr_language=str(raw.get("asr_language", "en")).strip() or "en",
            asr_compute_type=str(raw.get("asr_compute_type", "int8")).strip() or "int8",
            asr_threads=_int("asr_threads", 4, 1),
            transcript_hold_seconds=_float("transcript_hold_seconds", 4.5, 1.0),
            input_device=input_device,
            _config_path=config_path,
        )

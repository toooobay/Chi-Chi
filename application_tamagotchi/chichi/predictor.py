"""Decoupled EmotionPredictor interface, background QThread audio capture, ONNX and Mock predictors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import queue
import random
import threading
import time
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt6.QtCore import QThread

from chichi.constants import (
    DETECTED_EMOTIONS,
    STATE_CALM,
    STATE_CONFIDENT,
    STATE_EXCITED,
    STATE_IDLE,
    STATE_LOW_ENERGY,
    STATE_NERVOUS,
    STATE_TENSE,
    VALID_STATES,
)

logger = logging.getLogger(__name__)


class MicrophoneAccessError(RuntimeError):
    """Raised when the microphone cannot be accessed (e.g., OS permission denied)."""


@dataclass(frozen=True)
class MicrophoneOption:
    """Clean, deduplicated input audio device entry for the settings selector."""

    index: Optional[int]
    name: str
    hostapi: str = ""


_MAPPER_DEVICE_NAMES: Tuple[str, ...] = (
    "microsoft sound mapper",
    "primary sound capture driver",
    "default",
    "sysdefault",
)


def _hostapi_priority(api_name: str) -> int:
    low = api_name.lower()
    if "directsound" in low:
        return 0
    if "core audio" in low:
        return 1
    if "wasapi" in low:
        return 2
    if "pipewire" in low or "pulse" in low or "alsa" in low:
        return 3
    if "mme" in low:
        return 4
    return 5


def list_input_microphones() -> List[MicrophoneOption]:
    """
    Return 'System Default' followed by deduplicated physical input microphones.
    Prefers full untruncated device names (DirectSound / WASAPI / CoreAudio) over 31-char MME truncations.
    """
    options: List[MicrophoneOption] = [MicrophoneOption(index=None, name="System Default", hostapi="")]
    try:
        import sounddevice as sd

        raw_devices = list(sd.query_devices())
        raw_apis = list(sd.query_hostapis())
    except Exception as exc:
        logger.warning("Could not query input microphones: %s", exc)
        return options

    candidates: List[Tuple[int, int, str, str]] = []
    for idx, dev in enumerate(raw_devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        name = str(dev.get("name", "")).strip()
        if not name:
            continue
        low_name = name.lower()
        if any(low_name == m or low_name.startswith(m + " -") for m in _MAPPER_DEVICE_NAMES):
            continue
        api_idx = int(dev.get("hostapi", 0))
        api_name = (
            str(raw_apis[api_idx].get("name", ""))
            if 0 <= api_idx < len(raw_apis)
            else ""
        )
        candidates.append((_hostapi_priority(api_name), idx, name, api_name))

    # Sort by preferred host API first so full untruncated names win deduplication over MME 31-char names
    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen: List[MicrophoneOption] = []
    for _prio, idx, name, api_name in candidates:
        low = name.lower()
        # Skip if exact name or MME 31-char prefix of an already added full device name exists
        duplicate = False
        for existing in chosen:
            ex_low = existing.name.lower()
            if low == ex_low or (len(low) >= 28 and ex_low.startswith(low)):
                duplicate = True
                break
        if not duplicate:
            chosen.append(MicrophoneOption(index=idx, name=name, hostapi=api_name))

    options.extend(chosen)
    return options


def resolve_input_device(device_spec: Optional[str | int]) -> Optional[int]:
    """Resolve a stored microphone name (or integer index) to a PortAudio device index."""
    if device_spec is None:
        return None
    if isinstance(device_spec, int):
        return device_spec
    cleaned = str(device_spec).strip()
    if not cleaned or cleaned.lower() == "system default":
        return None
    if cleaned.isdigit():
        return int(cleaned)

    low = cleaned.lower()
    mics = list_input_microphones()
    for opt in mics:
        if opt.index is not None and opt.name.lower() == low:
            return opt.index
    for opt in mics:
        if opt.index is not None and (low in opt.name.lower() or opt.name.lower().startswith(low)):
            return opt.index

    logger.warning("Configured microphone %r not found; falling back to System Default.", cleaned)
    return None


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Fast zero-dependency 1D float32 resampler for microphones that don't support 16 kHz natively."""
    if orig_sr == target_sr or audio.size == 0:
        return audio
    target_len = max(1, int(round(audio.size * target_sr / orig_sr)))
    if target_len == audio.size:
        return audio
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _is_permission_error(exc: BaseException) -> bool:
    """Heuristic check for macOS/Windows microphone permission denial errors."""
    if isinstance(exc, PermissionError):
        return True
    msg = str(exc).lower()
    permission_keywords = (
        "permission",
        "access denied",
        "not permitted",
        "not authorized",
        "privacy",
        "denied",
    )
    return any(keyword in msg for keyword in permission_keywords)


class AudioCaptureThread(QThread):
    """Dedicated background QThread capturing audio chunks and running EmotionPredictor inference."""

    def __init__(
        self,
        predictor: "EmotionPredictor",
        on_emotion_detected: Callable[[str], None],
        sample_rate: int = 16000,
        chunk_duration_seconds: float = 0.5,
        use_synthetic_fallback: bool = False,
        existing_stream: Optional[object] = None,
    ) -> None:
        super().__init__()
        self.setObjectName("ChiChiAudioCaptureThread")
        self._predictor = predictor
        self._on_emotion_detected = on_emotion_detected
        self._sample_rate = sample_rate
        self._chunk_frames = max(256, int(sample_rate * chunk_duration_seconds))
        self._chunk_duration = chunk_duration_seconds
        self._use_synthetic_fallback = use_synthetic_fallback
        self._existing_stream = existing_stream
        self._stop_event = threading.Event()
        # Bounded queue prevents unbounded memory accumulation during long 8+ hour sessions
        self._audio_queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=8)

    def enqueue_audio_chunk(self, chunk: np.ndarray) -> None:
        """Push an audio chunk into the bounded worker queue, dropping oldest if full."""
        if self._stop_event.is_set():
            return
        try:
            self._audio_queue.put_nowait(chunk)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(chunk)
            except queue.Full:
                pass

    def request_stop(self) -> None:
        """Signal the worker loop to exit promptly."""
        self._stop_event.set()
        try:
            self._audio_queue.put_nowait(None)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(None)
            except queue.Full:
                pass

    def run(self) -> None:
        """Stream audio chunks and invoke predict_from_audio off the main UI thread."""
        stream = self._existing_stream
        try:
            if stream is not None:
                stream.start()
                while not self._stop_event.is_set():
                    try:
                        chunk = self._audio_queue.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    if chunk is None or self._stop_event.is_set():
                        break
                    # Coalesce any queued chunks into the predictor's buffer so inference runs
                    # only on the latest audio window (eliminating latency buildup under CPU load).
                    stop_seen = False
                    while True:
                        try:
                            newer = self._audio_queue.get_nowait()
                        except queue.Empty:
                            break
                        if newer is None:
                            stop_seen = True
                            break
                        self._predictor.ingest_skipped_chunk(chunk, self._sample_rate)
                        chunk = newer
                    if stop_seen or self._stop_event.is_set():
                        break
                    self._process_chunk(chunk)
            elif self._use_synthetic_fallback:
                silent_chunk = np.zeros(self._chunk_frames, dtype=np.float32)
                while not self._stop_event.is_set():
                    if self._stop_event.wait(timeout=self._chunk_duration):
                        break
                    # Copy slice reference safely without leaking buffers
                    self._process_chunk(silent_chunk)
        except Exception as exc:
            logger.error("Unexpected error in AudioCaptureThread: %s", exc, exc_info=True)
        finally:
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
            # Drain queue so numpy buffers are released immediately
            while not self._audio_queue.empty():
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    break

    def _process_chunk(self, chunk: np.ndarray) -> None:
        try:
            emotion = self._predictor.predict_from_audio(chunk, self._sample_rate)
        except Exception as exc:
            logger.error("EmotionPredictor.predict_from_audio failed: %s", exc, exc_info=True)
            return

        if not emotion:
            return
        if emotion not in VALID_STATES:
            logger.warning("Ignoring unknown emotion key returned by predictor: %r", emotion)
            return
        if emotion != STATE_IDLE and not self._stop_event.is_set():
            self._on_emotion_detected(emotion)


class EmotionPredictor(ABC):
    """
    Abstract base interface for real-time Speech Emotion Recognition (SER).

    To integrate a PyTorch, TensorFlow, ONNX Runtime, or HuggingFace SER model later,
    simply subclass `EmotionPredictor` and implement `predict_from_audio`—no UI or
    threading changes are needed.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration_seconds: float = 0.5,
        allow_synthetic_fallback: bool = False,
        input_device: Optional[str | int] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_duration_seconds = chunk_duration_seconds
        self.allow_synthetic_fallback = allow_synthetic_fallback
        self.input_device: Optional[str | int] = input_device
        self._audio_tap: Optional[Callable[[np.ndarray, int], None]] = None
        self._worker: Optional[AudioCaptureThread] = None
        self._listening = False
        self._lock = threading.Lock()

    def set_input_device(self, input_device: Optional[str | int]) -> None:
        """Set preferred microphone device (name, index, or None for System Default)."""
        self.input_device = input_device

    def set_audio_tap(self, tap: Optional[Callable[[np.ndarray, int], None]]) -> None:
        """Register an optional non-blocking listener receiving every 16 kHz mono chunk (e.g. ASR)."""
        self._audio_tap = tap

    @property
    def is_listening(self) -> bool:
        return self._listening

    def start_listening(self, on_emotion_detected: Callable[[str], None]) -> None:
        """
        Open the microphone stream and begin background emotion inference.

        Raises:
            MicrophoneAccessError: If microphone permission is denied or no audio device is usable.
        """
        with self._lock:
            if self._listening:
                return

            self._on_before_start()
            chunk_frames = max(256, int(self.sample_rate * self.chunk_duration_seconds))

            stream = None
            use_synthetic = False
            worker_ref: list[Optional[AudioCaptureThread]] = [None]

            try:
                import sounddevice as sd

                stream_rate = self.sample_rate
                device_idx = (
                    resolve_input_device(self.input_device)
                    if self.input_device is not None
                    else None
                )
                device_kwargs: Dict[str, object] = (
                    {"device": device_idx} if device_idx is not None else {}
                )

                def _audio_callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
                    worker = worker_ref[0]
                    if worker is not None:
                        mono = np.array(indata[:, 0], dtype=np.float32, copy=True)
                        if stream_rate != self.sample_rate:
                            mono = _resample_linear(mono, stream_rate, self.sample_rate)
                        worker.enqueue_audio_chunk(mono)
                        tap = self._audio_tap
                        if tap is not None:
                            try:
                                tap(mono, self.sample_rate)
                            except Exception:
                                pass

                try:
                    stream = sd.InputStream(
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype="float32",
                        blocksize=chunk_frames,
                        callback=_audio_callback,
                        **device_kwargs,
                    )
                except Exception as rate_exc:
                    if _is_permission_error(rate_exc) or not hasattr(sd, "query_devices"):
                        raise
                    dev_info = sd.query_devices(device_idx, "input")
                    native_rate = int(round(float(dev_info["default_samplerate"])))
                    if native_rate <= 0 or native_rate == self.sample_rate:
                        raise
                    stream_rate = native_rate
                    native_frames = max(256, int(stream_rate * self.chunk_duration_seconds))
                    stream = sd.InputStream(
                        samplerate=stream_rate,
                        channels=1,
                        dtype="float32",
                        blocksize=native_frames,
                        callback=_audio_callback,
                        **device_kwargs,
                    )
                    logger.info(
                        "Microphone opened at native %d Hz (resampling live to %d Hz).",
                        stream_rate,
                        self.sample_rate,
                    )
            except Exception as exc:
                if _is_permission_error(exc):
                    logger.error(
                        "Microphone permission denied by OS (%s). Keeping voice input OFF.",
                        exc,
                    )
                    raise MicrophoneAccessError(f"Microphone permission denied: {exc}") from exc

                if self.allow_synthetic_fallback:
                    logger.warning(
                        "Microphone input stream unavailable (%s); falling back to synthetic dev stream.",
                        exc,
                    )
                    use_synthetic = True
                else:
                    logger.error("Failed to open microphone input stream: %s", exc)
                    raise MicrophoneAccessError(f"Microphone unavailable: {exc}") from exc

            worker = AudioCaptureThread(
                predictor=self,
                on_emotion_detected=on_emotion_detected,
                sample_rate=self.sample_rate,
                chunk_duration_seconds=self.chunk_duration_seconds,
                use_synthetic_fallback=use_synthetic,
                existing_stream=stream,
            )
            worker_ref[0] = worker
            self._worker = worker
            self._listening = True
            worker.start()
            logger.info(
                "Started EmotionPredictor background worker (sample_rate=%dHz, synthetic=%s).",
                self.sample_rate,
                use_synthetic,
            )

    def stop_listening(self) -> None:
        """Cleanly stop audio capture and join the background worker thread."""
        with self._lock:
            worker = self._worker
            self._worker = None
            self._listening = False

        if worker is not None:
            worker.request_stop()
            if not worker.wait(2500):
                logger.warning("AudioCaptureThread did not exit within timeout; terminating.")
                worker.terminate()
                worker.wait(500)
            logger.info("Stopped EmotionPredictor background worker.")
        self._on_after_stop()

    def _on_before_start(self) -> None:
        """Optional lifecycle hook called immediately before starting capture."""

    def _on_after_stop(self) -> None:
        """Optional lifecycle hook called immediately after stopping capture."""

    def ingest_skipped_chunk(self, audio_chunk: np.ndarray, sample_rate: int) -> None:
        """Optional hook to preserve sliding-buffer continuity when older queued chunks are coalesced."""

    @abstractmethod
    def predict_from_audio(self, audio_chunk: np.ndarray, sample_rate: int) -> str:
        """
        Run emotion inference on a 1D float32 mono audio chunk.

        Args:
            audio_chunk: 1D numpy float32 array in [-1.0, 1.0].
            sample_rate: Audio sampling rate in Hz (e.g., 16000).

        Returns:
            One of the 7 valid state keys:
            'idle', 'calm', 'confident', 'excited', 'low_energy', 'nervous', or 'tense'.
        """


class MockEmotionPredictor(EmotionPredictor):
    """
    Testable mock implementation of EmotionPredictor.

    - Responds immediately when real microphone speech energy (RMS) exceeds threshold.
    - When `dev_mode` is enabled and `auto_trigger_seconds > 0`, periodically emits
      a simulated random emotion so all animations, cross-fades, and the 4-second
      silence-revert timer can be verified hands-free even during silence.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration_seconds: float = 0.5,
        dev_mode: bool = True,
        auto_trigger_seconds: float = 6.5,
        speech_rms_threshold: float = 0.015,
        emotions: Sequence[str] = DETECTED_EMOTIONS,
        rng_seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            chunk_duration_seconds=chunk_duration_seconds,
            allow_synthetic_fallback=dev_mode,
        )
        self.dev_mode = dev_mode
        self.auto_trigger_seconds = auto_trigger_seconds
        self.speech_rms_threshold = speech_rms_threshold
        self._emotions = tuple(emotions) if emotions else DETECTED_EMOTIONS
        self._rng = random.Random(rng_seed)
        self._last_trigger_monotonic = 0.0
        self._active_utterance_emotion: Optional[str] = None
        self._last_emotion: Optional[str] = None

    def _on_before_start(self) -> None:
        # Fire first simulated trigger ~1.5s after toggling mic ON if silent in dev_mode
        now = time.monotonic()
        if self.dev_mode and self.auto_trigger_seconds > 0:
            self._last_trigger_monotonic = now - max(0.0, self.auto_trigger_seconds - 1.5)
        else:
            self._last_trigger_monotonic = now
        self._active_utterance_emotion = None

    def _pick_next_emotion(self) -> str:
        candidates = [e for e in self._emotions if e != self._last_emotion] or list(self._emotions)
        chosen = self._rng.choice(candidates)
        self._last_emotion = chosen
        return chosen

    def predict_from_audio(self, audio_chunk: np.ndarray, sample_rate: int) -> str:
        if audio_chunk.size == 0:
            return STATE_IDLE

        # Compute RMS vocal energy without allocating extra temporaries
        rms = float(np.sqrt(np.mean(np.square(audio_chunk, dtype=np.float32))))
        now = time.monotonic()

        if rms >= self.speech_rms_threshold:
            # User is actively speaking into the mic: hold stable emotion for this utterance
            if self._active_utterance_emotion is None:
                self._active_utterance_emotion = self._pick_next_emotion()
            self._last_trigger_monotonic = now
            return self._active_utterance_emotion

        # Silence chunk: reset utterance lock so next speech burst picks a fresh emotion
        self._active_utterance_emotion = None

        if self.dev_mode and self.auto_trigger_seconds > 0:
            if (now - self._last_trigger_monotonic) >= self.auto_trigger_seconds:
                self._last_trigger_monotonic = now
                simulated = self._pick_next_emotion()
                logger.debug("MockEmotionPredictor dev auto-trigger -> %s", simulated)
                return simulated

        return STATE_IDLE


DEFAULT_EMOTION_LABELS: Tuple[str, ...] = (
    "anger",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
)


class OnnxEmotionPredictor(EmotionPredictor):
    """
    Low-latency real-time Speech Emotion Recognition predictor backed by `emotion_int8.onnx`
    (quantized WavLM Base+ encoder + 6-class emotion head).

    Latency design:
    - Pre-loads and pre-warms ONNX Runtime CPU session at startup (zero first-utterance JIT lag).
    - Pre-allocated 3.0 s sliding float32 ring buffer updated every 0.5 s hop with zero reallocations.
    - Fast RMS speech gate (<0.05 ms) skips ONNX inference during silence and resets smoothing after
      1.5 s of silence so speech onset reacts immediately (~0.5 s hop + ~0.07-0.13 s ONNX inference).
    - Maps smoothed 6-class probabilities + running speaker loudness baseline to Chi-Chi's states.
    """

    def __init__(
        self,
        model_path: Path | str,
        meta_path: Optional[Path | str] = None,
        sample_rate: int = 16000,
        chunk_duration_seconds: float = 0.5,
        window_seconds: float = 3.0,
        min_speech_seconds: float = 0.45,
        speech_rms_threshold: float = 0.015,
        ema_alpha: float = 0.35,
        mood_hold_seconds: float = 1.0,
        happy_excited_threshold: float = 0.6,
        loudness_calibration_seconds: float = 30.0,
        onnx_threads: int = 2,
        silence_reset_seconds: float = 1.5,
        allow_synthetic_fallback: bool = False,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX emotion model not found: {self.model_path}")

        labels: Tuple[str, ...] = DEFAULT_EMOTION_LABELS
        meta_sr = sample_rate
        if meta_path is not None and Path(meta_path).exists():
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            if "labels" in meta:
                labels = tuple(str(x) for x in meta["labels"])
            if "sample_rate" in meta:
                meta_sr = int(meta["sample_rate"])

        expected = set(DEFAULT_EMOTION_LABELS)
        if set(labels) != expected or len(labels) != len(DEFAULT_EMOTION_LABELS):
            raise ValueError(f"Unsupported emotion label set {labels}; expected {DEFAULT_EMOTION_LABELS}")

        super().__init__(
            sample_rate=meta_sr,
            chunk_duration_seconds=chunk_duration_seconds,
            allow_synthetic_fallback=allow_synthetic_fallback,
        )
        self.labels: Tuple[str, ...] = labels
        self.window_seconds = max(1.0, float(window_seconds))
        self.min_speech_seconds = max(0.1, float(min_speech_seconds))
        self.speech_rms_threshold = float(speech_rms_threshold)
        self.ema_alpha = min(1.0, max(0.05, float(ema_alpha)))
        self.mood_hold_seconds = max(0.0, float(mood_hold_seconds))
        self.happy_excited_threshold = float(happy_excited_threshold)
        self.loudness_calibration_seconds = max(1.0, float(loudness_calibration_seconds))
        self.silence_reset_seconds = max(0.5, float(silence_reset_seconds))

        self._window_samples = int(round(self.window_seconds * self.sample_rate))
        self._min_infer_samples = min(self._window_samples, self.sample_rate)  # >= 1.0 s context for WavLM convs
        self._min_speech_samples = int(round(self.min_speech_seconds * self.sample_rate))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(onnx_threads))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name: str = self._session.get_inputs()[0].name

        # Pre-allocated sliding buffer & state trackers
        self._ring = np.zeros(self._window_samples, dtype=np.float32)
        self._filled_samples: int = 0
        self._speech_history: Deque[Tuple[int, bool]] = deque()
        self._history_total_samples: int = 0
        self._history_speech_samples: int = 0
        self._consecutive_silence_s: float = 0.0

        self._smoothed_probs: Optional[np.ndarray] = None
        self._shown_mood: str = STATE_IDLE
        self._candidate_mood: Optional[str] = None
        self._candidate_since: float = 0.0
        self._speech_elapsed_s: float = 0.0
        self._loudness_samples_db: list[float] = []
        self._loudness_baseline_db: Optional[float] = None

        # Telemetry exposed for diagnostics and tests
        self.last_probabilities: Optional[Dict[str, float]] = None
        self.last_latency_ms: float = 0.0
        self.inference_count: int = 0

        # Warm up ONNX arena allocator once at load time so first live chunk has minimal latency
        t0 = time.perf_counter()
        self._session.run(
            None,
            {self._input_name: np.zeros((1, self._min_infer_samples), dtype=np.float32)},
        )
        warmup_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "OnnxEmotionPredictor ready (%s, %d Hz, window=%.1fs, warmup=%.1f ms).",
            self.model_path.name,
            self.sample_rate,
            self.window_seconds,
            warmup_ms,
        )

    def reset_state(self) -> None:
        """Reset sliding audio window, EMA smoothing, and speaker loudness baseline."""
        self._ring.fill(0.0)
        self._filled_samples = 0
        self._speech_history.clear()
        self._history_total_samples = 0
        self._history_speech_samples = 0
        self._consecutive_silence_s = 0.0
        self._smoothed_probs = None
        self._shown_mood = STATE_IDLE
        self._candidate_mood = None
        self._candidate_since = 0.0
        self._speech_elapsed_s = 0.0
        self._loudness_samples_db.clear()
        self._loudness_baseline_db = None

    def _on_before_start(self) -> None:
        self.reset_state()

    def _append_to_window(self, chunk: np.ndarray, is_speech: bool) -> None:
        n = int(chunk.size)
        if n <= 0:
            return
        if n >= self._window_samples:
            self._ring[:] = chunk[-self._window_samples :]
            self._filled_samples = self._window_samples
        else:
            # Fast in-place C memmove keeps self._ring contiguous for zero-copy ONNX slicing
            self._ring[:-n] = self._ring[n:]
            self._ring[-n:] = chunk
            self._filled_samples = min(self._window_samples, self._filled_samples + n)

        self._speech_history.append((n, is_speech))
        self._history_total_samples += n
        if is_speech:
            self._history_speech_samples += n
        while self._history_total_samples > self._window_samples and self._speech_history:
            old_n, old_speech = self._speech_history.popleft()
            self._history_total_samples -= old_n
            if old_speech:
                self._history_speech_samples -= old_n

    def ingest_skipped_chunk(self, audio_chunk: np.ndarray, sample_rate: int) -> None:
        """Keep the 3 s sliding audio context contiguous when AudioCaptureThread coalesces bursts."""
        if audio_chunk.size == 0:
            return
        chunk = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        if sample_rate != self.sample_rate:
            chunk = _resample_linear(chunk, sample_rate, self.sample_rate)
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float32))))
        self._append_to_window(chunk, rms >= self.speech_rms_threshold)

    def _map_probs_to_mood(self, probs: np.ndarray, loudness_db: float) -> str:
        top_idx = int(np.argmax(probs))
        top_label = self.labels[top_idx]
        top_prob = float(probs[top_idx])

        if top_label == "fear":
            return STATE_NERVOUS
        if top_label in ("anger", "disgust"):
            return STATE_TENSE
        if top_label == "happy":
            return STATE_EXCITED if top_prob >= self.happy_excited_threshold else STATE_CONFIDENT
        if top_label == "sad":
            return STATE_LOW_ENERGY
        # neutral: distinguish confident vs calm using speaker's calibrated loudness baseline
        if self._loudness_baseline_db is not None and loudness_db > self._loudness_baseline_db + 1.0:
            return STATE_CONFIDENT
        return STATE_CALM

    def _apply_hold(self, raw_mood: str, now: float) -> str:
        # React immediately when waking from idle/silence or continuing the current mood
        if self._shown_mood == STATE_IDLE or raw_mood == self._shown_mood or self.mood_hold_seconds <= 0.0:
            self._shown_mood = raw_mood
            self._candidate_mood = None
            return self._shown_mood

        if raw_mood != self._candidate_mood:
            self._candidate_mood = raw_mood
            self._candidate_since = now
        elif (now - self._candidate_since) >= self.mood_hold_seconds:
            self._shown_mood = raw_mood
            self._candidate_mood = None
        return self._shown_mood

    def predict_from_audio(self, audio_chunk: np.ndarray, sample_rate: int) -> str:
        if audio_chunk.size == 0:
            return STATE_IDLE

        chunk = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        if sample_rate != self.sample_rate:
            chunk = _resample_linear(chunk, sample_rate, self.sample_rate)

        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float32))))
        chunk_seconds = chunk.size / float(self.sample_rate)
        is_speech = rms >= self.speech_rms_threshold
        self._append_to_window(chunk, is_speech)

        if not is_speech:
            self._consecutive_silence_s += chunk_seconds
            if self._consecutive_silence_s >= self.silence_reset_seconds:
                # Reset utterance smoothing so the next spoken phrase triggers immediately
                self._smoothed_probs = None
                self._shown_mood = STATE_IDLE
                self._candidate_mood = None
            return STATE_IDLE

        self._consecutive_silence_s = 0.0
        if self._history_speech_samples < self._min_speech_samples:
            return STATE_IDLE

        # Slice at least 1.0 s (up to 3.0 s) from the pre-allocated contiguous ring buffer
        win_len = max(self._min_infer_samples, self._filled_samples)
        window = self._ring[self._window_samples - win_len :][np.newaxis, :]

        t0 = time.perf_counter()
        logits = self._session.run(None, {self._input_name: window})[0][0]
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        self.inference_count += 1

        probs = _softmax(np.asarray(logits, dtype=np.float64))
        if self._smoothed_probs is None:
            self._smoothed_probs = probs
        else:
            self._smoothed_probs = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._smoothed_probs

        self.last_probabilities = {
            label: round(float(p), 4) for label, p in zip(self.labels, self._smoothed_probs)
        }

        loudness_db = 20.0 * float(np.log10(max(rms, 1e-7)))
        if self._speech_elapsed_s <= self.loudness_calibration_seconds or not self._loudness_samples_db:
            self._loudness_samples_db.append(loudness_db)
            self._loudness_baseline_db = float(np.mean(self._loudness_samples_db))
        self._speech_elapsed_s += chunk_seconds

        now = time.monotonic()
        raw_mood = self._map_probs_to_mood(self._smoothed_probs, loudness_db)
        chosen_mood = self._apply_hold(raw_mood, now)
        logger.debug(
            "ONNX SER: mood=%s (raw=%s, top=%s %.2f, latency=%.1f ms)",
            chosen_mood,
            raw_mood,
            self.labels[int(np.argmax(self._smoothed_probs))],
            float(np.max(self._smoothed_probs)),
            self.last_latency_ms,
        )
        return chosen_mood

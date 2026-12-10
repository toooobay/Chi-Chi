"""Decoupled EmotionPredictor interface, background QThread audio capture, and MockEmotionPredictor."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import queue
import random
import threading
import time
from typing import Callable, Optional, Sequence

import numpy as np
from PyQt6.QtCore import QThread

from chichi.constants import DETECTED_EMOTIONS, STATE_IDLE, VALID_STATES

logger = logging.getLogger(__name__)


class MicrophoneAccessError(RuntimeError):
    """Raised when the microphone cannot be accessed (e.g., OS permission denied)."""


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
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_duration_seconds = chunk_duration_seconds
        self.allow_synthetic_fallback = allow_synthetic_fallback
        self._worker: Optional[AudioCaptureThread] = None
        self._listening = False
        self._lock = threading.Lock()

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

                def _audio_callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
                    worker = worker_ref[0]
                    if worker is not None:
                        # Copy 1D mono float32 array from PortAudio C buffer
                        mono = np.array(indata[:, 0], dtype=np.float32, copy=True)
                        worker.enqueue_audio_chunk(mono)

                stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=chunk_frames,
                    callback=_audio_callback,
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

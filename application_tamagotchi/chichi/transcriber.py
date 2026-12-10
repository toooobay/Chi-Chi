"""Low-latency real-time speech transcription worker (faster-whisper + LocalAgreement)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import queue
import re
import threading
import time
from typing import Callable, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_WORD_NORM_RE = re.compile(r"[^\w']+", re.UNICODE)

# Common single-phrase Whisper hallucinations on near-silent background hum
_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "you",
    ".",
}


def _norm_word(word: str) -> str:
    return _WORD_NORM_RE.sub("", word.lower())


class LocalAgreement:
    """Confirms prefix words that two consecutive streaming decodes agree on."""

    def __init__(self) -> None:
        self.prev: List[str] = []
        self.confirmed: List[str] = []

    def reset(self) -> None:
        self.prev.clear()
        self.confirmed.clear()

    def update(self, words: List[str]) -> Tuple[List[str], List[str]]:
        common = 0
        for a, b in zip(self.prev, words):
            if _norm_word(a) != _norm_word(b):
                break
            common += 1
        if common > len(self.confirmed):
            self.confirmed = self.confirmed + words[len(self.confirmed) : common]
        self.prev = list(words)
        provisional = words[len(self.confirmed) :] if len(words) > len(self.confirmed) else []
        return list(self.confirmed), provisional


@dataclass(frozen=True)
class TranscriptUpdate:
    """Live or finalized speech transcript payload emitted to the UI."""

    confirmed: str
    provisional: str
    is_final: bool

    @property
    def full_text(self) -> str:
        if self.confirmed and self.provisional:
            return f"{self.confirmed} {self.provisional}".strip()
        return (self.confirmed or self.provisional).strip()


class RealtimeTranscriber:
    """
    Dedicated background streaming ASR worker sharing the single live microphone capture stream.

    - Runs on its own thread so Whisper decoding never delays 0.5 s ONNX emotion inference or Qt UI.
    - Drains queued chunks before each partial decode so live text never accumulates lag.
    - Emits streaming partial updates (`beam_size=1` + `LocalAgreement`) while speaking and a clean
      final transcript (`beam_size=2`) after brief silence or utterance rollover.
    """

    def __init__(
        self,
        model_name: str = "base",
        language: Optional[str] = "en",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        sample_rate: int = 16000,
        speech_rms_threshold: float = 0.015,
        silence_end_seconds: float = 0.65,
        max_utterance_seconds: float = 10.0,
        decode_fn: Optional[Callable[[np.ndarray, bool], List[str]]] = None,
    ) -> None:
        self.model_name = model_name
        self.language = None if (language and language.lower() == "auto") else language
        self.compute_type = compute_type
        self.cpu_threads = max(1, int(cpu_threads))
        self.sample_rate = sample_rate
        self.speech_rms_threshold = float(speech_rms_threshold)
        self.silence_end_seconds = max(0.3, float(silence_end_seconds))
        self.max_utterance_seconds = max(3.0, float(max_utterance_seconds))

        self._custom_decode_fn = decode_fn
        self._model: Optional[object] = None
        self._model_lock = threading.Lock()
        self._model_failed = False

        self._queue: "queue.Queue[Optional[Tuple[str, Optional[np.ndarray]]]]" = queue.Queue(maxsize=32)
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._callback: Optional[Callable[[TranscriptUpdate], None]] = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def warmup_async(self) -> None:
        """Load and warm up faster-whisper in the background so mic activation has zero lag."""
        if self._custom_decode_fn is not None or self._model is not None or self._model_failed:
            return
        threading.Thread(
            target=self._ensure_model_loaded,
            name="ChiChiWhisperWarmup",
            daemon=True,
        ).start()

    def _ensure_model_loaded(self) -> bool:
        if self._custom_decode_fn is not None:
            return True
        if self._model is not None:
            return True
        if self._model_failed:
            return False

        with self._model_lock:
            if self._model is not None:
                return True
            if self._model_failed:
                return False
            try:
                from pathlib import Path
                from faster_whisper import WhisperModel

                t0 = time.perf_counter()
                is_local_dir = Path(self.model_name).is_dir()
                if is_local_dir:
                    model = WhisperModel(
                        self.model_name,
                        device="cpu",
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                        local_files_only=True,
                    )
                else:
                    try:
                        model = WhisperModel(
                            self.model_name,
                            device="cpu",
                            compute_type=self.compute_type,
                            cpu_threads=self.cpu_threads,
                            local_files_only=True,
                        )
                    except Exception:
                        model = WhisperModel(
                            self.model_name,
                            device="cpu",
                            compute_type=self.compute_type,
                            cpu_threads=self.cpu_threads,
                        )
                # Warm up CTranslate2 execution buffers
                segs, _ = model.transcribe(
                    np.zeros(self.sample_rate // 2, dtype=np.float32),
                    language=self.language,
                    beam_size=1,
                    condition_on_previous_text=False,
                    vad_filter=False,
                )
                for _ in segs:
                    pass
                self._model = model
                logger.info(
                    "RealtimeTranscriber ready (faster-whisper %s/%s loaded in %.1f s).",
                    self.model_name,
                    self.compute_type,
                    time.perf_counter() - t0,
                )
                return True
            except Exception as exc:
                self._model_failed = True
                logger.warning("Could not load faster-whisper model %r: %s", self.model_name, exc)
                return False

    def start(self, on_transcript: Callable[[TranscriptUpdate], None]) -> None:
        if self._running:
            self._callback = on_transcript
            self.reset()
            return
        self._callback = on_transcript
        self._stop_event.clear()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="ChiChiTranscriberThread",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        self._enqueue_item(("stop", None))
        worker = self._worker_thread
        self._worker_thread = None
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)

    def reset(self) -> None:
        if self._running:
            self._enqueue_item(("reset", None))

    def push_audio(self, chunk: np.ndarray, sample_rate: int) -> None:
        """Non-blocking audio tap entry point called from the live microphone capture stream."""
        if not self._running or self._stop_event.is_set() or chunk.size == 0:
            return
        mono = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if sample_rate != self.sample_rate and sample_rate > 0:
            target_len = max(1, int(round(mono.size * self.sample_rate / sample_rate)))
            x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            mono = np.interp(x_new, x_old, mono).astype(np.float32)
        self._enqueue_item(("audio", mono))

    def _enqueue_item(self, item: Tuple[str, Optional[np.ndarray]]) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                pass

    def _decode_words(self, audio: np.ndarray, is_final: bool) -> List[str]:
        if self._custom_decode_fn is not None:
            return self._custom_decode_fn(audio, is_final)
        if not self._ensure_model_loaded() or self._model is None:
            return []

        segments, _info = self._model.transcribe(  # type: ignore[attr-defined]
            audio,
            language=self.language,
            task="transcribe",
            beam_size=2 if is_final else 1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
        if not text:
            return []
        if text.lower() in _HALLUCINATIONS:
            rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float32))))
            if rms < self.speech_rms_threshold * 1.4:
                return []
        return [w for w in text.split() if w]

    def _emit(self, confirmed: str, provisional: str, is_final: bool) -> None:
        cb = self._callback
        if cb is None or self._stop_event.is_set():
            return
        upd = TranscriptUpdate(confirmed=confirmed, provisional=provisional, is_final=is_final)
        if not upd.full_text:
            return
        try:
            cb(upd)
        except Exception as exc:
            logger.error("Transcript callback error: %s", exc, exc_info=True)

    def _worker_loop(self) -> None:
        self._ensure_model_loaded()

        agreement = LocalAgreement()
        pre_speech_tail = np.zeros(0, dtype=np.float32)
        pre_pad_samples = int(round(0.25 * self.sample_rate))
        max_utt_samples = int(round(self.max_utterance_seconds * self.sample_rate))
        min_decode_samples = int(round(0.35 * self.sample_rate))

        utt_chunks: List[np.ndarray] = []
        utt_samples = 0
        in_speech = False
        silence_s = 0.0

        def _reset_utterance() -> None:
            nonlocal utt_samples, in_speech, silence_s
            utt_chunks.clear()
            utt_samples = 0
            in_speech = False
            silence_s = 0.0
            agreement.reset()

        def _finalize_current() -> None:
            if utt_samples >= min_decode_samples and not self._stop_event.is_set():
                audio = np.concatenate(utt_chunks) if len(utt_chunks) > 1 else utt_chunks[0]
                words = self._decode_words(audio, is_final=True)
                if words:
                    self._emit(" ".join(words), "", is_final=True)
            _reset_utterance()

        while not self._stop_event.is_set():
            try:
                first = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if first is None:
                break

            batch: List[Tuple[str, Optional[np.ndarray]]] = [first]
            while True:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is not None:
                    batch.append(nxt)

            need_partial_decode = False
            for kind, chunk in batch:
                if kind == "stop" or self._stop_event.is_set():
                    return
                if kind == "reset":
                    _reset_utterance()
                    pre_speech_tail = np.zeros(0, dtype=np.float32)
                    need_partial_decode = False
                    continue
                if chunk is None or chunk.size == 0:
                    continue

                rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float32))))
                dur_s = chunk.size / float(self.sample_rate)
                is_speech = rms >= self.speech_rms_threshold

                if is_speech:
                    if not in_speech:
                        in_speech = True
                        if pre_speech_tail.size > 0:
                            utt_chunks.append(pre_speech_tail)
                            utt_samples += int(pre_speech_tail.size)
                    silence_s = 0.0
                    utt_chunks.append(chunk)
                    utt_samples += int(chunk.size)
                    need_partial_decode = True

                    if utt_samples >= max_utt_samples:
                        _finalize_current()
                        need_partial_decode = False
                else:
                    # Keep brief pre-speech margin so word onsets are crisp
                    if chunk.size >= pre_pad_samples:
                        pre_speech_tail = chunk[-pre_pad_samples:].copy()
                    else:
                        merged = np.concatenate([pre_speech_tail, chunk])
                        pre_speech_tail = merged[-pre_pad_samples:]

                    if in_speech:
                        utt_chunks.append(chunk)
                        utt_samples += int(chunk.size)
                        silence_s += dur_s
                        if silence_s >= self.silence_end_seconds:
                            _finalize_current()
                            need_partial_decode = False

            if need_partial_decode and in_speech and utt_samples >= min_decode_samples and not self._stop_event.is_set():
                audio = np.concatenate(utt_chunks) if len(utt_chunks) > 1 else utt_chunks[0]
                words = self._decode_words(audio, is_final=False)
                if words:
                    confirmed, provisional = agreement.update(words)
                    self._emit(" ".join(confirmed), " ".join(provisional), is_final=False)

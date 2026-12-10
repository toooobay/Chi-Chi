"""Application State Machine managing the 7 emotion states, voice toggle, and silence timer."""

from __future__ import annotations

import logging
from typing import Optional

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from chichi.config import AppConfig
from chichi.constants import STATE_IDLE, VALID_STATES
from chichi.predictor import EmotionPredictor, MicrophoneAccessError
from chichi.transcriber import RealtimeTranscriber, TranscriptUpdate

logger = logging.getLogger(__name__)


class PetStateMachine(QObject):
    """
    Coordinates Chi-Chi's 7 states, microphone listening lifecycle, and auto-idle revert timer.

    Thread-safety:
        `predictor` runs on a background QThread and invokes `_on_worker_emotion`, which
        emits `_worker_emotion_signal`. Qt automatically queues cross-thread signal delivery
        onto the main GUI thread so UI slots never execute off-thread.
    """

    state_changed = pyqtSignal(str)
    listening_changed = pyqtSignal(bool)
    microphone_error = pyqtSignal(str)
    microphone_changed = pyqtSignal(object)
    transcript_updated = pyqtSignal(str, str, bool)
    _worker_emotion_signal = pyqtSignal(str)
    _worker_transcript_signal = pyqtSignal(str, str, bool)

    def __init__(
        self,
        config: AppConfig,
        predictor: EmotionPredictor,
        transcriber: Optional[RealtimeTranscriber] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._predictor = predictor
        self._transcriber = transcriber
        self._current_state: str = STATE_IDLE
        self._is_listening: bool = False

        if self._transcriber is not None:
            self._predictor.set_audio_tap(self._transcriber.push_audio)

        # Single reusable QTimer for Silence Revert (Auto-Idle)
        self._silence_timer = QTimer(self)
        self._silence_timer.setSingleShot(True)
        self._silence_timer.setInterval(max(100, int(round(config.silence_timeout_seconds * 1000))))
        self._silence_timer.timeout.connect(self._on_silence_timeout)

        # Bridge background thread callbacks -> main Qt event loop
        self._worker_emotion_signal.connect(self._handle_detected_emotion)
        self._worker_transcript_signal.connect(self._handle_worker_transcript)

    @property
    def current_state(self) -> str:
        return self._current_state

    @property
    def is_listening(self) -> bool:
        return self._is_listening

    def toggle_listening(self) -> bool:
        """Toggle voice input ON/OFF. Returns the new listening state."""
        if self._is_listening:
            self.stop_listening()
        else:
            self.start_listening()
        return self._is_listening

    def start_listening(self) -> bool:
        """
        Activate microphone listening.
        If OS permission is denied or mic open fails, keeps listening OFF and logs error.
        """
        if self._is_listening:
            return True

        try:
            self._predictor.start_listening(self._on_worker_emotion)
        except MicrophoneAccessError as exc:
            logger.error("Could not enable voice input: %s", exc)
            self._is_listening = False
            self.listening_changed.emit(False)
            self.microphone_error.emit(str(exc))
            return False
        except Exception as exc:
            logger.error("Unexpected error starting voice input: %s", exc, exc_info=True)
            self._is_listening = False
            self.listening_changed.emit(False)
            self.microphone_error.emit(str(exc))
            return False

        if self._transcriber is not None:
            self._transcriber.start(self._on_worker_transcript)
        self._is_listening = True
        self.listening_changed.emit(True)
        # Ensure pet starts in idle (listening) when activated
        self._transition_to(STATE_IDLE)
        return True

    def stop_listening(self) -> None:
        """Stop microphone capture, cancel silence timer, and cross-fade back to idle."""
        self._silence_timer.stop()
        was_listening = self._is_listening
        self._is_listening = False
        self._predictor.stop_listening()
        if self._transcriber is not None:
            self._transcriber.stop()

        if was_listening:
            self.listening_changed.emit(False)
        self._transition_to(STATE_IDLE)

    def trigger_manual_state(self, state: str) -> None:
        """
        Dev/Test Mode trigger (e.g., keys 1–7) allowing instant verification of all
        7 states, cross-fade animations, and the silence-revert timer.
        """
        if state not in VALID_STATES:
            logger.warning("Ignoring invalid manual state %r", state)
            return

        self._transition_to(state)
        if state == STATE_IDLE:
            self._silence_timer.stop()
        else:
            self._silence_timer.start()

    def set_microphone(self, device_name: Optional[str]) -> bool:
        """
        Select and persist a new microphone input device.
        If voice listening is currently active, seamlessly hot-swaps the live audio stream.
        """
        cleaned = device_name.strip() if isinstance(device_name, str) else None
        if not cleaned or cleaned.lower() == "system default":
            cleaned = None

        self._config.save_input_device(cleaned)
        self._predictor.set_input_device(cleaned)
        self.microphone_changed.emit(cleaned)
        logger.info("Selected microphone: %s", cleaned or "System Default")

        if self._is_listening:
            self._predictor.stop_listening()
            if self._transcriber is not None:
                self._transcriber.reset()
            try:
                self._predictor.start_listening(self._on_worker_emotion)
            except Exception as exc:
                logger.error("Could not switch to microphone %r: %s", cleaned, exc)
                self._is_listening = False
                self._silence_timer.stop()
                self.listening_changed.emit(False)
                self.microphone_error.emit(str(exc))
                self._transition_to(STATE_IDLE)
                return False
        return True

    def shutdown(self) -> None:
        """Cleanly halt timers and background audio worker before application exit."""
        self._silence_timer.stop()
        if self._is_listening or self._predictor.is_listening:
            self._predictor.stop_listening()
        if self._transcriber is not None:
            self._transcriber.stop()
        self._is_listening = False

    def _on_worker_emotion(self, emotion: str) -> None:
        """Invoked on the background AudioCaptureThread; marshals via Qt signal."""
        self._worker_emotion_signal.emit(emotion)

    def _on_worker_transcript(self, update: TranscriptUpdate) -> None:
        """Invoked on the background RealtimeTranscriber thread; marshals via Qt signal."""
        self._worker_transcript_signal.emit(update.confirmed, update.provisional, update.is_final)

    def _handle_worker_transcript(self, confirmed: str, provisional: str, is_final: bool) -> None:
        if not self._is_listening:
            return
        self.transcript_updated.emit(confirmed, provisional, is_final)

    def _handle_detected_emotion(self, emotion: str) -> None:
        """Main-thread slot handling emotions emitted while voice input is ON."""
        if not self._is_listening:
            return
        if emotion not in VALID_STATES:
            logger.warning("Ignoring unknown emotion %r", emotion)
            return

        if emotion == STATE_IDLE:
            return

        # Restart the silence auto-revert countdown on every detected speech emotion
        self._silence_timer.start()
        self._transition_to(emotion)

    def _on_silence_timeout(self) -> None:
        """Revert smoothly back to idle (listening) after configurable silence duration."""
        logger.debug(
            "Silence timeout (%.1fs) elapsed; reverting from %s to idle.",
            self._config.silence_timeout_seconds,
            self._current_state,
        )
        self._transition_to(STATE_IDLE)

    def _transition_to(self, new_state: str) -> None:
        if new_state == self._current_state:
            return
        old_state = self._current_state
        self._current_state = new_state
        logger.info("Pet state transition: %s -> %s", old_state, new_state)
        self.state_changed.emit(new_state)

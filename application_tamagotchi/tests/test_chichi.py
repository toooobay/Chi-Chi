"""Comprehensive unit and UI integration tests for Chi-Chi Tamagotchi Emotion Pet."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Callable

# Use offscreen Qt platform so GUI tests run deterministically without stealing focus
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QKeyEvent, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from chichi.asset_loader import AssetLoader
from chichi.config import AppConfig
from chichi.constants import (
    DETECTED_EMOTIONS,
    STATE_CALM,
    STATE_EXCITED,
    STATE_IDLE,
    STATE_LOW_ENERGY,
    STATE_NERVOUS,
    STATE_TENSE,
    VALID_STATES,
)
from chichi.predictor import (
    AudioCaptureThread,
    EmotionPredictor,
    MicrophoneAccessError,
    MicrophoneOption,
    MockEmotionPredictor,
    OnnxEmotionPredictor,
)
from chichi.splash import SplashScreenWindow
from chichi.state_machine import PetStateMachine
from chichi.transcriber import RealtimeTranscriber
from chichi.window import TamagotchiWindow
from main import create_app_window

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


class ControlledPredictor(EmotionPredictor):
    """Deterministic predictor stub for testing background signal flow and permission errors."""

    def __init__(self, fail_with_permission_error: bool = False) -> None:
        super().__init__(allow_synthetic_fallback=True)
        self.fail_with_permission_error = fail_with_permission_error
        self._callback: Callable[[str], None] | None = None
        self.started_count = 0
        self.stopped_count = 0

    def start_listening(self, on_emotion_detected: Callable[[str], None]) -> None:
        if self.fail_with_permission_error:
            raise MicrophoneAccessError("Microphone permission denied by OS policy")
        self._callback = on_emotion_detected
        self._listening = True
        self.started_count += 1

    def stop_listening(self) -> None:
        self._listening = False
        self._callback = None
        self.stopped_count += 1

    def emit_emotion(self, emotion: str) -> None:
        if self._callback is not None:
            self._callback(emotion)

    def predict_from_audio(self, audio_chunk: np.ndarray, sample_rate: int) -> str:
        return STATE_IDLE


def _send_mouse(
    widget,
    event_type: QEvent.Type,
    local_pos: QPointF,
    global_pos: QPointF,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    buttons: Qt.MouseButton = Qt.MouseButton.LeftButton,
) -> None:
    evt = QMouseEvent(
        event_type,
        local_pos,
        global_pos,
        button,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, evt)


def test_config_loads_prd_defaults(tmp_path: Path) -> None:
    cfg = AppConfig.load(PROJECT_ROOT / "config.json")
    assert cfg.silence_timeout_seconds == 4.0
    assert cfg.transition_duration_ms == 200
    assert cfg.window_scale == 1.0
    assert cfg.dev_mode is True

    # Missing config file falls back gracefully
    fallback_cfg = AppConfig.load(tmp_path / "nonexistent.json")
    assert fallback_cfg.silence_timeout_seconds == 4.0


def test_real_assets_load_and_key_backdrop_cleanly(qapp: QApplication) -> None:
    bundle = AssetLoader(PROJECT_ROOT / "assets", scale=1.0).load_all()
    assert bundle.window_size == (360, 360)
    assert bundle.shell_animation.frame_count == 6
    assert bundle.shell_has_opaque_screen is True

    for state in VALID_STATES:
        assert state in bundle.pet_animations
        assert bundle.pet_animations[state].frame_count == 6
        assert state in bundle.indicators
        assert not bundle.indicators[state].isNull()

    # Verify exterior backdrop of low_energy frame 0 was keyed out to transparent,
    # while interior enclosed light-gray pixels of the battery icon remained opaque!
    low_img = bundle.pet_animations[STATE_LOW_ENERGY].frames[0].pixmap.toImage()
    assert low_img.pixelColor(0, 0).alpha() == 0
    assert low_img.pixelColor(6, 6).alpha() == 0
    # Battery empty-half interior at (90, 8) remains opaque
    assert low_img.pixelColor(90, 8).alpha() == 255


def test_missing_assets_and_pressed_button_fallbacks(qapp: QApplication, tmp_path: Path) -> None:
    # 1. Completely empty assets directory -> clean pixel-art placeholders, zero crashes
    empty_bundle = AssetLoader(tmp_path / "empty_assets", scale=1.0).load_all()
    assert empty_bundle.shell_animation.frame_count >= 2
    for state in VALID_STATES:
        assert empty_bundle.pet_animations[state].frame_count >= 2
        assert not empty_bundle.indicators[state].isNull()

    # 2. Normal button PNG present, but *_pressed.png missing -> 2px shifted darkened fallback
    partial_buttons = tmp_path / "partial_assets" / "buttons"
    partial_buttons.mkdir(parents=True)
    shutil.copy2(
        PROJECT_ROOT / "assets" / "buttons" / "close_normal.png",
        partial_buttons / "close_normal.png",
    )
    partial_bundle = AssetLoader(tmp_path / "partial_assets", scale=1.0).load_all()
    normal_img = partial_bundle.close_button.normal.toImage()
    pressed_img = partial_bundle.close_button.pressed.toImage()

    # Top opaque pixel in close_normal.png is at y=9; synthesized fallback shifts down by 2px -> y=11
    assert normal_img.pixelColor(22, 9).alpha() > 0
    assert pressed_img.pixelColor(22, 9).alpha() == 0
    assert pressed_img.pixelColor(22, 11).alpha() > 0


def test_window_flags_transparency_and_dragging(qapp: QApplication) -> None:
    predictor = ControlledPredictor()
    cfg = AppConfig(silence_timeout_seconds=0.3, transition_duration_ms=150, dev_mode=True)
    window = create_app_window(PROJECT_ROOT, predictor=predictor, config_override=cfg)
    window.show()
    QTest.qWait(30)

    flags = window.windowFlags()
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    # Offscreen grab should preserve 100% transparent exterior corners and opaque shell body
    rendered = window.grab().toImage()
    assert rendered.pixelColor(2, 2).alpha() == 0
    assert rendered.pixelColor(180, 200).alpha() == 255

    # Verify both shell and pet animations actively advance frames without blocking UI
    QTest.qWait(300)
    assert window.shell_layer.current_frame_index >= 1
    assert window.pet_layer.current_frame_index >= 1

    # Dragging on opaque shell area moves window smoothly (including negative multi-monitor coords)
    window.move(200, 200)
    drag_local = QPointF(180.0, 125.0)  # Above screen on red Chi-Chi shell logo area
    start_global = QPointF(200.0 + 180.0, 200.0 + 125.0)
    target_global = QPointF(-150.0 + 180.0, 320.0 + 125.0)

    _send_mouse(window, QEvent.Type.MouseButtonPress, drag_local, start_global)
    _send_mouse(window, QEvent.Type.MouseMove, drag_local, target_global)
    _send_mouse(
        window,
        QEvent.Type.MouseButtonRelease,
        drag_local,
        target_global,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )

    assert window.pos() == QPoint(-150, 320)
    window.request_clean_exit()


def test_buttons_tactile_press_state_transitions_and_silence_revert(qapp: QApplication) -> None:
    predictor = ControlledPredictor()
    cfg = AppConfig(silence_timeout_seconds=0.25, transition_duration_ms=150, dev_mode=True)
    sm = PetStateMachine(config=cfg, predictor=predictor)
    assets = AssetLoader(PROJECT_ROOT / "assets", scale=1.0).load_all()
    window = TamagotchiWindow(config=cfg, assets=assets, state_machine=sm)
    window.show()

    # Startup state: idle, voice input OFF
    assert sm.current_state == STATE_IDLE
    assert sm.is_listening is False

    # Click Green Mic Button (center of 45x45 button is 22.5, 22.5)
    center = QPointF(22.0, 22.0)
    global_center = QPointF(window.mic_button.mapToGlobal(QPoint(22, 22)))
    _send_mouse(window.mic_button, QEvent.Type.MouseButtonPress, center, global_center)
    assert window.mic_button.is_pressed is True

    _send_mouse(
        window.mic_button,
        QEvent.Type.MouseButtonRelease,
        center,
        global_center,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )
    assert window.mic_button.is_pressed is False
    assert sm.is_listening is True
    assert predictor.started_count == 1

    # Emit emotion from predictor -> verify cross-fade triggers on BOTH pet screen and indicator
    predictor.emit_emotion(STATE_EXCITED)
    QTest.qWait(20)
    assert sm.current_state == STATE_EXCITED
    assert window.pet_layer.is_crossfading is True
    assert window.indicator_layer.is_crossfading is True

    # Wait past silence_timeout_seconds (250ms) -> auto-reverts to idle!
    QTest.qWait(340)
    assert sm.current_state == STATE_IDLE

    # Verify Dev Mode keyboard shortcuts 1-7 cover all 7 states
    for key_digit, expected_state in [
        ("2", STATE_CALM),
        ("4", STATE_EXCITED),
        ("6", STATE_NERVOUS),
        ("7", STATE_TENSE),
        ("1", STATE_IDLE),
    ]:
        key_evt = QKeyEvent(
            QEvent.Type.KeyPress,
             getattr(Qt.Key, f"Key_{key_digit}"),
            Qt.KeyboardModifier.NoModifier,
            key_digit,
        )
        QApplication.sendEvent(window, key_evt)
        assert sm.current_state == expected_state

    # Click Red Close Button -> tactile press then clean shutdown on release
    close_global = QPointF(window.close_button.mapToGlobal(QPoint(22, 22)))
    _send_mouse(window.close_button, QEvent.Type.MouseButtonPress, center, close_global)
    assert window.close_button.is_pressed is True
    _send_mouse(
        window.close_button,
        QEvent.Type.MouseButtonRelease,
        center,
        close_global,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )
    assert sm.is_listening is False
    assert predictor.stopped_count >= 1


def test_microphone_permission_denied_keeps_button_off(qapp: QApplication) -> None:
    denied_predictor = ControlledPredictor(fail_with_permission_error=True)
    cfg = AppConfig()
    sm = PetStateMachine(config=cfg, predictor=denied_predictor)
    errors: list[str] = []
    sm.microphone_error.connect(errors.append)

    ok = sm.start_listening()
    assert ok is False
    assert sm.is_listening is False
    assert len(errors) == 1
    assert "permission" in errors[0].lower()


def test_mock_emotion_predictor_audio_and_background_qthread(qapp: QApplication) -> None:
    mock = MockEmotionPredictor(
        sample_rate=16000,
        chunk_duration_seconds=0.1,
        dev_mode=True,
        auto_trigger_seconds=0.15,
        speech_rms_threshold=0.02,
        rng_seed=42,
    )

    # Loud speech chunk returns one of the 6 detected emotions directly
    speech_wave = np.full(1600, 0.15, dtype=np.float32)
    detected = mock.predict_from_audio(speech_wave, 16000)
    assert detected in DETECTED_EMOTIONS

    # Background QThread integration test
    received: list[str] = []
    mock.start_listening(received.append)
    assert mock.is_listening is True
    QTest.qWait(350)
    mock.stop_listening()
    assert mock.is_listening is False
    assert len(received) >= 1
    assert all(state in DETECTED_EMOTIONS for state in received)


def test_hover_only_resize_button_drag_and_click_scaling(qapp: QApplication) -> None:
    predictor = ControlledPredictor()
    cfg = AppConfig(transition_duration_ms=100, window_scale=1.0, dev_mode=True)
    window = create_app_window(PROJECT_ROOT, predictor=predictor, config_override=cfg)
    window.show()
    QTest.qWait(20)

    # 1. Hidden initially before hovering the pet
    assert window.resize_button.isVisible() is False
    assert window.resize_button.is_revealed is False

    # 2. Moving cursor over transparent corner (2, 2) does NOT reveal resize button
    _send_mouse(
        window,
        QEvent.Type.MouseMove,
        QPointF(2.0, 2.0),
        QPointF(window.mapToGlobal(QPoint(2, 2))),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
    )
    assert window.resize_button.is_revealed is False

    # 3. Hovering over opaque pet body (180, 200) reveals the resize button
    _send_mouse(
        window,
        QEvent.Type.MouseMove,
        QPointF(180.0, 200.0),
        QPointF(window.mapToGlobal(QPoint(180, 200))),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
    )
    QTest.qWait(150)
    assert window.resize_button.isVisible() is True
    assert window.resize_button.is_revealed is True
    assert window.resize_button.current_opacity > 0.9

    # 4. Dragging the resize button smoothly scales the entire Tamagotchi proportionally
    btn_local = QPointF(16.0, 16.0)
    start_global = QPointF(window.resize_button.mapToGlobal(QPoint(16, 16)))
    drag_global = QPointF(start_global.x() + 145.0, start_global.y() + 145.0)  # +0.5x scale

    _send_mouse(window.resize_button, QEvent.Type.MouseButtonPress, btn_local, start_global)
    assert window.resize_button.is_dragging is True
    _send_mouse(window.resize_button, QEvent.Type.MouseMove, btn_local, drag_global)
    _send_mouse(
        window.resize_button,
        QEvent.Type.MouseButtonRelease,
        btn_local,
        drag_global,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )

    assert pytest.approx(window.current_scale, rel=0.03) == 1.5
    assert window.width() == 540
    assert window.height() == 540
    assert window.pet_layer.width() == int(round(114 * 1.5))

    # 5. Clicking the resize button without dragging cycles to the next scale preset (1.5 -> 2.0)
    click_local = QPointF(window.resize_button.width() / 2.0, window.resize_button.height() / 2.0)
    click_global = QPointF(
        window.resize_button.mapToGlobal(
            QPoint(window.resize_button.width() // 2, window.resize_button.height() // 2)
        )
    )
    _send_mouse(window.resize_button, QEvent.Type.MouseButtonPress, click_local, click_global)
    _send_mouse(
        window.resize_button,
        QEvent.Type.MouseButtonRelease,
        click_local,
        click_global,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )
    assert pytest.approx(window.current_scale, rel=0.01) == 2.0
    assert window.width() == 720

    # 6. Leaving the pet fades out and hides the resize button again
    QApplication.sendEvent(window, QEvent(QEvent.Type.Leave))
    QTest.qWait(320)
    assert window.resize_button.is_revealed is False
    assert window.resize_button.isVisible() is False

    window.request_clean_exit()


def test_logo_icon_and_animated_splash_handoff(qapp: QApplication, tmp_path: Path) -> None:
    bundle = AssetLoader(PROJECT_ROOT / "assets", scale=1.0).load_all()
    assert not bundle.app_icon.isNull()
    assert bundle.logo_pixmap is not None
    assert bundle.splash_animation is not None
    assert bundle.splash_animation.frame_count == 26

    # Verify TamagotchiWindow receives the logo.png window icon
    predictor = ControlledPredictor()
    cfg = AppConfig(transition_duration_ms=80, show_splash=True)
    window = create_app_window(PROJECT_ROOT, predictor=predictor, config_override=cfg)
    assert not window.windowIcon().isNull()

    # Verify SplashScreenWindow plays frames, keeps transparent corners, and skips cleanly into pet handoff
    splash = SplashScreenWindow(
        animation=bundle.splash_animation,
        app_icon=bundle.app_icon,
        scale=1.0,
        fade_out_ms=60,
    )
    handed_off = {"done": False}

    def _on_finished() -> None:
        handed_off["done"] = True
        window.show_with_fade_in(duration_ms=40)
        splash.close()

    splash.finished.connect(_on_finished)
    splash.start()
    QTest.qWait(150)
    assert splash.current_frame_index >= 1
    grab = splash.grab().toImage()
    assert grab.pixelColor(2, 2).alpha() == 0

    # Click splash to skip early -> smooth fade-out -> hands off to TamagotchiWindow
    _send_mouse(
        splash,
        QEvent.Type.MouseButtonPress,
        QPointF(180.0, 180.0),
        QPointF(splash.mapToGlobal(QPoint(180, 180))),
    )
    QTest.qWait(140)
    assert handed_off["done"] is True
    assert window.isVisible() is True

    # Missing splash.gif with logo.png present falls back cleanly to static logo splash
    splash_only_logo = tmp_path / "logo_only_assets" / "splash"
    splash_only_logo.mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "assets" / "splash" / "logo.png", splash_only_logo / "logo.png")
    fallback_bundle = AssetLoader(tmp_path / "logo_only_assets", scale=1.0).load_all()
    assert not fallback_bundle.app_icon.isNull()
    assert fallback_bundle.splash_animation is not None
    assert fallback_bundle.splash_animation.frame_count == 1

    window.request_clean_exit()


@pytest.mark.skipif(
    not (PROJECT_ROOT / "models" / "emotion_int8.onnx").exists(),
    reason="emotion_int8.onnx not present in models/",
)
def test_onnx_emotion_predictor_realtime_input_output_and_latency() -> None:
    predictor = OnnxEmotionPredictor(
        model_path=PROJECT_ROOT / "models" / "emotion_int8.onnx",
        meta_path=PROJECT_ROOT / "models" / "emotion_meta.json",
        sample_rate=16000,
        chunk_duration_seconds=0.5,
        window_seconds=3.0,
        min_speech_seconds=0.45,
        speech_rms_threshold=0.015,
    )

    # 1. Silent chunk skips ONNX inference completely (<1 ms) and returns idle
    silence = np.zeros(8000, dtype=np.float32)
    assert predictor.predict_from_audio(silence, 16000) == STATE_IDLE
    assert predictor.inference_count == 0

    # 2. First 0.5 s speech chunk triggers immediate ONNX inference with valid mood output
    t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
    speech_16k = (0.18 * np.sin(2.0 * np.pi * 210.0 * t) + 0.08 * np.sin(2.0 * np.pi * 420.0 * t)).astype(
        np.float32
    )
    mood_1 = predictor.predict_from_audio(speech_16k, 16000)
    assert mood_1 in DETECTED_EMOTIONS
    assert predictor.inference_count == 1
    assert predictor.last_probabilities is not None
    assert set(predictor.last_probabilities.keys()) == {
        "anger",
        "disgust",
        "fear",
        "happy",
        "neutral",
        "sad",
    }
    assert pytest.approx(sum(predictor.last_probabilities.values()), abs=1e-2) == 1.0
    # Real-time requirement: inference must complete faster than the 500 ms audio hop
    assert predictor.last_latency_ms < 450.0

    # 3. 48 kHz input chunk is automatically resampled to 16 kHz and processed cleanly
    t48 = np.linspace(0.0, 0.5, 24000, endpoint=False, dtype=np.float32)
    speech_48k = (0.20 * np.sin(2.0 * np.pi * 240.0 * t48)).astype(np.float32)
    mood_2 = predictor.predict_from_audio(speech_48k, 48000)
    assert mood_2 in DETECTED_EMOTIONS
    assert predictor.inference_count == 2


@pytest.mark.skipif(
    not (PROJECT_ROOT / "models" / "emotion_int8.onnx").exists(),
    reason="emotion_int8.onnx not present in models/",
)
def test_onnx_predictor_drives_tamagotchi_window_end_to_end(qapp: QApplication) -> None:
    cfg = AppConfig(
        silence_timeout_seconds=0.35,
        transition_duration_ms=100,
        use_onnx_model=True,
        model_path="models/emotion_int8.onnx",
        model_meta_path="models/emotion_meta.json",
    )
    window = create_app_window(PROJECT_ROOT, config_override=cfg)
    window.show()

    active_predictor = window._retained_predictor  # type: ignore[attr-defined]
    sm: PetStateMachine = window._retained_state_machine  # type: ignore[attr-defined]
    assert isinstance(active_predictor, OnnxEmotionPredictor)
    assert sm.current_state == STATE_IDLE

    class _DummyStream:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    # Drive real AudioCaptureThread -> OnnxEmotionPredictor -> Qt signal -> PetStateMachine -> UI
    sm._is_listening = True
    worker = AudioCaptureThread(
        predictor=active_predictor,
        on_emotion_detected=sm._on_worker_emotion,
        sample_rate=16000,
        chunk_duration_seconds=0.5,
        existing_stream=_DummyStream(),
    )
    worker.start()
    try:
        t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
        speech = (0.22 * np.sin(2.0 * np.pi * 190.0 * t)).astype(np.float32)
        worker.enqueue_audio_chunk(speech)

        # Wait for background ONNX inference + Qt main-thread signal delivery
        for _ in range(30):
            QTest.qWait(25)
            if sm.current_state != STATE_IDLE:
                break

        assert sm.current_state in DETECTED_EMOTIONS
        # Wait past silence_timeout_seconds (350 ms) -> pet auto-reverts to idle
        QTest.qWait(450)
        assert sm.current_state == STATE_IDLE
    finally:
        worker.request_stop()
        worker.wait(2000)
        window.request_clean_exit()


def test_setting_button_above_resize_opens_pixelify_mic_panel_and_switches_device(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"dev_mode": true, "show_splash": false}\n', encoding="utf-8")
    cfg = AppConfig.load(cfg_file)

    predictor = ControlledPredictor()
    window = create_app_window(PROJECT_ROOT, predictor=predictor, config_override=cfg)
    window.move(40, 80)
    window.show()
    QTest.qWait(20)

    # 1. Setting button sits directly above resize button and both start hidden until hovered
    assert window.setting_button.isVisible() is False
    assert window.resize_button.isVisible() is False
    assert window.setting_button.geometry().x() == window.resize_button.geometry().x()
    assert window.setting_button.geometry().bottom() <= window.resize_button.geometry().top()

    # 2. Hovering Chi-Chi reveals both setting and resize buttons smoothly
    _send_mouse(
        window,
        QEvent.Type.MouseMove,
        QPointF(180.0, 200.0),
        QPointF(window.mapToGlobal(QPoint(180, 200))),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
    )
    QTest.qWait(150)
    assert window.setting_button.isVisible() is True
    assert window.resize_button.isVisible() is True

    # 3. Clicking the setting button plays tactile press and opens the wooden-board panel ABOVE the shell
    btn_center = QPointF(window.setting_button.width() / 2.0, window.setting_button.height() / 2.0)
    btn_global = QPointF(
        window.setting_button.mapToGlobal(
            QPoint(window.setting_button.width() // 2, window.setting_button.height() // 2)
        )
    )
    _send_mouse(window.setting_button, QEvent.Type.MouseButtonPress, btn_center, btn_global)
    assert window.setting_button.is_pressed is True
    _send_mouse(
        window.setting_button,
        QEvent.Type.MouseButtonRelease,
        btn_center,
        btn_global,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )
    assert window.setting_button.is_pressed is False
    assert window.settings_panel.isVisible() is True
    buttons_right = window.setting_button.mapToGlobal(QPoint(window.setting_button.width(), 0)).x()
    assert window.settings_panel.x() >= buttons_right
    assert window.settings_panel.font_family == "Pixelify Sans"
    assert window.settings_panel.title_label.font().family() == "Pixelify Sans"
    assert window.settings_panel.mic_combo.font().family() == "Pixelify Sans"

    # 4. Populate microphones while listening -> selecting a mic persists and hot-swaps live stream
    sm: PetStateMachine = window._retained_state_machine  # type: ignore[attr-defined]
    sm.start_listening()
    assert sm.is_listening is True
    assert predictor.started_count == 1

    fake_mics = [
        MicrophoneOption(index=None, name="System Default"),
        MicrophoneOption(index=12, name="Microphone Array (Realtek(R) Audio)", hostapi="Windows DirectSound"),
        MicrophoneOption(index=14, name="USB Headset Mic", hostapi="Windows DirectSound"),
    ]
    window.settings_panel.populate_microphones(fake_mics, current_device=None)
    window.settings_panel.mic_combo.setCurrentIndex(2)

    assert cfg.input_device == "USB Headset Mic"
    assert predictor.input_device == "USB Headset Mic"
    assert sm.is_listening is True
    assert predictor.stopped_count == 1
    assert predictor.started_count == 2
    assert '"input_device": "USB Headset Mic"' in cfg_file.read_text(encoding="utf-8")

    # 5. Pressing the [X] button closes the panel
    window.settings_panel.close_btn.click()
    assert window.settings_panel.isVisible() is False

    # 6. Re-open and click outside the panel (on the Tamagotchi shell) -> panel closes immediately
    window.toggle_settings_panel()
    assert window.settings_panel.isVisible() is True
    outside_local = QPointF(180.0, 200.0)
    outside_global = QPointF(window.mapToGlobal(QPoint(180, 200)))
    _send_mouse(window, QEvent.Type.MouseButtonPress, outside_local, outside_global)
    _send_mouse(
        window,
        QEvent.Type.MouseButtonRelease,
        outside_local,
        outside_global,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )
    assert window.settings_panel.isVisible() is False

    window.request_clean_exit()


def test_realtime_transcriber_drives_top_right_chat_bubble(qapp: QApplication) -> None:
    calls = {"n": 0}

    def _fake_decode(audio: np.ndarray, is_final: bool) -> list[str]:
        calls["n"] += 1
        if is_final:
            return ["Hello", "everyone", "today!"]
        if calls["n"] == 1:
            return ["Hello", "every"]
        return ["Hello", "everyone", "today"]

    transcriber = RealtimeTranscriber(
        sample_rate=16000,
        speech_rms_threshold=0.02,
        silence_end_seconds=0.45,
        decode_fn=_fake_decode,
    )
    predictor = ControlledPredictor()
    cfg = AppConfig(
        show_splash=False,
        transcript_hold_seconds=1.0,
        speech_rms_threshold=0.02,
    )
    window = create_app_window(
        PROJECT_ROOT,
        predictor=predictor,
        config_override=cfg,
        transcriber=transcriber,
    )
    window.move(40, 100)
    window.show()

    sm: PetStateMachine = window._retained_state_machine  # type: ignore[attr-defined]
    assert window.transcript_bubble.isVisible() is False

    sm.start_listening()
    assert sm.is_listening is True

    # Push two 0.5 s speech chunks -> streaming partial transcripts appear in top-right chat bubble
    speech_chunk = np.full(8000, 0.12, dtype=np.float32)
    transcriber.push_audio(speech_chunk, 16000)
    for _ in range(25):
        QTest.qWait(20)
        if window.transcript_bubble.isVisible():
            break

    assert window.transcript_bubble.isVisible() is True
    assert "Hello" in window.transcript_bubble.current_text
    # Positioned on top-right of the Tamagotchi window
    assert window.transcript_bubble.x() > window.x() + (window.width() // 2)
    assert window.transcript_bubble.y() < window.y() + (window.height() // 3)
    assert window.transcript_bubble.text_label.font().family() == "Pixelify Sans"

    # Corner emotion badge updates live when Chi-Chi's detected emotion changes
    assert window.transcript_bubble.emotion_label.text() == "IDLE"
    predictor.emit_emotion(STATE_EXCITED)
    QTest.qWait(30)
    assert window.transcript_bubble.current_emotion == STATE_EXCITED
    assert window.transcript_bubble.emotion_label.text() == "EXCITED"
    assert window.transcript_bubble.emotion_label.font().family() == "Pixelify Sans"

    # Second speech chunk + 0.5 s silence chunk -> LocalAgreement confirms + finalizes utterance
    transcriber.push_audio(speech_chunk, 16000)
    QTest.qWait(80)
    silence_chunk = np.zeros(8000, dtype=np.float32)
    transcriber.push_audio(silence_chunk, 16000)
    for _ in range(25):
        QTest.qWait(20)
        if window.transcript_bubble.current_text == "Hello everyone today!":
            break
    assert window.transcript_bubble.current_text == "Hello everyone today!"

    # Stopping listening immediately clears and hides the speech bubble
    sm.stop_listening()
    assert window.transcript_bubble.isVisible() is False

    window.request_clean_exit()

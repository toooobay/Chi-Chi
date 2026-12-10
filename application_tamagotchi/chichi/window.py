"""Frameless, transparent, always-on-top, multi-monitor draggable & resizable Tamagotchi widget."""

from __future__ import annotations

import logging
import time
from typing import Optional

from PyQt6.QtCore import QEasingCurve, QEvent, QObject, QPoint, QRect, QTimer, QVariantAnimation, Qt
from PyQt6.QtGui import QCloseEvent, QEnterEvent, QGuiApplication, QKeyEvent, QMouseEvent, QMoveEvent
from PyQt6.QtWidgets import QApplication, QWidget

from chichi.asset_loader import AssetBundle, scale_rect
from chichi.config import AppConfig
from chichi.constants import (
    BASE_WINDOW_SIZE,
    CLOSE_BUTTON_HIT_RADIUS,
    CLOSE_BUTTON_RECT,
    DEV_KEY_TO_STATE,
    INDICATOR_RECT,
    MAX_WINDOW_SCALE,
    MIC_BUTTON_HIT_RADIUS,
    MIC_BUTTON_RECT,
    MIN_WINDOW_SCALE,
    PET_SCREEN_RECT,
    RESIZE_BUTTON_HIT_RADIUS,
    RESIZE_BUTTON_RECT,
    RESIZE_SCALE_PRESETS,
    SETTING_BUTTON_HIT_RADIUS,
    SETTING_BUTTON_RECT,
    STATE_IDLE,
)
from chichi.predictor import list_input_microphones
from chichi.state_machine import PetStateMachine
from chichi.widgets import (
    AnimatedSpriteWidget,
    CrossFadePixmapWidget,
    HoverActionButton,
    HoverResizeButton,
    MicSettingsPanel,
    TactilePixelButton,
    TranscriptBubble,
)

logger = logging.getLogger(__name__)


class TamagotchiWindow(QWidget):
    """
    Main desktop pet window rendering the layered Chi-Chi Tamagotchi shell, pet screen,
    emotion indicator, voice toggle button, close button, and hover-only resize handle.
    """

    def __init__(
        self,
        config: AppConfig,
        assets: AssetBundle,
        state_machine: PetStateMachine,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._assets = assets
        self._state_machine = state_machine
        self._current_scale: float = max(
            MIN_WINDOW_SCALE, min(MAX_WINDOW_SCALE, float(assets.scale))
        )
        self._drag_offset: Optional[QPoint] = None
        self._is_shutting_down = False

        # Short grace timer prevents edge flicker when moving cursor onto the bottom-right resize handle
        self._hover_hide_timer = QTimer(self)
        self._hover_hide_timer.setSingleShot(True)
        self._hover_hide_timer.setInterval(140)
        self._hover_hide_timer.timeout.connect(self._on_hover_hide_timeout)

        # Reusable smooth fade-in animation for splash-to-pet handoff
        self._entrance_anim = QVariantAnimation(self)
        self._entrance_anim.setStartValue(0.0)
        self._entrance_anim.setEndValue(1.0)
        self._entrance_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._entrance_anim.valueChanged.connect(self._on_entrance_opacity_changed)

        self._configure_window()
        self._build_layers()
        self._apply_scale_layout(self._current_scale)
        self._connect_signals()
        self._position_initial_window()

    @property
    def current_scale(self) -> float:
        return self._current_scale

    def _configure_window(self) -> None:
        self.setWindowTitle("Chi-Chi Emotion Pet")
        if not self._assets.app_icon.isNull():
            self.setWindowIcon(self._assets.app_icon)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    def _build_layers(self) -> None:
        scale = self._current_scale
        fade_ms = self._config.transition_duration_ms

        # Layer 1: Animated Tamagotchi shell
        self.shell_layer = AnimatedSpriteWidget(
            animation=self._assets.shell_animation,
            transition_duration_ms=fade_ms,
            parent=self,
        )

        # Layer 2: Central Pet Screen (starts in idle)
        self.pet_layer = AnimatedSpriteWidget(
            animation=self._assets.pet_animations[STATE_IDLE],
            transition_duration_ms=fade_ms,
            parent=self,
        )

        # Support both shells with illustrated room backgrounds and shells with transparent cutouts
        if self._assets.shell_has_opaque_screen:
            self.shell_layer.lower()
            self.pet_layer.raise_()
        else:
            self.pet_layer.lower()
            self.shell_layer.raise_()

        # Layer 3: Bottom-Left Emotion Indicator (non-interactive, cross-fading)
        self.indicator_layer = CrossFadePixmapWidget(
            initial_pixmap=self._assets.indicators[STATE_IDLE],
            transition_duration_ms=fade_ms,
            parent=self,
        )
        self.indicator_layer.raise_()

        # Layer 4: Bottom-Center Voice Toggle Button (starts OFF)
        self.mic_button = TactilePixelButton(
            sprites=self._assets.mic_off_button,
            hit_radius=MIC_BUTTON_HIT_RADIUS * scale,
            tooltip="Toggle Voice Listening (ON / OFF)",
            parent=self,
        )
        self.mic_button.raise_()

        # Layer 5: Bottom-Right Close Button
        self.close_button = TactilePixelButton(
            sprites=self._assets.close_button,
            hit_radius=CLOSE_BUTTON_HIT_RADIUS * scale,
            tooltip="Close Chi-Chi",
            parent=self,
        )
        self.close_button.raise_()

        # Layer 6: Bottom-Right Hover-Only Setting Button (directly above Resize)
        self.setting_button = HoverActionButton(
            sprites=self._assets.setting_button,
            hit_radius=SETTING_BUTTON_HIT_RADIUS * scale,
            tooltip="Microphone Settings",
            parent=self,
        )
        self.setting_button.raise_()

        # Layer 7: Bottom-Right Hover-Only Resize Button (hidden until pet is hovered)
        self.resize_button = HoverResizeButton(
            sprites=self._assets.resize_button,
            hit_radius=RESIZE_BUTTON_HIT_RADIUS * scale,
            parent=self,
        )
        self.resize_button.raise_()

        # Wooden-board Microphone Settings Panel (always above Tamagotchi shell, Pixelify Sans)
        self.settings_panel = MicSettingsPanel(
            board_image=self._assets.wooden_board_image,
            font_family=self._assets.pixel_font_family,
            parent=self,
        )

        # Top-right Speech Transcription Chat Bubble (assets/misc/chat_bubble.png, Pixelify Sans)
        self.transcript_bubble = TranscriptBubble(
            bubble_image=self._assets.chat_bubble_image,
            font_family=self._assets.pixel_font_family,
            hold_seconds=self._config.transcript_hold_seconds,
            parent=self,
        )

        # Track hover seamlessly across child interactive buttons as well
        for child_btn in (
            self.mic_button,
            self.close_button,
            self.setting_button,
            self.resize_button,
        ):
            child_btn.installEventFilter(self)

    def _apply_scale_layout(self, scale: float) -> None:
        win_w = max(64, int(round(BASE_WINDOW_SIZE[0] * scale)))
        win_h = max(64, int(round(BASE_WINDOW_SIZE[1] * scale)))
        self.setFixedSize(win_w, win_h)

        self.shell_layer.setGeometry(0, 0, win_w, win_h)
        self.pet_layer.setGeometry(scale_rect(PET_SCREEN_RECT, scale))
        self.indicator_layer.setGeometry(scale_rect(INDICATOR_RECT, scale))

        self.mic_button.setGeometry(scale_rect(MIC_BUTTON_RECT, scale))
        self.mic_button.set_hit_radius(MIC_BUTTON_HIT_RADIUS * scale)

        self.close_button.setGeometry(scale_rect(CLOSE_BUTTON_RECT, scale))
        self.close_button.set_hit_radius(CLOSE_BUTTON_HIT_RADIUS * scale)

        self.setting_button.setGeometry(scale_rect(SETTING_BUTTON_RECT, scale))
        self.setting_button.set_hit_radius(SETTING_BUTTON_HIT_RADIUS * scale)

        self.resize_button.setGeometry(scale_rect(RESIZE_BUTTON_RECT, scale))
        self.resize_button.set_hit_radius(RESIZE_BUTTON_HIT_RADIUS * scale)
        if self.settings_panel.isVisible():
            self.settings_panel.apply_scale(scale)
            self._reposition_settings_panel()
        self.transcript_bubble.apply_scale(scale)
        if self.transcript_bubble.isVisible():
            self._reposition_transcript_bubble()
        self.update()

    def set_window_scale(self, new_scale: float, keep_center: bool = False) -> None:
        """Dynamically resize the Tamagotchi while preserving crisp nearest-neighbor pixel art."""
        clamped = max(MIN_WINDOW_SCALE, min(MAX_WINDOW_SCALE, float(new_scale)))
        if abs(clamped - self._current_scale) < 1e-4:
            return

        old_center = self.geometry().center() if keep_center else None
        self._current_scale = clamped
        self._config.window_scale = round(clamped, 3)
        self._apply_scale_layout(clamped)

        if old_center is not None:
            self.move(
                old_center.x() - self.width() // 2,
                old_center.y() - self.height() // 2,
            )

    def cycle_window_scale(self) -> None:
        """Step smoothly through convenient scale presets when the resize button is clicked."""
        next_scale = RESIZE_SCALE_PRESETS[0]
        for preset in RESIZE_SCALE_PRESETS:
            if preset > self._current_scale + 0.05:
                next_scale = preset
                break
        self.set_window_scale(next_scale, keep_center=True)

    def _connect_signals(self) -> None:
        self.mic_button.clicked.connect(self._on_mic_button_clicked)
        self.close_button.clicked.connect(self.request_clean_exit)
        self.setting_button.clicked.connect(self.toggle_settings_panel)

        self.settings_panel.microphone_selected.connect(self._on_microphone_selected)
        self.settings_panel.panel_closed.connect(self._on_settings_panel_closed)

        self.resize_button.scale_drag_started.connect(self._on_resize_drag_started)
        self.resize_button.scale_dragged.connect(self._on_resize_dragged)
        self.resize_button.scale_drag_finished.connect(self._on_resize_drag_finished)
        self.resize_button.cycle_scale_clicked.connect(self.cycle_window_scale)

        self._state_machine.state_changed.connect(self._on_state_changed)
        self._state_machine.listening_changed.connect(self._on_listening_changed)
        self._state_machine.microphone_error.connect(self._on_microphone_error)
        self._state_machine.transcript_updated.connect(self._on_transcript_updated)

    def show_with_fade_in(self, duration_ms: int = 200) -> None:
        """Reveal the Tamagotchi window smoothly (used after the startup splash completes)."""
        if duration_ms <= 0:
            self.setWindowOpacity(1.0)
            self.show()
            self.raise_()
            return
        self.setWindowOpacity(0.0)
        self.show()
        self.raise_()
        self._entrance_anim.stop()
        self._entrance_anim.setDuration(duration_ms)
        self._entrance_anim.start()

    def _on_entrance_opacity_changed(self, value: object) -> None:
        self.setWindowOpacity(float(value))

    def _position_initial_window(self) -> None:
        """Place widget comfortably near the bottom-right corner of the primary screen."""
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        margin_x = 48
        margin_y = 48
        target_x = max(avail.left(), avail.right() - self.width() - margin_x)
        target_y = max(avail.top(), avail.bottom() - self.height() - margin_y)
        self.move(target_x, target_y)

    def _on_mic_button_clicked(self) -> None:
        self._state_machine.toggle_listening()

    def _setting_button_global_rect(self) -> QRect:
        top_left = self.setting_button.mapToGlobal(QPoint(0, 0))
        return QRect(top_left, self.setting_button.size())

    def _side_buttons_global_rect(self) -> QRect:
        setting_rect = self._setting_button_global_rect()
        resize_rect = QRect(self.resize_button.mapToGlobal(QPoint(0, 0)), self.resize_button.size())
        return setting_rect.united(resize_rect)

    def _reposition_settings_panel(self) -> None:
        if self.settings_panel.isVisible():
            self.settings_panel.position_beside_buttons(
                self._side_buttons_global_rect(),
                window_scale=self._current_scale,
            )

    def _reposition_transcript_bubble(self) -> None:
        if self.transcript_bubble.isVisible():
            self.transcript_bubble.position_top_right(
                self.frameGeometry(),
                window_scale=self._current_scale,
            )

    def toggle_settings_panel(self) -> None:
        """Open or close the wooden-board Pixelify Sans microphone settings panel."""
        if self.settings_panel.isVisible():
            self.settings_panel.close_panel()
            return
        # If outside-click dismissal already closed the panel on mouse-press over the setting button,
        # skip re-opening on the matching mouse-release click.
        if (time.monotonic() - self.settings_panel.last_outside_close_monotonic) < 0.30:
            if (
                self._setting_button_global_rect()
                .adjusted(-6, -6, 6, 6)
                .contains(self.settings_panel.last_outside_close_pos)
            ):
                return
        self._reveal_resize_button()
        mics = list_input_microphones()
        self.settings_panel.open_beside_buttons(
            buttons_global_rect=self._side_buttons_global_rect(),
            options=mics,
            current_device=self._config.input_device,
            window_scale=self._current_scale,
        )

    def _on_microphone_selected(self, device_name: Optional[str]) -> None:
        self._state_machine.set_microphone(device_name)

    def _on_settings_panel_closed(self) -> None:
        if not self.underMouse():
            self._schedule_hide_resize_button()

    def _on_resize_drag_started(self) -> None:
        self._hover_hide_timer.stop()
        self.resize_button.set_drag_start_scale(self._current_scale)

    def _on_resize_dragged(self, proposed_scale: float) -> None:
        self.set_window_scale(proposed_scale, keep_center=False)

    def _on_resize_drag_finished(self) -> None:
        if not self.underMouse():
            self._hover_hide_timer.start()

    def _on_state_changed(self, new_state: str) -> None:
        pet_anim = self._assets.pet_animations.get(new_state)
        if pet_anim is not None:
            self.pet_layer.set_animation(pet_anim, crossfade=True)

        ind_pix = self._assets.indicators.get(new_state)
        if ind_pix is not None:
            self.indicator_layer.set_pixmap(ind_pix, crossfade=True)

        self.transcript_bubble.set_emotion(new_state)

    def _on_listening_changed(self, is_listening: bool) -> None:
        self.mic_button.set_sprites(
            self._assets.mic_on_button if is_listening else self._assets.mic_off_button
        )
        if not is_listening:
            self.transcript_bubble.clear_and_hide()

    def _on_transcript_updated(self, confirmed: str, provisional: str, is_final: bool) -> None:
        if not self._state_machine.is_listening:
            return
        self.transcript_bubble.set_emotion(self._state_machine.current_state)
        self.transcript_bubble.update_transcript(
            confirmed=confirmed,
            provisional=provisional,
            is_final=is_final,
            shell_global_rect=self.frameGeometry(),
            window_scale=self._current_scale,
        )

    def _on_microphone_error(self, message: str) -> None:
        # Keep green button visually OFF and log error clearly without crashing
        self.mic_button.set_sprites(self._assets.mic_off_button)
        logger.error("Microphone error: %s", message)

    def _is_opaque_shell_pixel(self, local_pos: QPoint) -> bool:
        """Check whether local_pos lies on an opaque Tamagotchi shell/screen pixel at any scale."""
        img = self._assets.shell_hit_image
        base_x = int(local_pos.x() / max(0.05, self._current_scale))
        base_y = int(local_pos.y() / max(0.05, self._current_scale))
        if 0 <= base_x < img.width() and 0 <= base_y < img.height():
            if img.pixelColor(base_x, base_y).alpha() > 10:
                return True
        return self.pet_layer.geometry().contains(local_pos)

    def _is_hovering_pet_area(self, local_pos: QPoint) -> bool:
        """True when cursor is over the pet silhouette or over the revealed hover buttons."""
        if self._is_opaque_shell_pixel(local_pos):
            return True
        if self.setting_button.is_revealed and self.setting_button.geometry().contains(local_pos):
            return True
        if self.resize_button.is_revealed and self.resize_button.geometry().contains(local_pos):
            return True
        if self.resize_button.is_revealed or self.setting_button.is_revealed:
            corridor = scale_rect((238, 258, 74, 84), self._current_scale)
            if corridor.contains(local_pos):
                return True
        return False

    def _reveal_resize_button(self) -> None:
        self._hover_hide_timer.stop()
        self.setting_button.show_on_hover()
        self.resize_button.show_on_hover()

    def _schedule_hide_resize_button(self) -> None:
        if self.resize_button.is_dragging or self.settings_panel.isVisible():
            return
        self._hover_hide_timer.start()

    def _on_hover_hide_timeout(self) -> None:
        if not self.resize_button.is_dragging and not self.settings_panel.isVisible():
            self.setting_button.hide_after_leave()
            self.resize_button.hide_after_leave()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched in (
            self.mic_button,
            self.close_button,
            self.setting_button,
            self.resize_button,
        ):
            if event.type() in (QEvent.Type.Enter, QEvent.Type.MouseMove):
                self._reveal_resize_button()
        return super().eventFilter(watched, event)

    def enterEvent(self, event: QEnterEvent) -> None:
        local_pt = event.position().toPoint()
        if self._is_hovering_pet_area(local_pt):
            self._reveal_resize_button()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._schedule_hide_resize_button()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            local_pt = event.position().toPoint()
            if self._is_opaque_shell_pixel(local_pt):
                self._reveal_resize_button()
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            # Unclamped global delta supports seamless multi-monitor dragging without snapping
            new_top_left = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_top_left)
            event.accept()
            return

        local_pt = event.position().toPoint()
        if self._is_hovering_pet_area(local_pt):
            self._reveal_resize_button()
        else:
            self._schedule_hide_resize_button()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            self._drag_offset = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._config.dev_mode:
            text = event.text()
            if text in DEV_KEY_TO_STATE:
                target_state = DEV_KEY_TO_STATE[text]
                logger.info("Dev shortcut [%s] -> triggering state '%s'", text, target_state)
                self._state_machine.trigger_manual_state(target_state)
                event.accept()
                return
            if event.key() in (Qt.Key.Key_M, Qt.Key.Key_Space):
                self.mic_button.animate_click_flash()
                self._state_machine.toggle_listening()
                event.accept()
                return
        super().keyPressEvent(event)

    def moveEvent(self, event: QMoveEvent) -> None:
        self._reposition_settings_panel()
        self._reposition_transcript_bubble()
        super().moveEvent(event)

    def request_clean_exit(self) -> None:
        """Stop audio capture, halt animation timers, and exit the Qt application cleanly."""
        if self._is_shutting_down:
            return
        self._is_shutting_down = True
        logger.info("Shutting down Chi-Chi Emotion Pet...")
        self._hover_hide_timer.stop()
        self._entrance_anim.stop()
        self.settings_panel.close()
        self.transcript_bubble.stop()
        self.transcript_bubble.close()
        self._state_machine.shutdown()
        self.shell_layer.stop()
        self.pet_layer.stop()
        self.indicator_layer.stop()
        self.setting_button.stop()
        self.resize_button.stop()
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._is_shutting_down:
            self._is_shutting_down = True
            self._hover_hide_timer.stop()
            self._entrance_anim.stop()
            self.settings_panel.close()
            self.transcript_bubble.stop()
            self.transcript_bubble.close()
            self._state_machine.shutdown()
            self.shell_layer.stop()
            self.pet_layer.stop()
            self.indicator_layer.stop()
            self.setting_button.stop()
            self.resize_button.stop()
        event.accept()

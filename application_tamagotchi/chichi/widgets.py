"""Custom zero-leak pixel-art widgets for animations, cross-fades, and tactile circular buttons."""

from __future__ import annotations

import html
import math
import sys
import time
from typing import List, Optional

from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QTimer,
    QVariantAnimation,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QHideEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from chichi.asset_loader import ButtonSprites, SpriteAnimation
from chichi.constants import (
    CHAT_BUBBLE_ANCHOR_POINT,
    CHAT_BUBBLE_BASE_SIZE,
    SETTINGS_PANEL_BASE_SIZE,
    STATE_CALM,
    STATE_CONFIDENT,
    STATE_EXCITED,
    STATE_IDLE,
    STATE_LOW_ENERGY,
    STATE_NERVOUS,
    STATE_TENSE,
)
from chichi.predictor import MicrophoneOption


def _prepare_crisp_painter(painter: QPainter) -> None:
    """Disable bilinear smoothing and anti-aliasing for sharp HiDPI/Retina pixel art."""
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)


class AnimatedSpriteWidget(QWidget):
    """
    Renders a looping SpriteAnimation and supports smooth app-level cross-fades (150–250ms)
    directly in paintEvent without QGraphicsOpacityEffect offscreen buffer allocations.
    """

    def __init__(
        self,
        animation: SpriteAnimation,
        transition_duration_ms: int = 200,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._current_anim: SpriteAnimation = animation
        self._current_frame_idx: int = 0

        self._outgoing_anim: Optional[SpriteAnimation] = None
        self._outgoing_frame_idx: int = 0
        self._fade_progress: float = 1.0

        self._transition_duration_ms = max(0, transition_duration_ms)

        # Single reusable frame timer for active animation
        self._frame_timer = QTimer(self)
        self._frame_timer.setSingleShot(True)
        self._frame_timer.timeout.connect(self._advance_current_frame)

        # Single reusable frame timer for outgoing animation while cross-fading
        self._outgoing_timer = QTimer(self)
        self._outgoing_timer.setSingleShot(True)
        self._outgoing_timer.timeout.connect(self._advance_outgoing_frame)

        # Single reusable QVariantAnimation for smooth opacity cross-fading
        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setStartValue(0.0)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.setDuration(self._transition_duration_ms)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._fade_anim.valueChanged.connect(self._on_fade_value_changed)
        self._fade_anim.finished.connect(self._on_fade_finished)

        self._schedule_next_current_frame()

    @property
    def is_crossfading(self) -> bool:
        return self._outgoing_anim is not None and self._fade_progress < 1.0

    @property
    def current_animation(self) -> SpriteAnimation:
        return self._current_anim

    @property
    def current_frame_index(self) -> int:
        return self._current_frame_idx

    def set_animation(self, new_animation: SpriteAnimation, crossfade: bool = True) -> None:
        """Switch to a new looping sprite animation with an optional smooth cross-fade."""
        if new_animation is self._current_anim:
            return

        if not crossfade or self._transition_duration_ms <= 0:
            self._fade_anim.stop()
            self._outgoing_timer.stop()
            self._outgoing_anim = None
            self._fade_progress = 1.0
            self._current_anim = new_animation
            self._current_frame_idx = 0
            self._schedule_next_current_frame()
            self.update()
            return

        # Promote current animation to outgoing so it continues looping smoothly while fading out
        self._outgoing_anim = self._current_anim
        self._outgoing_frame_idx = self._current_frame_idx
        self._schedule_next_outgoing_frame()

        self._current_anim = new_animation
        self._current_frame_idx = 0
        self._fade_progress = 0.0
        self._schedule_next_current_frame()

        self._fade_anim.stop()
        self._fade_anim.setDuration(self._transition_duration_ms)
        self._fade_anim.start()
        self.update()

    def stop(self) -> None:
        """Stop all internal timers cleanly on window shutdown."""
        self._frame_timer.stop()
        self._outgoing_timer.stop()
        self._fade_anim.stop()
        self._outgoing_anim = None

    def _schedule_next_current_frame(self) -> None:
        if self._current_anim.frame_count <= 1:
            self._frame_timer.stop()
            return
        delay = max(16, self._current_anim.frames[self._current_frame_idx].duration_ms)
        self._frame_timer.start(delay)

    def _schedule_next_outgoing_frame(self) -> None:
        if self._outgoing_anim is None or self._outgoing_anim.frame_count <= 1:
            self._outgoing_timer.stop()
            return
        delay = max(16, self._outgoing_anim.frames[self._outgoing_frame_idx].duration_ms)
        self._outgoing_timer.start(delay)

    def _advance_current_frame(self) -> None:
        if self._current_anim.frame_count > 0:
            self._current_frame_idx = (self._current_frame_idx + 1) % self._current_anim.frame_count
            self._schedule_next_current_frame()
            self.update()

    def _advance_outgoing_frame(self) -> None:
        if self._outgoing_anim is not None and self._outgoing_anim.frame_count > 0:
            self._outgoing_frame_idx = (self._outgoing_frame_idx + 1) % self._outgoing_anim.frame_count
            self._schedule_next_outgoing_frame()
            self.update()

    def _on_fade_value_changed(self, value: object) -> None:
        self._fade_progress = float(value)
        self.update()

    def _on_fade_finished(self) -> None:
        self._fade_progress = 1.0
        self._outgoing_timer.stop()
        self._outgoing_anim = None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        target = self.rect()

        if self._outgoing_anim is not None and self._fade_progress < 1.0:
            out_pix = self._outgoing_anim.frames[self._outgoing_frame_idx].pixmap
            painter.setOpacity(max(0.0, 1.0 - self._fade_progress))
            painter.drawPixmap(target, out_pix)

            in_pix = self._current_anim.frames[self._current_frame_idx].pixmap
            painter.setOpacity(min(1.0, self._fade_progress))
            painter.drawPixmap(target, in_pix)
        elif self._current_anim.frame_count > 0:
            painter.setOpacity(1.0)
            painter.drawPixmap(target, self._current_anim.frames[self._current_frame_idx].pixmap)

        painter.end()


class CrossFadePixmapWidget(QWidget):
    """
    Non-interactive static sprite display (Bottom-Left Emotion Indicator) with smooth
    app-level cross-fade (150–250ms) and zero QGraphicsOpacityEffect allocations.
    """

    def __init__(
        self,
        initial_pixmap: QPixmap,
        transition_duration_ms: int = 200,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._current_pixmap: QPixmap = initial_pixmap
        self._outgoing_pixmap: Optional[QPixmap] = None
        self._fade_progress: float = 1.0
        self._transition_duration_ms = max(0, transition_duration_ms)

        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setStartValue(0.0)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.setDuration(self._transition_duration_ms)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._fade_anim.valueChanged.connect(self._on_fade_value_changed)
        self._fade_anim.finished.connect(self._on_fade_finished)

    @property
    def is_crossfading(self) -> bool:
        return self._outgoing_pixmap is not None and self._fade_progress < 1.0

    def set_pixmap(self, pixmap: QPixmap, crossfade: bool = True) -> None:
        if pixmap.cacheKey() == self._current_pixmap.cacheKey():
            return

        if not crossfade or self._transition_duration_ms <= 0:
            self._fade_anim.stop()
            self._outgoing_pixmap = None
            self._fade_progress = 1.0
            self._current_pixmap = pixmap
            self.update()
            return

        self._outgoing_pixmap = self._current_pixmap
        self._current_pixmap = pixmap
        self._fade_progress = 0.0
        self._fade_anim.stop()
        self._fade_anim.setDuration(self._transition_duration_ms)
        self._fade_anim.start()
        self.update()

    def stop(self) -> None:
        self._fade_anim.stop()
        self._outgoing_pixmap = None

    def _on_fade_value_changed(self, value: object) -> None:
        self._fade_progress = float(value)
        self.update()

    def _on_fade_finished(self) -> None:
        self._fade_progress = 1.0
        self._outgoing_pixmap = None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        target = self.rect()

        if self._outgoing_pixmap is not None and self._fade_progress < 1.0:
            painter.setOpacity(max(0.0, 1.0 - self._fade_progress))
            painter.drawPixmap(target, self._outgoing_pixmap)
            painter.setOpacity(min(1.0, self._fade_progress))
            painter.drawPixmap(target, self._current_pixmap)
        else:
            painter.setOpacity(1.0)
            painter.drawPixmap(target, self._current_pixmap)

        painter.end()


class TactilePixelButton(QWidget):
    """
    Circular pixel-art button supporting active/inactive sprite sets and tactile pressed
    feedback on mouse-down / mouse-up. Clicks outside the circular button pass through to
    the parent window so surrounding Tamagotchi shell pixels remain draggable.
    """

    clicked = pyqtSignal()

    def __init__(
        self,
        sprites: ButtonSprites,
        hit_radius: float,
        tooltip: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        if tooltip:
            self.setToolTip(tooltip)

        self._sprites = sprites
        self._hit_radius = max(4.0, hit_radius)
        self._mouse_down_inside = False
        self._visually_pressed = False

        # Reusable timer for brief simulated press animation when triggered via keyboard
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._end_flash)

    @property
    def is_pressed(self) -> bool:
        return self._visually_pressed

    def set_sprites(self, sprites: ButtonSprites) -> None:
        self._sprites = sprites
        self.update()

    def set_hit_radius(self, hit_radius: float) -> None:
        self._hit_radius = max(4.0, hit_radius)

    def animate_click_flash(self, duration_ms: int = 110) -> None:
        """Play a brief tactile press visual when triggered programmatically (e.g., shortcut)."""
        self._visually_pressed = True
        self.update()
        self._flash_timer.start(max(30, duration_ms))

    def _end_flash(self) -> None:
        if not self._mouse_down_inside:
            self._visually_pressed = False
            self.update()

    def is_point_inside_button(self, pos: QPointF) -> bool:
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        return math.hypot(pos.x() - cx, pos.y() - cy) <= self._hit_radius

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.is_point_inside_button(event.position()):
            self._mouse_down_inside = True
            self._visually_pressed = True
            self.update()
            event.accept()
            return
        # Pass click outside circle up to TamagotchiWindow for smooth shell dragging
        event.ignore()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        inside = self.is_point_inside_button(event.position())
        if self._mouse_down_inside:
            if inside != self._visually_pressed:
                self._visually_pressed = inside
                self.update()
            event.accept()
            return

        self.setCursor(
            Qt.CursorShape.PointingHandCursor if inside else Qt.CursorShape.ArrowCursor
        )
        event.ignore()

    def leaveEvent(self, event: object) -> None:
        if not self._mouse_down_inside:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._mouse_down_inside:
            was_inside = self.is_point_inside_button(event.position())
            self._mouse_down_inside = False
            self._visually_pressed = False
            self.update()
            event.accept()
            if was_inside:
                self.clicked.emit()
            return
        event.ignore()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        pixmap = self._sprites.pressed if self._visually_pressed else self._sprites.normal
        painter.drawPixmap(self.rect(), pixmap)
        painter.end()


class HoverResizeButton(QWidget):
    """
    Hover-only pixel-art resize button positioned at the bottom-right rim of Chi-Chi.

    - Hidden by default; fades in smoothly only while the user hovers the Tamagotchi.
    - Dragging scales the Tamagotchi smoothly in real time (`scale_dragged`).
    - Clicking without dragging steps through convenient size presets (`cycle_scale_clicked`).
    """

    scale_drag_started = pyqtSignal()
    scale_dragged = pyqtSignal(float)
    scale_drag_finished = pyqtSignal()
    cycle_scale_clicked = pyqtSignal()

    # Reference diagonal span in base coordinates so bottom-right handle tracks the cursor 1:1
    _DRAG_REFERENCE_SPAN: float = 290.0

    def __init__(
        self,
        sprites: ButtonSprites,
        hit_radius: float,
        fade_duration_ms: int = 120,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setToolTip("Drag to resize Chi-Chi (or click to cycle size)")

        self._sprites = sprites
        self._hit_radius = max(4.0, hit_radius)
        self._visually_pressed = False
        self._is_dragging = False
        self._did_drag_move = False
        self._press_global = QPointF()
        self._drag_start_scale: float = 1.0

        self._target_visible = False
        self._opacity: float = 0.0

        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setDuration(max(0, fade_duration_ms))
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._fade_anim.valueChanged.connect(self._on_fade_value_changed)
        self._fade_anim.finished.connect(self._on_fade_finished)

        self.hide()

    @property
    def is_dragging(self) -> bool:
        return self._is_dragging

    @property
    def is_pressed(self) -> bool:
        return self._visually_pressed

    @property
    def is_revealed(self) -> bool:
        return self._target_visible

    @property
    def current_opacity(self) -> float:
        return self._opacity

    def set_hit_radius(self, hit_radius: float) -> None:
        self._hit_radius = max(4.0, hit_radius)

    def set_drag_start_scale(self, scale: float) -> None:
        self._drag_start_scale = scale

    def show_on_hover(self) -> None:
        """Reveal the resize button smoothly when the user hovers over the pet."""
        if self._target_visible and self.isVisible():
            return
        self._target_visible = True
        if not self.isVisible():
            self.show()
            self.raise_()
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self._opacity)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.start()
        self.update()

    def hide_after_leave(self, immediate: bool = False) -> None:
        """Fade out and hide the resize button when the cursor leaves the pet."""
        if self._is_dragging:
            return
        if not self._target_visible and not self.isVisible():
            return
        self._target_visible = False
        self._fade_anim.stop()
        if immediate:
            self._opacity = 0.0
            self.hide()
            return
        self._fade_anim.setStartValue(self._opacity)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def stop(self) -> None:
        self._fade_anim.stop()

    def _on_fade_value_changed(self, value: object) -> None:
        self._opacity = float(value)
        self.update()

    def _on_fade_finished(self) -> None:
        if not self._target_visible and self._opacity <= 0.01:
            self._opacity = 0.0
            self.hide()

    def is_point_inside_button(self, pos: QPointF) -> bool:
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        return math.hypot(pos.x() - cx, pos.y() - cy) <= self._hit_radius

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._target_visible
            and self.is_point_inside_button(event.position())
        ):
            self._is_dragging = True
            self._did_drag_move = False
            self._visually_pressed = True
            self._press_global = event.globalPosition()
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            self.scale_drag_started.emit()
            self.update()
            event.accept()
            return
        event.ignore()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._is_dragging:
            delta = event.globalPosition() - self._press_global
            if math.hypot(delta.x(), delta.y()) > 3.0:
                self._did_drag_move = True
            if self._did_drag_move:
                diag_delta = (delta.x() + delta.y()) / 2.0
                proposed_scale = self._drag_start_scale + (diag_delta / self._DRAG_REFERENCE_SPAN)
                self.scale_dragged.emit(proposed_scale)
            event.accept()
            return

        inside = self.is_point_inside_button(event.position())
        self.setCursor(
            Qt.CursorShape.SizeFDiagCursor if inside else Qt.CursorShape.ArrowCursor
        )
        event.ignore()

    def leaveEvent(self, event: object) -> None:
        if not self._is_dragging:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._is_dragging:
            was_drag = self._did_drag_move
            inside = self.is_point_inside_button(event.position())
            self._is_dragging = False
            self._did_drag_move = False
            self._visually_pressed = False
            self.update()
            event.accept()
            if was_drag:
                self.scale_drag_finished.emit()
            elif inside:
                self.cycle_scale_clicked.emit()
            return
        event.ignore()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._opacity <= 0.005:
            return
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        painter.setOpacity(min(1.0, max(0.0, self._opacity)))
        pixmap = self._sprites.pressed if self._visually_pressed else self._sprites.normal
        painter.drawPixmap(self.rect(), pixmap)
        painter.end()


class HoverActionButton(QWidget):
    """
    Hover-only circular pixel-art action button (used for the Setting button above Resize).
    Fades in smoothly on Tamagotchi hover and plays tactile press/release sprites.
    """

    clicked = pyqtSignal()

    def __init__(
        self,
        sprites: ButtonSprites,
        hit_radius: float,
        tooltip: str = "",
        fade_duration_ms: int = 120,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        if tooltip:
            self.setToolTip(tooltip)

        self._sprites = sprites
        self._hit_radius = max(4.0, hit_radius)
        self._mouse_down_inside = False
        self._visually_pressed = False
        self._target_visible = False
        self._opacity: float = 0.0

        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setDuration(max(0, fade_duration_ms))
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._fade_anim.valueChanged.connect(self._on_fade_value_changed)
        self._fade_anim.finished.connect(self._on_fade_finished)

        self.hide()

    @property
    def is_pressed(self) -> bool:
        return self._visually_pressed

    @property
    def is_revealed(self) -> bool:
        return self._target_visible

    @property
    def current_opacity(self) -> float:
        return self._opacity

    def set_hit_radius(self, hit_radius: float) -> None:
        self._hit_radius = max(4.0, hit_radius)

    def show_on_hover(self) -> None:
        if self._target_visible and self.isVisible():
            return
        self._target_visible = True
        if not self.isVisible():
            self.show()
            self.raise_()
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self._opacity)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.start()
        self.update()

    def hide_after_leave(self, immediate: bool = False) -> None:
        if not self._target_visible and not self.isVisible():
            return
        self._target_visible = False
        self._fade_anim.stop()
        if immediate:
            self._opacity = 0.0
            self.hide()
            return
        self._fade_anim.setStartValue(self._opacity)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def stop(self) -> None:
        self._fade_anim.stop()

    def _on_fade_value_changed(self, value: object) -> None:
        self._opacity = float(value)
        self.update()

    def _on_fade_finished(self) -> None:
        if not self._target_visible and self._opacity <= 0.01:
            self._opacity = 0.0
            self.hide()

    def is_point_inside_button(self, pos: QPointF) -> bool:
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        return math.hypot(pos.x() - cx, pos.y() - cy) <= self._hit_radius

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._target_visible
            and self.is_point_inside_button(event.position())
        ):
            self._mouse_down_inside = True
            self._visually_pressed = True
            self.update()
            event.accept()
            return
        event.ignore()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        inside = self.is_point_inside_button(event.position())
        if self._mouse_down_inside:
            if inside != self._visually_pressed:
                self._visually_pressed = inside
                self.update()
            event.accept()
            return
        self.setCursor(
            Qt.CursorShape.PointingHandCursor if inside else Qt.CursorShape.ArrowCursor
        )
        event.ignore()

    def leaveEvent(self, event: object) -> None:
        if not self._mouse_down_inside:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._mouse_down_inside:
            was_inside = self.is_point_inside_button(event.position())
            self._mouse_down_inside = False
            self._visually_pressed = False
            self.update()
            event.accept()
            if was_inside:
                self.clicked.emit()
            return
        event.ignore()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._opacity <= 0.005:
            return
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        painter.setOpacity(min(1.0, max(0.0, self._opacity)))
        pixmap = self._sprites.pressed if self._visually_pressed else self._sprites.normal
        painter.drawPixmap(self.rect(), pixmap)
        painter.end()


class _PixelComboBox(QComboBox):
    """QComboBox that paints a crisp pixel-art downward arrow inside the right gold drop-down button."""

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        drop_w = 22
        cx = self.width() - (drop_w // 2) - 1
        cy = self.height() // 2
        arrow_color = QColor(46, 34, 37, 255)
        # 3-row stepped pixel triangle (width 7 -> 5 -> 3 -> 1)
        for row, half_w in enumerate((3, 2, 1, 0)):
            y = cy - 2 + row
            painter.fillRect(QRect(cx - half_w, y, half_w * 2 + 1, 1), arrow_color)
        painter.end()


class _ShadowedPixelLabel(QLabel):
    """Pixelify Sans label with a crisp 1px dark-wood pixel drop shadow for high contrast on wood planks."""

    def __init__(
        self,
        text: str = "",
        text_color: QColor = QColor(255, 248, 228),
        shadow_color: QColor = QColor(42, 22, 10),
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(text, parent)
        self._text_color = text_color
        self._shadow_color = shadow_color
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        painter.setFont(self.font())
        align = int(self.alignment())
        rect = self.rect()
        painter.setPen(self._shadow_color)
        painter.drawText(rect.translated(1, 1), align, self.text())
        painter.setPen(self._text_color)
        painter.drawText(rect, align, self.text())
        painter.end()


class MicSettingsPanel(QWidget):
    """
    Frameless pixel-art wooden signboard panel (`assets/misc/wooden_board.png`) rendered
    above the Tamagotchi shell with Pixelify Sans typography for choosing Chi-Chi's microphone.

    Closes when the [X] button is pressed, Escape is pressed, or the user clicks outside the panel.
    """

    microphone_selected = pyqtSignal(object)
    panel_closed = pyqtSignal()

    def __init__(
        self,
        board_image: QImage,
        font_family: str = "Pixelify Sans",
        parent: Optional[QWidget] = None,
    ) -> None:
        flags = (
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
        )
        super().__init__(parent, flags)
        self._board_image = board_image
        self._font_family = font_family
        self._panel_scale: float = 1.0
        self._updating_items = False
        self._filter_installed = False
        self._was_activated = False
        self.last_outside_close_monotonic: float = 0.0
        self.last_outside_close_pos: QPoint = QPoint(-99999, -99999)

        self.setWindowTitle("Chi-Chi Microphone Settings")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._root_layout = QVBoxLayout(self)
        self._root_layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self.title_label = _ShadowedPixelLabel(
            "MICROPHONE",
            text_color=QColor(255, 248, 228),
            shadow_color=QColor(42, 22, 10),
            parent=self,
        )
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)

        self.close_btn = QPushButton("X", self)
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.setToolTip("Close settings")
        self.close_btn.clicked.connect(self.close_panel)

        header.addWidget(self.title_label, 1)
        header.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.mic_combo = _PixelComboBox(self)
        self.mic_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mic_combo.currentIndexChanged.connect(self._on_combo_index_changed)

        self.status_label = _ShadowedPixelLabel(
            "Active: System Default",
            text_color=QColor(255, 241, 206),
            shadow_color=QColor(42, 22, 10),
            parent=self,
        )
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)

        self._root_layout.addStretch(1)
        self._root_layout.addLayout(header)
        self._root_layout.addWidget(self.mic_combo)
        self._root_layout.addWidget(self.status_label)
        self._root_layout.addStretch(1)

        self.apply_scale(1.0)
        self.hide()

    @property
    def font_family(self) -> str:
        return self._font_family

    @property
    def selected_microphone(self) -> Optional[str]:
        data = self.mic_combo.currentData()
        return str(data) if isinstance(data, str) and data else None

    def apply_scale(self, window_scale: float) -> None:
        """Scale the wooden board and Pixelify Sans typography comfortably with Chi-Chi."""
        eff = max(0.92, min(1.65, float(window_scale)))
        self._panel_scale = eff
        w = int(round(SETTINGS_PANEL_BASE_SIZE[0] * eff))
        h = int(round(SETTINGS_PANEL_BASE_SIZE[1] * eff))
        self.setFixedSize(w, h)
        self._update_interior_margins()

        title_px = max(13, int(round(15 * eff)))
        body_px = max(11, int(round(12 * eff)))
        small_px = max(10, int(round(11 * eff)))

        title_font = QFont(self._font_family)
        title_font.setPixelSize(title_px)
        title_font.setWeight(QFont.Weight.Bold)
        self.title_label.setFont(title_font)
        self.title_label.setFixedHeight(title_px + 6)

        body_font = QFont(self._font_family)
        body_font.setPixelSize(body_px)
        self.mic_combo.setFont(body_font)
        self.mic_combo.view().setFont(body_font)

        close_font = QFont(self._font_family)
        close_font.setPixelSize(small_px)
        close_font.setWeight(QFont.Weight.Bold)
        self.close_btn.setFont(close_font)
        btn_side = max(20, int(round(22 * eff)))
        self.close_btn.setFixedSize(btn_side, btn_side)

        status_font = QFont(self._font_family)
        status_font.setPixelSize(small_px)
        self.status_label.setFont(status_font)
        self.status_label.setFixedHeight(small_px + 6)

        combo_h = max(26, int(round(28 * eff)))
        self.mic_combo.setFixedHeight(combo_h)

        fam_css = self._font_family.replace('"', "")
        self.close_btn.setStyleSheet(
            f"""
            QPushButton {{
                background-color: #D95343;
                color: #FFF8E6;
                border: 2px solid #2B160A;
                border-radius: 0px;
                padding: 0px;
                font-family: "{fam_css}";
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: #EC6A59;
            }}
            QPushButton:pressed {{
                background-color: #B23D2F;
            }}
            """
        )
        self.mic_combo.setStyleSheet(
            f"""
            QComboBox {{
                background-color: #FFF7E2;
                color: #2B160A;
                border: 2px solid #2B160A;
                border-radius: 0px;
                padding: 2px 6px;
                font-family: "{fam_css}";
            }}
            QComboBox:hover {{
                border: 2px solid #2B160A;
                background-color: #FFFDF4;
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 22px;
                border-left: 2px solid #2B160A;
                background-color: #E7AF4B;
            }}
            QComboBox QAbstractItemView {{
                background-color: #FFF7E2;
                color: #2B160A;
                border: 2px solid #2B160A;
                selection-background-color: #E7AF4B;
                selection-color: #2B160A;
                outline: 0px;
                padding: 2px;
                font-family: "{fam_css}";
            }}
            """
        )
        self._refresh_status_text()

    def _update_interior_margins(self) -> None:
        # Clear all 4 corner nails on the wooden board cleanly
        w, h = self.width(), self.height()
        pad_x = max(18, int(round(w * 0.095)))
        pad_y = max(16, int(round(h * 0.135)))
        self._root_layout.setContentsMargins(pad_x, pad_y, pad_x, pad_y)

    def populate_microphones(
        self,
        options: List[MicrophoneOption],
        current_device: Optional[str],
    ) -> None:
        """Populate microphone dropdown while preserving or matching `current_device`."""
        self._updating_items = True
        try:
            self.mic_combo.clear()
            selected_idx = 0
            target_low = (
                current_device.strip().lower()
                if isinstance(current_device, str) and current_device.strip()
                else ""
            )

            fm = QFontMetrics(self.mic_combo.font())
            widest_px = self.width()

            for i, opt in enumerate(options):
                data_val = None if opt.index is None else opt.name
                self.mic_combo.addItem(opt.name, userData=data_val)
                tip = f"{opt.name} ({opt.hostapi})" if opt.hostapi else opt.name
                self.mic_combo.setItemData(i, tip, Qt.ItemDataRole.ToolTipRole)
                widest_px = max(widest_px, fm.horizontalAdvance(opt.name) + 42)
                if target_low and opt.index is not None:
                    opt_low = opt.name.lower()
                    if opt_low == target_low or target_low in opt_low or opt_low.startswith(target_low):
                        selected_idx = i

            if target_low and selected_idx == 0 and current_device:
                label = f"{current_device} (disconnected)"
                self.mic_combo.addItem(label, userData=current_device)
                selected_idx = self.mic_combo.count() - 1
                widest_px = max(widest_px, fm.horizontalAdvance(label) + 42)

            self.mic_combo.view().setMinimumWidth(min(440, widest_px))
            self.mic_combo.setCurrentIndex(selected_idx)
        finally:
            self._updating_items = False
        self._refresh_status_text()

    def position_beside_buttons(
        self,
        buttons_global_rect: QRect,
        window_scale: float = 1.0,
    ) -> None:
        """
        Place the wooden board to the right side of the Setting and Resize buttons while
        clamping inside monitor bounds and keeping it stacked above the Tamagotchi shell.
        """
        w, h = self.width(), self.height()
        screen = QGuiApplication.screenAt(buttons_global_rect.center()) or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else QRect(-4000, -4000, 8000, 8000)

        gap = max(6, int(round(8 * window_scale)))
        target_x = buttons_global_rect.right() + gap
        target_x = max(avail.left() + 6, min(avail.right() - w - 6, target_x))

        # Align board bottom cleanly alongside the resize button / bottom rim of the shell
        target_y = buttons_global_rect.bottom() - h + int(round(8 * window_scale))
        target_y = max(avail.top() + 6, min(avail.bottom() - h - 6, target_y))

        self.move(QPoint(target_x, target_y))
        if self.isVisible():
            self.raise_()

    def _install_outside_click_filter(self) -> None:
        if not self._filter_installed:
            app = QApplication.instance()
            if app is not None:
                app.installEventFilter(self)
                self._filter_installed = True

    def _remove_outside_click_filter(self) -> None:
        if self._filter_installed:
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
            self._filter_installed = False

    def open_beside_buttons(
        self,
        buttons_global_rect: QRect,
        options: List[MicrophoneOption],
        current_device: Optional[str],
        window_scale: float = 1.0,
    ) -> None:
        self._was_activated = False
        self.apply_scale(window_scale)
        self.populate_microphones(options, current_device)
        self.position_beside_buttons(buttons_global_rect, window_scale)
        self._install_outside_click_filter()
        self.show()
        self.raise_()
        self.activateWindow()

    def close_panel(self) -> None:
        self._remove_outside_click_filter()
        self._was_activated = False
        if self.isVisible():
            self.hide()
            self.panel_closed.emit()

    def hideEvent(self, event: QHideEvent) -> None:
        self._remove_outside_click_filter()
        super().hideEvent(event)

    def _is_global_point_inside_panel_or_popup(self, global_pt: QPoint) -> bool:
        if self.frameGeometry().contains(global_pt):
            return True
        popup_view = self.mic_combo.view()
        if popup_view is not None and popup_view.isVisible():
            popup_win = popup_view.window()
            if popup_win is not None and popup_win.frameGeometry().contains(global_pt):
                return True
        active_popup = QApplication.activePopupWidget()
        if active_popup is not None and active_popup.frameGeometry().contains(global_pt):
            return True
        return False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            self.isVisible()
            and event.type() == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
        ):
            global_pt = event.globalPosition().toPoint()
            if not self._is_global_point_inside_panel_or_popup(global_pt):
                self.last_outside_close_monotonic = time.monotonic()
                self.last_outside_close_pos = global_pt
                self.close_panel()
        return super().eventFilter(watched, event)

    def event(self, event: QEvent) -> bool:
        etype = event.type()
        if etype == QEvent.Type.WindowActivate:
            self._was_activated = True
        elif etype == QEvent.Type.WindowDeactivate and self._was_activated and self.isVisible():
            QTimer.singleShot(0, self._check_deactivated_outside)
        return super().event(event)

    def _check_deactivated_outside(self) -> None:
        if not self.isVisible() or not self._was_activated:
            return
        popup_view = self.mic_combo.view()
        if popup_view is not None and popup_view.isVisible():
            return
        if QApplication.activePopupWidget() is not None:
            return
        if QApplication.activeWindow() is self:
            return
        self.last_outside_close_monotonic = time.monotonic()
        self.close_panel()

    def _on_combo_index_changed(self, index: int) -> None:
        if self._updating_items or index < 0:
            return
        chosen = self.selected_microphone
        self._refresh_status_text()
        self.microphone_selected.emit(chosen)

    def _refresh_status_text(self) -> None:
        label = self.mic_combo.currentText() or "System Default"
        prefix = "Active: "
        avail_w = max(80, self.width() - int(round(self.width() * 0.21)))
        fm = QFontMetrics(self.status_label.font())
        elided = fm.elidedText(prefix + label, Qt.TextElideMode.ElideRight, avail_w)
        self.status_label.setText(elided)
        self.mic_combo.setToolTip(label)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close_panel()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        painter.drawImage(self.rect(), self._board_image)
        painter.end()


_EMOTION_BADGE_META = {
    STATE_IDLE: ("IDLE", "#DCE8FA"),
    STATE_CALM: ("CALM", "#C9EFE2"),
    STATE_CONFIDENT: ("CONFIDENT", "#FCE0A2"),
    STATE_EXCITED: ("EXCITED", "#FFD0DC"),
    STATE_LOW_ENERGY: ("LOW ENERGY", "#E0E4EA"),
    STATE_NERVOUS: ("NERVOUS", "#CBE6FC"),
    STATE_TENSE: ("TENSE", "#FAC6C6"),
}


class TranscriptBubble(QWidget):
    """
    Frameless pixel-art speech bubble (`assets/misc/chat_bubble.png`) positioned on the
    top-right of Chi-Chi as if the Tamagotchi is speaking live transcribed words, with
    the current detected emotion displayed in the bottom-right corner.
    """

    def __init__(
        self,
        bubble_image: QImage,
        font_family: str = "Pixelify Sans",
        hold_seconds: float = 4.5,
        parent: Optional[QWidget] = None,
    ) -> None:
        flags = (
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
            | Qt.WindowType.WindowTransparentForInput
        )
        super().__init__(parent, flags)
        self._bubble_image = bubble_image
        self._font_family = font_family
        self._tail_on_right = False
        self._raw_confirmed: str = ""
        self._raw_provisional: str = ""
        self._current_emotion: str = STATE_IDLE
        self._max_chars: int = 66

        self.setWindowTitle("Chi-Chi Speech Bubble")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        if sys.platform == "darwin":
            self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow, True)

        self._layout = QVBoxLayout(self)
        self._layout.setSpacing(3)

        self.text_label = QLabel("", self)
        self.text_label.setWordWrap(True)
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.text_label.setTextFormat(Qt.TextFormat.RichText)
        self._layout.addWidget(self.text_label, 1)

        self.emotion_label = QLabel("IDLE", self)
        self.emotion_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(
            self.emotion_label,
            0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        )

        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.setInterval(max(1000, int(round(hold_seconds * 1000))))
        self._hold_timer.timeout.connect(self._start_fade_out)

        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setDuration(180)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._fade_anim.valueChanged.connect(self._on_opacity_changed)
        self._fade_anim.finished.connect(self._on_fade_finished)
        self._fading_out = False

        self.apply_scale(1.0)
        self.hide()

    @property
    def current_text(self) -> str:
        if self._raw_confirmed and self._raw_provisional:
            return f"{self._raw_confirmed} {self._raw_provisional}".strip()
        return (self._raw_confirmed or self._raw_provisional).strip()

    @property
    def current_emotion(self) -> str:
        return self._current_emotion

    def set_emotion(self, state: str) -> None:
        """Update the corner emotion badge inside the speech bubble."""
        self._current_emotion = state
        self._refresh_emotion_badge()

    def _refresh_emotion_badge(self) -> None:
        label, bg_hex = _EMOTION_BADGE_META.get(
            self._current_emotion,
            (self._current_emotion.replace("_", " ").upper(), "#EFE6D2"),
        )
        self.emotion_label.setText(label)
        fam_css = self._font_family.replace('"', "")
        self.emotion_label.setStyleSheet(
            f"""
            QLabel {{
                background-color: {bg_hex};
                color: #2E2225;
                border: 1px solid #2E2225;
                border-radius: 0px;
                padding: 1px 5px;
                font-family: "{fam_css}";
                font-weight: bold;
            }}
            """
        )

    def apply_scale(self, window_scale: float) -> None:
        eff = max(0.88, min(1.65, float(window_scale)))
        w = int(round(CHAT_BUBBLE_BASE_SIZE[0] * eff))
        h = int(round(CHAT_BUBBLE_BASE_SIZE[1] * eff))
        self.setFixedSize(w, h)
        self._update_bubble_margins()

        font_px = max(12, int(round(13 * eff)))
        font = QFont(self._font_family)
        font.setPixelSize(font_px)
        self.text_label.setFont(font)
        fam_css = self._font_family.replace('"', "")
        self.text_label.setStyleSheet(
            f'color: #2E2225; background: transparent; font-family: "{fam_css}";'
        )

        badge_px = max(9, int(round(10 * eff)))
        badge_font = QFont(self._font_family)
        badge_font.setPixelSize(badge_px)
        badge_font.setWeight(QFont.Weight.Bold)
        self.emotion_label.setFont(badge_font)
        self._refresh_emotion_badge()
        self._render_label_html()

    def _update_bubble_margins(self) -> None:
        # Safe cream interior inside misc/chat_bubble.png (cream spans x=12%..97.5%, y=5%..90%)
        w, h = self.width(), self.height()
        tail_side_pad = max(28, int(round(w * 0.175)))
        far_side_pad = max(14, int(round(w * 0.075)))
        top_pad = max(10, int(round(h * 0.12)))
        bot_pad = max(14, int(round(h * 0.15)))
        if self._tail_on_right:
            self._layout.setContentsMargins(far_side_pad, top_pad, tail_side_pad, bot_pad)
        else:
            self._layout.setContentsMargins(tail_side_pad, top_pad, far_side_pad, bot_pad)

    def position_top_right(self, shell_global_rect: QRect, window_scale: float = 1.0) -> None:
        """
        Place chat_bubble.png on the top-right of the Tamagotchi with its left pointer tail
        (at x=0, y=76%) aimed right at Chi-Chi's top-right rim, as if Chi-Chi is speaking.
        """
        w, h = self.width(), self.height()
        screen = QGuiApplication.screenAt(shell_global_rect.center()) or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else QRect(-4000, -4000, 8000, 8000)

        anchor_x = shell_global_rect.left() + int(round(CHAT_BUBBLE_ANCHOR_POINT[0] * window_scale))
        anchor_y = shell_global_rect.top() + int(round(CHAT_BUBBLE_ANCHOR_POINT[1] * window_scale))

        desired_x = anchor_x
        target_x = max(avail.left() + 6, min(avail.right() - w - 6, desired_x))

        # Only mirror tail to right edge if monitor right edge pushed bubble onto Chi-Chi's left side
        tail_on_right = (target_x + (w // 2)) < shell_global_rect.center().x()
        if tail_on_right != self._tail_on_right:
            self._tail_on_right = tail_on_right
            self._update_bubble_margins()
            self.update()

        # Align the pointer tail tip (at y ~= 76% of bubble height) with anchor_y
        desired_y = anchor_y - int(round(h * 0.76))
        target_y = max(avail.top() + 6, min(avail.bottom() - h - 6, desired_y))
        self.move(QPoint(target_x, target_y))
        if self.isVisible():
            self.raise_()

    def update_transcript(
        self,
        confirmed: str,
        provisional: str,
        is_final: bool,
        shell_global_rect: QRect,
        window_scale: float = 1.0,
    ) -> None:
        confirmed = confirmed.strip()
        provisional = "" if is_final else provisional.strip()
        if not confirmed and not provisional:
            return

        self._raw_confirmed = confirmed
        self._raw_provisional = provisional
        self._render_label_html()
        self.position_top_right(shell_global_rect, window_scale)

        self._fade_anim.stop()
        self._fading_out = False
        self.setWindowOpacity(1.0)
        if not self.isVisible():
            self.show()
        self.raise_()
        self._hold_timer.start()

    def clear_and_hide(self) -> None:
        self._hold_timer.stop()
        self._fade_anim.stop()
        self._fading_out = False
        self._raw_confirmed = ""
        self._raw_provisional = ""
        self.text_label.setText("")
        self.hide()

    def stop(self) -> None:
        self.clear_and_hide()

    def _trim_tail_words(self, confirmed: str, provisional: str) -> tuple[str, str]:
        combined = f"{confirmed} {provisional}".strip()
        if len(combined) <= self._max_chars:
            return confirmed, provisional
        # Keep the newest trailing words so live continuous speech always fits inside the bubble
        words = combined.split()
        kept: List[str] = []
        total = 0
        for w in reversed(words):
            add = len(w) + (1 if kept else 0)
            if total + add > self._max_chars - 2 and kept:
                break
            kept.append(w)
            total += add
        kept.reverse()
        prov_words = provisional.split() if provisional else []
        n_prov = min(len(prov_words), len(kept))
        if n_prov > 0:
            c_part = " ".join(kept[:-n_prov]).strip()
            p_part = " ".join(kept[-n_prov:]).strip()
        else:
            c_part = " ".join(kept).strip()
            p_part = ""
        prefix = "... "
        if c_part:
            c_part = prefix + c_part
        elif p_part:
            p_part = prefix + p_part
        return c_part, p_part

    def _render_label_html(self) -> None:
        c_text, p_text = self._trim_tail_words(self._raw_confirmed, self._raw_provisional)
        if not c_text and not p_text:
            self.text_label.setText("")
            return
        parts: List[str] = []
        if c_text:
            parts.append(f'<span style="color:#2E2225;">{html.escape(c_text)}</span>')
        if p_text:
            parts.append(f'<span style="color:#755E56;">{html.escape(p_text)}</span>')
        self.text_label.setText(" ".join(parts))

    def _start_fade_out(self) -> None:
        if not self.isVisible():
            return
        self._fading_out = True
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self.windowOpacity())
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_opacity_changed(self, value: object) -> None:
        self.setWindowOpacity(float(value))

    def _on_fade_finished(self) -> None:
        if self._fading_out:
            self.clear_and_hide()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        _prepare_crisp_painter(painter)
        img = self._bubble_image
        if self._tail_on_right:
            img = (
                img.flipped(Qt.Orientation.Horizontal)
                if hasattr(img, "flipped")
                else img.mirrored(True, False)
            )
        painter.drawImage(self.rect(), img)
        painter.end()

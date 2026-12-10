"""Custom zero-leak pixel-art widgets for animations, cross-fades, and tactile circular buttons."""

from __future__ import annotations

import math
from typing import Optional

from PyQt6.QtCore import (
    QEasingCurve,
    QPointF,
    QTimer,
    QVariantAnimation,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import QMouseEvent, QPainter, QPaintEvent, QPixmap
from PyQt6.QtWidgets import QWidget

from chichi.asset_loader import ButtonSprites, SpriteAnimation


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

"""Frameless, transparent, pixel-art animated splash screen for Chi-Chi startup."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QEasingCurve, QTimer, QVariantAnimation, Qt, pyqtSignal
from PyQt6.QtGui import (
    QCloseEvent,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
)
from PyQt6.QtWidgets import QWidget

from chichi.asset_loader import SpriteAnimation
from chichi.constants import BASE_WINDOW_SIZE


class SplashScreenWindow(QWidget):
    """
    Plays the one-shot pixel-art hatching splash (`assets/splash/splash.gif`) in a
    frameless, transparent, always-on-top window centered on screen, then smoothly
    fades out and emits `finished` to hand off to the main Tamagotchi window.
    """

    finished = pyqtSignal()

    def __init__(
        self,
        animation: SpriteAnimation,
        app_icon: Optional[QIcon] = None,
        scale: float = 1.0,
        fade_out_ms: int = 240,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._animation = animation
        self._frame_idx = 0
        self._opacity = 1.0
        self._is_fading_out = False
        self._has_finished = False

        self.setWindowTitle("Chi-Chi Emotion Pet")
        if app_icon is not None and not app_icon.isNull():
            self.setWindowIcon(app_icon)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        win_w = max(64, int(round(BASE_WINDOW_SIZE[0] * scale)))
        win_h = max(64, int(round(BASE_WINDOW_SIZE[1] * scale)))
        self.setFixedSize(win_w, win_h)
        self._center_on_primary_screen()

        self._frame_timer = QTimer(self)
        self._frame_timer.setSingleShot(True)
        self._frame_timer.timeout.connect(self._advance_frame)

        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setStartValue(1.0)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.setDuration(max(0, fade_out_ms))
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._fade_anim.valueChanged.connect(self._on_fade_value_changed)
        self._fade_anim.finished.connect(self._on_fade_finished)

    @property
    def current_frame_index(self) -> int:
        return self._frame_idx

    @property
    def is_fading_out(self) -> bool:
        return self._is_fading_out

    def _center_on_primary_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        center = avail.center()
        self.move(center.x() - self.width() // 2, center.y() - self.height() // 2)

    def start(self) -> None:
        """Show the splash window and begin one-shot frame playback."""
        self._frame_idx = 0
        self._opacity = 1.0
        self._is_fading_out = False
        self._has_finished = False
        self.show()
        self.raise_()

        if self._animation.frame_count <= 0:
            self._begin_fade_out()
            return

        first_delay = max(16, self._animation.frames[0].duration_ms)
        self._frame_timer.start(first_delay)
        self.update()

    def skip(self) -> None:
        """Immediately transition into the smooth fade-out handoff."""
        self._frame_timer.stop()
        self._begin_fade_out()

    def stop(self) -> None:
        """Halt internal timers without emitting finished (for early exit/SIGINT)."""
        self._frame_timer.stop()
        self._fade_anim.stop()
        self._has_finished = True

    def _advance_frame(self) -> None:
        if self._is_fading_out or self._has_finished:
            return
        next_idx = self._frame_idx + 1
        if next_idx >= self._animation.frame_count:
            self._begin_fade_out()
            return

        self._frame_idx = next_idx
        delay = max(16, self._animation.frames[self._frame_idx].duration_ms)
        self._frame_timer.start(delay)
        self.update()

    def _begin_fade_out(self) -> None:
        if self._is_fading_out or self._has_finished:
            return
        self._is_fading_out = True
        if self._fade_anim.duration() <= 0:
            self._on_fade_finished()
            return
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self._opacity)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_value_changed(self, value: object) -> None:
        self._opacity = float(value)
        self.update()

    def _on_fade_finished(self) -> None:
        if self._has_finished:
            return
        self._has_finished = True
        self._opacity = 0.0
        self.finished.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.skip()
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape):
            self.skip()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._frame_timer.stop()
        self._fade_anim.stop()
        event.accept()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._opacity <= 0.005 or self._animation.frame_count <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.setOpacity(min(1.0, max(0.0, self._opacity)))
        frame_pix = self._animation.frames[self._frame_idx].pixmap
        painter.drawPixmap(self.rect(), frame_pix)
        painter.end()

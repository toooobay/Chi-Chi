"""Pixel-art asset loader with GIF frame extraction, crisp scaling, and missing-asset fallbacks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from PyQt6.QtCore import QPoint, QRect, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QImage,
    QImageReader,
    QPainter,
    QPen,
    QPixmap,
)

from chichi.constants import (
    BASE_WINDOW_SIZE,
    CHAT_BUBBLE_BASE_SIZE,
    CLOSE_BUTTON_RECT,
    INDICATOR_RECT,
    MIC_BUTTON_RECT,
    PET_SCREEN_RECT,
    RESIZE_BUTTON_RECT,
    SETTING_BUTTON_RECT,
    SETTINGS_PANEL_BASE_SIZE,
    STATE_PLACEHOLDER_COLORS,
    VALID_STATES,
)

logger = logging.getLogger(__name__)

# Exterior LCD backdrop colors present in pet/*.gif when exported on an opaque gray screen
_PET_LCD_BG_RGB: Set[Tuple[int, int, int]] = {
    (195, 190, 190),
    (217, 213, 213),
}


@dataclass(frozen=True)
class SpriteFrame:
    """Single animation frame and its display duration in milliseconds."""

    pixmap: QPixmap
    duration_ms: int


@dataclass(frozen=True)
class SpriteAnimation:
    """Pre-decoded looping pixel-art sprite animation (constant memory, zero QMovie leaks)."""

    frames: Tuple[SpriteFrame, ...]

    @property
    def frame_count(self) -> int:
        return len(self.frames)


@dataclass(frozen=True)
class ButtonSprites:
    """Normal and pressed sprites for an interactive circular pixel button."""

    normal: QPixmap
    pressed: QPixmap


@dataclass
class AssetBundle:
    """Complete pre-scaled set of visual assets for the Tamagotchi widget."""

    scale: float
    window_size: Tuple[int, int]
    shell_animation: SpriteAnimation
    shell_hit_image: QImage
    shell_has_opaque_screen: bool
    pet_animations: Dict[str, SpriteAnimation]
    indicators: Dict[str, QPixmap]
    mic_off_button: ButtonSprites
    mic_on_button: ButtonSprites
    close_button: ButtonSprites
    setting_button: ButtonSprites
    resize_button: ButtonSprites
    wooden_board_image: QImage
    chat_bubble_image: QImage
    pixel_font_family: str
    app_icon: QIcon
    logo_pixmap: Optional[QPixmap]
    splash_animation: Optional[SpriteAnimation]


def scale_rect(rect: Tuple[int, int, int, int], scale: float) -> QRect:
    """Scale a base (x, y, w, h) rectangle to logical window coordinates."""
    x, y, w, h = rect
    sx = int(round(x * scale))
    sy = int(round(y * scale))
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    return QRect(sx, sy, sw, sh)


def _scale_image_crisp(image: QImage, target_w: int, target_h: int) -> QImage:
    """Nearest-neighbor scaling so pixel art remains razor sharp at all scales."""
    if image.width() == target_w and image.height() == target_h:
        return image
    return image.scaled(
        max(1, target_w),
        max(1, target_h),
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )


def _key_out_exterior_pet_backdrop(image: QImage) -> QImage:
    """
    8-way border flood-fill to remove baked-in exterior LCD gray pixels from pet frames
    when the shell already provides an illustrated room background.
    """
    img = image.convertToFormat(QImage.Format.Format_ARGB32)
    w, h = img.width(), img.height()
    if w <= 0 or h <= 0:
        return img

    # Skip if the frame already contains genuine transparent pixels along the border
    for bx, by in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if img.pixelColor(bx, by).alpha() == 0:
            return img

    def _is_bg(x: int, y: int) -> bool:
        c = img.pixelColor(x, y)
        return c.alpha() > 0 and (c.red(), c.green(), c.blue()) in _PET_LCD_BG_RGB

    visited = bytearray(w * h)
    q: deque[Tuple[int, int]] = deque()

    for x in range(w):
        for y in (0, h - 1):
            idx = y * w + x
            if not visited[idx] and _is_bg(x, y):
                visited[idx] = 1
                q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            idx = y * w + x
            if not visited[idx] and _is_bg(x, y):
                visited[idx] = 1
                q.append((x, y))

    transparent = QColor(0, 0, 0, 0)
    while q:
        cx, cy = q.popleft()
        img.setPixelColor(cx, cy, transparent)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    nidx = ny * w + nx
                    if not visited[nidx] and _is_bg(nx, ny):
                        visited[nidx] = 1
                        q.append((nx, ny))

    return img


def _synthesize_pressed_button(normal_img: QImage, shift_px: int = 2, darken_factor: float = 0.78) -> QImage:
    """
    PRD fallback when `*_pressed.png` is missing:
    shifts the sprite down by 2 pixels (scaled) and slightly darkens it.
    """
    src = normal_img.convertToFormat(QImage.Format.Format_ARGB32)
    w, h = src.width(), src.height()
    out = QImage(w, h, QImage.Format.Format_ARGB32)
    out.fill(Qt.GlobalColor.transparent)

    for y in range(h):
        dst_y = y + shift_px
        if dst_y >= h:
             break
        for x in range(w):
            c = src.pixelColor(x, y)
            if c.alpha() == 0:
                continue
            darkened = QColor(
                max(0, int(c.red() * darken_factor)),
                max(0, int(c.green() * darken_factor)),
                max(0, int(c.blue() * darken_factor)),
                c.alpha(),
            )
            out.setPixelColor(x, dst_y, darkened)
    return out


def _configure_pixel_painter(painter: QPainter) -> None:
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, False)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)


def _create_shell_placeholder(target_w: int, target_h: int, scale: float) -> Tuple[SpriteAnimation, QImage]:
    """Generate a clean pixel-art egg-shaped Tamagotchi shell placeholder if shell GIF is missing."""
    frames: List[SpriteFrame] = []
    first_img = None
    screen_rect = scale_rect(PET_SCREEN_RECT, scale)

    for frame_idx in range(2):
        img = QImage(target_w, target_h, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        _configure_pixel_painter(painter)

        egg_rect = QRect(
            int(round(66 * scale)),
            int(round(92 * scale)),
            int(round(228 * scale)),
            int(round(250 * scale)),
        )
        painter.setPen(QPen(QColor(45, 20, 25), max(2, int(round(3 * scale)))))
        painter.setBrush(QColor(175, 38, 48))
        painter.drawEllipse(egg_rect)

        # Inner screen backdrop
        bezel = screen_rect.adjusted(
            -max(2, int(round(6 * scale))),
            -max(2, int(round(6 * scale))),
            max(2, int(round(6 * scale))),
            max(2, int(round(6 * scale))),
        )
        painter.fillRect(bezel, QColor(62, 56, 58))
        painter.fillRect(screen_rect, QColor(244, 235, 217))

        # Title + tiny animated sparkle
        font = QFont("Courier New", max(7, int(round(10 * scale))), QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor(255, 240, 175))
        title_rect = QRect(egg_rect.left(), int(round(112 * scale)), egg_rect.width(), int(round(28 * scale)))
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, "CHI-CHI")

        sparkle_color = QColor(255, 245, 180) if frame_idx == 0 else QColor(255, 215, 120)
        sx = int(round((44 if frame_idx == 0 else 306) * scale))
        sy = int(round(155 * scale))
        s = max(2, int(round(4 * scale)))
        painter.fillRect(QRect(sx, sy, s, s), sparkle_color)
        painter.end()

        if first_img is None:
            first_img = img
        frames.append(SpriteFrame(pixmap=QPixmap.fromImage(img), duration_ms=400))

    assert first_img is not None
    return SpriteAnimation(frames=tuple(frames)), first_img


def _create_pet_placeholder(state: str, target_w: int, target_h: int, scale: float) -> SpriteAnimation:
    """Generate a clean 2-frame bobbing pixel-art pet placeholder with state label."""
    r, g, b = STATE_PLACEHOLDER_COLORS.get(state, (180, 200, 230))
    frames: List[SpriteFrame] = []
    label = state.replace("_", " ").upper()

    for bob in (0, max(1, int(round(3 * scale)))):
        img = QImage(target_w, target_h, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        _configure_pixel_painter(painter)

        # Cute pixel body
        bw = max(16, int(round(48 * scale)))
        bh = max(16, int(round(42 * scale)))
        bx = (target_w - bw) // 2
        by = (target_h - bh) // 2 + bob - max(2, int(round(4 * scale)))

        painter.setPen(QPen(QColor(25, 25, 30), max(1, int(round(3 * scale)))))
        painter.setBrush(QColor(r, g, b))
        painter.drawRect(QRect(bx, by, bw, bh))

        # Eyes
        eye = max(2, int(round(5 * scale)))
        painter.fillRect(QRect(bx + bw // 4, by + bh // 3, eye, eye), QColor(20, 20, 25))
        painter.fillRect(QRect(bx + (bw * 3) // 4 - eye, by + bh // 3, eye, eye), QColor(20, 20, 25))

        # Label banner at top
        font = QFont("Courier New", max(6, int(round(7 * scale))), QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor(30, 30, 35))
        painter.drawText(
            QRect(0, max(1, int(round(3 * scale))), target_w, max(12, int(round(16 * scale)))),
            Qt.AlignmentFlag.AlignCenter,
            label,
        )
        painter.end()
        frames.append(SpriteFrame(pixmap=QPixmap.fromImage(img), duration_ms=300))

    return SpriteAnimation(frames=tuple(frames))


def _create_badge_placeholder(
    label: str,
    rgb: Tuple[int, int, int],
    target_w: int,
    target_h: int,
    scale: float,
) -> QImage:
    """Generate a clean circular pixel-art placeholder for a missing indicator or button."""
    img = QImage(target_w, target_h, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    _configure_pixel_painter(painter)

    pad = max(2, int(round(6 * scale)))
    circle_rect = QRect(pad, pad, max(4, target_w - 2 * pad), max(4, target_h - 2 * pad))
    painter.setPen(QPen(QColor(35, 25, 28), max(1, int(round(3 * scale)))))
    painter.setBrush(QColor(*rgb))
    painter.drawEllipse(circle_rect)

    font = QFont("Courier New", max(5, int(round(6 * scale))), QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(QColor(20, 20, 25))
    painter.drawText(circle_rect, Qt.AlignmentFlag.AlignCenter, label[:3].upper())
    painter.end()
    return img


def _create_pixel_resize_button_sprites(pixel_size: int = 3) -> ButtonSprites:
    """
    Build a crisp 11x11 art-pixel (33x33 @ 3x) circular resize button matching Chi-Chi's
    palette with a diagonal double-headed resize arrow (`↖↘`), plus a tactile pressed sprite.
    """
    grid = [
        "...#####...",
        ".##LLLLF##.",
        ".#LAAAFFF#.",
        "#LAAFFFSSF#",
        "#LAFAFFFSS#",
        "#LFFFAFFFS#",
        "#FFFFFAFAS#",
        "#FSSFFFAAS#",
        ".#FSSFA AA#.".replace(" ", ""),
        ".##FSSSS##.",
        "...#####...",
    ]
    normal_palette = {
        "#": QColor(53, 41, 45, 255),
        "L": QColor(255, 249, 230, 255),
        "F": QColor(242, 224, 176, 255),
        "S": QColor(204, 180, 128, 255),
        "A": QColor(53, 41, 45, 255),
    }
    pressed_palette = {
        "#": QColor(42, 31, 35, 255),
        "L": QColor(215, 196, 148, 255),
        "F": QColor(198, 176, 128, 255),
        "S": QColor(170, 148, 104, 255),
        "A": QColor(38, 28, 32, 255),
    }

    rows = len(grid)
    cols = len(grid[0])
    canvas_w = cols * pixel_size
    # Extra 1 art-pixel row at bottom so pressed state shifts down 1 art pixel cleanly without clipping
    canvas_h = (rows + 1) * pixel_size

    def _render(pal: Dict[str, QColor], y_offset_art: int) -> QPixmap:
        img = QImage(canvas_w, canvas_h, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        _configure_pixel_painter(painter)
        for ay, row_str in enumerate(grid):
            for ax, ch in enumerate(row_str):
                color = pal.get(ch)
                if color is not None:
                    painter.fillRect(
                        QRect(
                            ax * pixel_size,
                            (ay + y_offset_art) * pixel_size,
                            pixel_size,
                            pixel_size,
                        ),
                        color,
                    )
        painter.end()
        return QPixmap.fromImage(img)

    return ButtonSprites(
        normal=_render(normal_palette, y_offset_art=0),
        pressed=_render(pressed_palette, y_offset_art=1),
    )


def _create_pixel_setting_button_sprites(pixel_size: int = 3) -> ButtonSprites:
    """Fallback 11x11 art-pixel circular gold gear button when setting_normal.png is missing."""
    grid = [
        "...#####...",
        ".##LLLLF##.",
        ".#LF#F#FF#.",
        "#LF#####SF#",
        "#L##FFF##S#",
        "#LF#FFF#FS#",
        "#LF##F##FS#",
        "#FS#####SS#",
        ".#FS#F#SS#.",
        ".##FSSSS##.",
        "...#####...",
    ]
    normal_palette = {
        "#": QColor(53, 41, 45, 255),
        "L": QColor(255, 232, 152, 255),
        "F": QColor(220, 166, 72, 255),
        "S": QColor(176, 122, 44, 255),
    }
    pressed_palette = {
        "#": QColor(42, 31, 35, 255),
        "L": QColor(198, 156, 78, 255),
        "F": QColor(168, 120, 48, 255),
        "S": QColor(132, 90, 32, 255),
    }
    rows = len(grid)
    cols = len(grid[0])
    canvas_w = cols * pixel_size
    canvas_h = (rows + 1) * pixel_size

    def _render(pal: Dict[str, QColor], y_offset_art: int) -> QPixmap:
        img = QImage(canvas_w, canvas_h, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        _configure_pixel_painter(painter)
        for ay, row_str in enumerate(grid):
            for ax, ch in enumerate(row_str):
                color = pal.get(ch)
                if color is not None:
                    painter.fillRect(
                        QRect(
                            ax * pixel_size,
                            (ay + y_offset_art) * pixel_size,
                            pixel_size,
                            pixel_size,
                        ),
                        color,
                    )
        painter.end()
        return QPixmap.fromImage(img)

    return ButtonSprites(
        normal=_render(normal_palette, y_offset_art=0),
        pressed=_render(pressed_palette, y_offset_art=1),
    )


def _create_wooden_board_placeholder(target_w: int, target_h: int) -> QImage:
    """Pixel-art 4-plank nailed wooden signboard placeholder matching wooden_board.png."""
    img = QImage(target_w, target_h, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    _configure_pixel_painter(painter)

    border = QColor(46, 25, 12, 255)
    plank_main = QColor(189, 126, 58, 255)
    plank_hi = QColor(214, 152, 78, 255)
    plank_lo = QColor(148, 92, 39, 255)
    nail = QColor(68, 56, 48, 255)

    painter.fillRect(QRect(2, 0, target_w - 4, target_h), border)
    painter.fillRect(QRect(0, 2, target_w, target_h - 4), border)
    inner_h = target_h - 8
    plank_h = max(8, inner_h // 4)
    for i in range(4):
        py = 4 + i * plank_h
        ph = (target_h - 4 - py) if i == 3 else (plank_h - 2)
        painter.fillRect(QRect(4, py, target_w - 8, max(2, ph)), plank_main)
        painter.fillRect(QRect(4, py, target_w - 8, 2), plank_hi)
        painter.fillRect(QRect(4, py + max(2, ph) - 2, target_w - 8, 2), plank_lo)

    for nx in (10, target_w - 14):
        for ny in (10, target_h - 14):
            painter.fillRect(QRect(nx, ny, 4, 4), nail)
    painter.end()
    return img


def _create_chat_bubble_placeholder(target_w: int, target_h: int) -> QImage:
    """Pixel-art cream speech bubble placeholder matching assets/misc/chat_bubble.png."""
    img = QImage(target_w, target_h, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    _configure_pixel_painter(painter)

    body_h = int(round(target_h * 0.82))
    border = QColor(46, 34, 37, 255)
    cream = QColor(253, 244, 220, 255)
    shade = QColor(232, 217, 184, 255)

    painter.fillRect(QRect(4, 0, target_w - 8, body_h), border)
    painter.fillRect(QRect(0, 4, target_w, body_h - 8), border)
    painter.fillRect(QRect(4, 4, target_w - 8, body_h - 8), cream)
    painter.fillRect(QRect(4, body_h - 8, target_w - 8, 4), shade)

    tail_x = int(round(target_w * 0.14))
    painter.fillRect(QRect(tail_x - 2, body_h - 4, 18, target_h - body_h + 2), border)
    painter.fillRect(QRect(tail_x + 2, body_h - 6, 10, target_h - body_h - 2), cream)
    painter.end()
    return img


def _find_opaque_bbox_fast(image: QImage, probe_max: int = 160) -> Optional[QRect]:
    """Locate the tight opaque bounding box of a high-res RGBA sprite in <2 ms via coarse probe."""
    if image.isNull():
        return None
    w, h = image.width(), image.height()
    if w <= 0 or h <= 0:
        return None
    pw = min(w, probe_max)
    ph = min(h, probe_max)
    probe = image.scaled(
        pw,
        ph,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.FastTransformation,
    ).convertToFormat(QImage.Format.Format_ARGB32)

    min_x, min_y = pw, ph
    max_x, max_y = -1, -1
    for py in range(ph):
        for px in range(pw):
            if probe.pixelColor(px, py).alpha() > 12:
                if px < min_x:
                    min_x = px
                if px > max_x:
                    max_x = px
                if py < min_y:
                    min_y = py
                if py > max_y:
                    max_y = py

    if max_x < min_x or max_y < min_y:
        return None

    sx = w / float(pw)
    sy = h / float(ph)
    pad_x = int(sx) + 2
    pad_y = int(sy) + 2
    x0 = max(0, int(min_x * sx) - pad_x)
    y0 = max(0, int(min_y * sy) - pad_y)
    x1 = min(w, int((max_x + 1) * sx) + pad_x)
    y1 = min(h, int((max_y + 1) * sy) + pad_y)
    return QRect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _crop_image_to_square_box(
    image: QImage,
    bbox: QRect,
    pad_ratio: float = 0.03,
    y_shift_ratio: float = 0.0,
) -> QImage:
    """Crop an RGBA image around `bbox` into a centered square canvas preserving aspect ratio."""
    rgba = image.convertToFormat(QImage.Format.Format_ARGB32)
    cropped = rgba.copy(bbox)
    side = max(cropped.width(), cropped.height())
    pad = max(1, int(round(side * pad_ratio)))
    canvas_side = side + 2 * pad
    out = QImage(canvas_side, canvas_side, QImage.Format.Format_ARGB32)
    out.fill(Qt.GlobalColor.transparent)
    ox = pad + (side - cropped.width()) // 2
    oy = pad + (side - cropped.height()) // 2 + int(round(canvas_side * y_shift_ratio))
    painter = QPainter(out)
    _configure_pixel_painter(painter)
    painter.drawImage(QPoint(ox, oy), cropped)
    painter.end()
    return out


_REGISTERED_FONT_PATHS: Dict[str, str] = {}


def _load_pixel_font_family(assets_dir: Path) -> str:
    """Load bundled Pixelify Sans font if present, falling back cleanly to system pixel/mono font."""
    candidates = [
        assets_dir / "fonts" / "PixelifySans.ttf",
        assets_dir / "PixelifySans.ttf",
    ]
    fonts_dir = assets_dir / "fonts"
    if fonts_dir.exists():
        for extra in sorted(fonts_dir.glob("*.ttf")) + sorted(fonts_dir.glob("*.otf")):
            if extra not in candidates:
                candidates.append(extra)

    for font_path in candidates:
        if not font_path.exists():
            continue
        key = str(font_path.resolve())
        if key in _REGISTERED_FONT_PATHS:
            return _REGISTERED_FONT_PATHS[key]
        font_id = QFontDatabase.addApplicationFont(key)
        if font_id >= 0:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                _REGISTERED_FONT_PATHS[key] = families[0]
                return families[0]

    installed = set(QFontDatabase.families())
    for preferred in ("Pixelify Sans", "Silkscreen", "Press Start 2P", "Consolas", "Courier New"):
        if preferred in installed:
            return preferred
    return "Courier New"


def _build_crisp_app_icon(logo_image: QImage) -> QIcon:
    """Build a multi-size QIcon using nearest-neighbor scaling for crisp taskbar & dock icons."""
    icon = QIcon()
    if logo_image.isNull():
        return icon
    rgba = logo_image.convertToFormat(QImage.Format.Format_ARGB32)
    for size in (16, 24, 32, 48, 64, 128, 256):
        scaled = _scale_image_crisp(rgba, size, size)
        icon.addPixmap(QPixmap.fromImage(scaled))
    icon.addPixmap(QPixmap.fromImage(rgba))
    return icon


def _read_gif_frames(
    path: Path,
    target_w: int,
    target_h: int,
    key_out_pet_bg: bool = False,
) -> List[Tuple[QImage, int]]:
    """Decode all frames of an animated GIF (or static image) via QImageReader."""
    if not path.exists():
        return []

    reader = QImageReader(str(path))
    if not reader.canRead():
        logger.warning("QImageReader cannot read asset %s: %s", path, reader.errorString())
        return []

    decoded: List[Tuple[QImage, int]] = []
    expected_count = reader.imageCount()
    while True:
        frame = reader.read()
        if frame.isNull():
            break
        delay = reader.nextImageDelay()
        if delay <= 0:
            delay = 200
        rgba = frame.convertToFormat(QImage.Format.Format_ARGB32)
        if key_out_pet_bg:
            rgba = _key_out_exterior_pet_backdrop(rgba)
        scaled = _scale_image_crisp(rgba, target_w, target_h)
        decoded.append((scaled, delay))
        if not reader.supportsAnimation():
            break
        if expected_count > 0 and len(decoded) >= expected_count:
            break

    return decoded


def _check_shell_has_opaque_screen(shell_base_img: QImage) -> bool:
    """Detect whether the shell's screen area already contains an opaque background."""
    sx, sy, sw, sh = PET_SCREEN_RECT
    cx = min(shell_base_img.width() - 1, max(0, sx + sw // 2))
    cy = min(shell_base_img.height() - 1, max(0, sy + sh // 2))
    return shell_base_img.pixelColor(cx, cy).alpha() > 200


class AssetLoader:
    """Loads and caches all Tamagotchi layered pixel-art assets with crisp scaling and fallbacks."""

    def __init__(self, assets_dir: Path, scale: float = 1.0) -> None:
        self.assets_dir = assets_dir
        self.scale = scale

    def load_all(self) -> AssetBundle:
        # Decode sprites at crisp base 1.0x resolution so dynamic drag-resizing scales
        # seamlessly in real time via nearest-neighbor QPainter without re-decoding GIFs.
        base_w, base_h = BASE_WINDOW_SIZE
        win_w = max(64, int(round(base_w * self.scale)))
        win_h = max(64, int(round(base_h * self.scale)))

        # 1. Shell animation
        shell_path = self.assets_dir / "shell" / "tamagotchi_shell.gif"
        shell_has_opaque_screen = True
        raw_shell_base = QImage(str(shell_path)) if shell_path.exists() else QImage()
        if not raw_shell_base.isNull():
            shell_has_opaque_screen = _check_shell_has_opaque_screen(
                _scale_image_crisp(
                    raw_shell_base.convertToFormat(QImage.Format.Format_ARGB32),
                    base_w,
                    base_h,
                )
            )

        shell_decoded = _read_gif_frames(shell_path, base_w, base_h, key_out_pet_bg=False)
        if shell_decoded:
            shell_frames = tuple(
                SpriteFrame(pixmap=QPixmap.fromImage(img), duration_ms=delay)
                for img, delay in shell_decoded
            )
            shell_animation = SpriteAnimation(frames=shell_frames)
            shell_hit_image = shell_decoded[0][0]
        else:
            logger.warning("Missing or unreadable shell asset %s; using pixel-art placeholder.", shell_path)
            shell_animation, shell_hit_image = _create_shell_placeholder(base_w, base_h, 1.0)
            shell_has_opaque_screen = True

        # 2. Pet animations for all 7 states
        pet_rect = scale_rect(PET_SCREEN_RECT, 1.0)
        pet_animations: Dict[str, SpriteAnimation] = {}
        for state in VALID_STATES:
            pet_path = self.assets_dir / "pet" / f"{state}.gif"
            decoded = _read_gif_frames(
                pet_path,
                pet_rect.width(),
                pet_rect.height(),
                key_out_pet_bg=shell_has_opaque_screen,
            )
            if decoded:
                pet_animations[state] = SpriteAnimation(
                    frames=tuple(
                        SpriteFrame(pixmap=QPixmap.fromImage(img), duration_ms=delay)
                        for img, delay in decoded
                    )
                )
            else:
                logger.warning("Missing pet asset %s; using pixel-art placeholder.", pet_path)
                pet_animations[state] = _create_pet_placeholder(
                    state, pet_rect.width(), pet_rect.height(), 1.0
                )

        # 3. Bottom-Left Emotion Indicators for all 7 states
        ind_rect = scale_rect(INDICATOR_RECT, 1.0)
        indicators: Dict[str, QPixmap] = {}
        for state in VALID_STATES:
            ind_path = self.assets_dir / "indicators" / f"ind_{state}.png"
            img = QImage(str(ind_path)) if ind_path.exists() else QImage()
            if not img.isNull():
                scaled = _scale_image_crisp(
                    img.convertToFormat(QImage.Format.Format_ARGB32),
                    ind_rect.width(),
                    ind_rect.height(),
                )
            else:
                logger.warning("Missing indicator asset %s; using pixel-art placeholder.", ind_path)
                scaled = _create_badge_placeholder(
                    state,
                    STATE_PLACEHOLDER_COLORS.get(state, (160, 210, 170)),
                    ind_rect.width(),
                    ind_rect.height(),
                    1.0,
                )
            indicators[state] = QPixmap.fromImage(scaled)

        # 4. Interactive Buttons (Green Voice Toggle, Red Close, Hover Setting, Hover Resize)
        mic_rect = scale_rect(MIC_BUTTON_RECT, 1.0)
        close_rect = scale_rect(CLOSE_BUTTON_RECT, 1.0)
        setting_rect = scale_rect(SETTING_BUTTON_RECT, 1.0)
        resize_rect = scale_rect(RESIZE_BUTTON_RECT, 1.0)

        mic_off_button = self._load_button_pair(
            normal_path=self.assets_dir / "buttons" / "mic_off.png",
            pressed_path=self.assets_dir / "buttons" / "mic_off_pressed.png",
            target_w=mic_rect.width(),
            target_h=mic_rect.height(),
            fallback_label="OFF",
            fallback_rgb=(70, 150, 95),
        )
        mic_on_button = self._load_button_pair(
            normal_path=self.assets_dir / "buttons" / "mic_on.png",
            pressed_path=self.assets_dir / "buttons" / "mic_on_pressed.png",
            target_w=mic_rect.width(),
            target_h=mic_rect.height(),
            fallback_label="ON",
            fallback_rgb=(110, 235, 145),
        )
        close_button = self._load_button_pair(
            normal_path=self.assets_dir / "buttons" / "close_normal.png",
            pressed_path=self.assets_dir / "buttons" / "close_pressed.png",
            target_w=close_rect.width(),
            target_h=close_rect.height(),
            fallback_label="X",
            fallback_rgb=(225, 70, 75),
        )

        setting_normal_path = self.assets_dir / "buttons" / "setting_normal.png"
        setting_pressed_path = self.assets_dir / "buttons" / "setting_pressed.png"
        if setting_normal_path.exists():
            setting_button = self._load_button_pair(
                normal_path=setting_normal_path,
                pressed_path=setting_pressed_path,
                target_w=setting_rect.width(),
                target_h=setting_rect.height(),
                fallback_label="SET",
                fallback_rgb=(220, 166, 72),
                trim_transparent=True,
            )
        else:
            setting_button = _create_pixel_setting_button_sprites(pixel_size=3)

        resize_normal_path = self.assets_dir / "buttons" / "resize_normal.png"
        resize_pressed_path = self.assets_dir / "buttons" / "resize_pressed.png"
        if resize_normal_path.exists():
            resize_button = self._load_button_pair(
                normal_path=resize_normal_path,
                pressed_path=resize_pressed_path,
                target_w=resize_rect.width(),
                target_h=resize_rect.height(),
                fallback_label="RSZ",
                fallback_rgb=(242, 224, 176),
                trim_transparent=True,
                flip_vertical=True,
            )
        else:
            resize_button = _create_pixel_resize_button_sprites(pixel_size=3)

        # 4b. Wooden-board settings panel background (assets/misc/wooden_board.png) & Pixelify Sans font
        board_candidates = (
            self.assets_dir / "misc" / "wooden_board.png",
            self.assets_dir / "wooden_board.png",
        )
        board_path = next((p for p in board_candidates if p.exists()), board_candidates[0])
        board_raw = QImage(str(board_path)) if board_path.exists() else QImage()
        if not board_raw.isNull():
            board_rgba = board_raw.convertToFormat(QImage.Format.Format_ARGB32)
            bbox = _find_opaque_bbox_fast(board_rgba, probe_max=200)
            cropped_board = board_rgba.copy(bbox) if bbox is not None else board_rgba
            wooden_board_image = _scale_image_crisp(
                cropped_board,
                SETTINGS_PANEL_BASE_SIZE[0] * 2,
                SETTINGS_PANEL_BASE_SIZE[1] * 2,
            )
        else:
            wooden_board_image = _create_wooden_board_placeholder(
                SETTINGS_PANEL_BASE_SIZE[0],
                SETTINGS_PANEL_BASE_SIZE[1],
            )

        # 4c. Speech-bubble live transcription background (assets/misc/chat_bubble.png)
        bubble_candidates = (
            self.assets_dir / "misc" / "chat_bubble.png",
            self.assets_dir / "chat_bubble" / "chat_bubble.png",
            self.assets_dir / "chat_bubble.png",
        )
        bubble_path = next((p for p in bubble_candidates if p.exists()), bubble_candidates[0])
        bubble_raw = QImage(str(bubble_path)) if bubble_path.exists() else QImage()
        if not bubble_raw.isNull():
            bubble_rgba = bubble_raw.convertToFormat(QImage.Format.Format_ARGB32)
            b_bbox = _find_opaque_bbox_fast(bubble_rgba, probe_max=200)
            cropped_bubble = bubble_rgba.copy(b_bbox) if b_bbox is not None else bubble_rgba
            chat_bubble_image = _scale_image_crisp(
                cropped_bubble,
                CHAT_BUBBLE_BASE_SIZE[0] * 2,
                CHAT_BUBBLE_BASE_SIZE[1] * 2,
            )
        else:
            chat_bubble_image = _create_chat_bubble_placeholder(
                CHAT_BUBBLE_BASE_SIZE[0],
                CHAT_BUBBLE_BASE_SIZE[1],
            )
        pixel_font_family = _load_pixel_font_family(self.assets_dir)

        # 5. Application Logo (assets/splash/logo.png) and Animated Splash (assets/splash/splash.gif)
        logo_path = self.assets_dir / "splash" / "logo.png"
        logo_raw = QImage(str(logo_path)) if logo_path.exists() else QImage()
        logo_pixmap: Optional[QPixmap] = None
        if not logo_raw.isNull():
            logo_rgba = logo_raw.convertToFormat(QImage.Format.Format_ARGB32)
            app_icon = _build_crisp_app_icon(logo_rgba)
            logo_pixmap = QPixmap.fromImage(_scale_image_crisp(logo_rgba, base_w, base_h))
        else:
            logger.warning("Logo asset %s not found; falling back to shell icon.", logo_path)
            app_icon = _build_crisp_app_icon(shell_hit_image)

        splash_path = self.assets_dir / "splash" / "splash.gif"
        splash_decoded = _read_gif_frames(splash_path, base_w, base_h, key_out_pet_bg=False)
        splash_animation: Optional[SpriteAnimation] = None
        if splash_decoded:
            splash_animation = SpriteAnimation(
                frames=tuple(
                    SpriteFrame(pixmap=QPixmap.fromImage(img), duration_ms=delay)
                    for img, delay in splash_decoded
                )
            )
        elif logo_pixmap is not None:
            logger.info("Splash GIF %s not found; using static logo.png splash fallback.", splash_path)
            splash_animation = SpriteAnimation(
                frames=(SpriteFrame(pixmap=logo_pixmap, duration_ms=1400),)
            )

        return AssetBundle(
            scale=self.scale,
            window_size=(win_w, win_h),
            shell_animation=shell_animation,
            shell_hit_image=shell_hit_image,
            shell_has_opaque_screen=shell_has_opaque_screen,
            pet_animations=pet_animations,
            indicators=indicators,
            mic_off_button=mic_off_button,
            mic_on_button=mic_on_button,
            close_button=close_button,
            setting_button=setting_button,
            resize_button=resize_button,
            wooden_board_image=wooden_board_image,
            chat_bubble_image=chat_bubble_image,
            pixel_font_family=pixel_font_family,
            app_icon=app_icon,
            logo_pixmap=logo_pixmap,
            splash_animation=splash_animation,
        )

    def _load_button_pair(
        self,
        normal_path: Path,
        pressed_path: Path,
        target_w: int,
        target_h: int,
        fallback_label: str,
        fallback_rgb: Tuple[int, int, int],
        trim_transparent: bool = False,
        flip_vertical: bool = False,
    ) -> ButtonSprites:
        normal_raw = QImage(str(normal_path)) if normal_path.exists() else QImage()
        pressed_raw = QImage(str(pressed_path)) if pressed_path.exists() else QImage()

        if flip_vertical:
            if not normal_raw.isNull():
                normal_raw = (
                    normal_raw.flipped(Qt.Orientation.Vertical)
                    if hasattr(normal_raw, "flipped")
                    else normal_raw.mirrored(False, True)
                )
            if not pressed_raw.isNull():
                pressed_raw = (
                    pressed_raw.flipped(Qt.Orientation.Vertical)
                    if hasattr(pressed_raw, "flipped")
                    else pressed_raw.mirrored(False, True)
                )

        shared_bbox: Optional[QRect] = None
        if trim_transparent and not normal_raw.isNull():
            b_norm = _find_opaque_bbox_fast(normal_raw)
            b_pres = (
                _find_opaque_bbox_fast(pressed_raw)
                if not pressed_raw.isNull() and pressed_raw.size() == normal_raw.size()
                else None
            )
            if b_norm is not None and b_pres is not None:
                shared_bbox = b_norm.united(b_pres)
            else:
                shared_bbox = b_norm

        if not normal_raw.isNull():
            norm_src = (
                _crop_image_to_square_box(normal_raw, shared_bbox)
                if shared_bbox is not None
                else normal_raw.convertToFormat(QImage.Format.Format_ARGB32)
            )
            normal_img = _scale_image_crisp(norm_src, target_w, target_h)
        else:
            logger.warning("Missing button asset %s; using pixel-art placeholder.", normal_path)
            normal_img = _create_badge_placeholder(
                fallback_label, fallback_rgb, target_w, target_h, self.scale
            )

        if not pressed_raw.isNull():
            pres_src = (
                _crop_image_to_square_box(pressed_raw, shared_bbox, y_shift_ratio=0.025)
                if shared_bbox is not None
                else pressed_raw.convertToFormat(QImage.Format.Format_ARGB32)
            )
            pressed_img = _scale_image_crisp(pres_src, target_w, target_h)
        else:
            logger.info(
                "Pressed sprite %s not found; synthesizing 2px downward darkened fallback.",
                pressed_path,
            )
            pressed_img = _synthesize_pressed_button(normal_img, shift_px=2)

        return ButtonSprites(
            normal=QPixmap.fromImage(normal_img),
            pressed=QPixmap.fromImage(pressed_img),
        )

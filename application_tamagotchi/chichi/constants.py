"""Core constants, state definitions, and native pixel-art layout geometry."""

from typing import Dict, Tuple

# All 7 valid states defined in Section 5 of the PRD
STATE_IDLE = "idle"
STATE_CALM = "calm"
STATE_CONFIDENT = "confident"
STATE_EXCITED = "excited"
STATE_LOW_ENERGY = "low_energy"
STATE_NERVOUS = "nervous"
STATE_TENSE = "tense"

VALID_STATES: Tuple[str, ...] = (
    STATE_IDLE,
    STATE_CALM,
    STATE_CONFIDENT,
    STATE_EXCITED,
    STATE_LOW_ENERGY,
    STATE_NERVOUS,
    STATE_TENSE,
)

DETECTED_EMOTIONS: Tuple[str, ...] = (
    STATE_CALM,
    STATE_CONFIDENT,
    STATE_EXCITED,
    STATE_LOW_ENERGY,
    STATE_NERVOUS,
    STATE_TENSE,
)

# Dev/Test Mode keyboard shortcuts: keys '1' through '7'
DEV_KEY_TO_STATE: Dict[str, str] = {
    "1": STATE_IDLE,
    "2": STATE_CALM,
    "3": STATE_CONFIDENT,
    "4": STATE_EXCITED,
    "5": STATE_LOW_ENERGY,
    "6": STATE_NERVOUS,
    "7": STATE_TENSE,
}

# Native 3x pixel-art coordinate system (120x120 art grid @ 3x = 360x360 px)
BASE_WINDOW_SIZE: Tuple[int, int] = (360, 360)

# Exact inner LCD screen rect (x, y, width, height) inside tamagotchi_shell.gif
PET_SCREEN_RECT: Tuple[int, int, int, int] = (123, 156, 114, 102)

# Exact 3 circular slot rects (x, y, width, height) along the bottom of the shell
INDICATOR_RECT: Tuple[int, int, int, int] = (111, 273, 45, 45)
MIC_BUTTON_RECT: Tuple[int, int, int, int] = (159, 285, 45, 45)
CLOSE_BUTTON_RECT: Tuple[int, int, int, int] = (204, 273, 45, 45)

# Bottom-right hover-only setting & resize button rects (stacked vertically outside right shell rim)
SETTING_BUTTON_RECT: Tuple[int, int, int, int] = (272, 263, 36, 36)
RESIZE_BUTTON_RECT: Tuple[int, int, int, int] = (272, 302, 36, 36)

# Base wooden-board settings panel dimensions (matches cropped wooden_board.png ~1.549:1 aspect)
SETTINGS_PANEL_BASE_SIZE: Tuple[int, int] = (248, 160)

# Base top-right speech transcription chat bubble dimensions (matches cropped misc/chat_bubble.png ~2.037:1 aspect)
CHAT_BUBBLE_BASE_SIZE: Tuple[int, int] = (244, 120)
# Anchor point on Tamagotchi's top-right rim where chat_bubble's left pointer tail aims
CHAT_BUBBLE_ANCHOR_POINT: Tuple[int, int] = (252, 132)

# Interactive circular hit-test radii in base coordinates (generous around 9x9/13x13 art circles)
MIC_BUTTON_HIT_RADIUS: float = 19.5
CLOSE_BUTTON_HIT_RADIUS: float = 18.0
SETTING_BUTTON_HIT_RADIUS: float = 17.5
RESIZE_BUTTON_HIT_RADIUS: float = 17.5

# Allowed dynamic resize scale bounds and click-to-cycle presets
MIN_WINDOW_SCALE: float = 0.5
MAX_WINDOW_SCALE: float = 2.5
RESIZE_SCALE_PRESETS: Tuple[float, ...] = (0.75, 1.0, 1.25, 1.5, 2.0)

# Placeholder colors per state if any asset file is missing during development
STATE_PLACEHOLDER_COLORS: Dict[str, Tuple[int, int, int]] = {
    STATE_IDLE: (160, 196, 255),
    STATE_CALM: (127, 216, 190),
    STATE_CONFIDENT: (255, 190, 92),
    STATE_EXCITED: (255, 133, 161),
    STATE_LOW_ENERGY: (154, 163, 173),
    STATE_NERVOUS: (130, 195, 245),
    STATE_TENSE: (235, 110, 110),
}

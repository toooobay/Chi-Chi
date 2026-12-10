# Product Requirements Document (PRD): Chi-Chi Tamagotchi Emotion Pet

## 1. Overview

**Chi-Chi** is a lightweight, real-time desktop pet application styled like a classic pixel-art Tamagotchi. It sits as a floating, always-on-top widget on the user's screen (Windows & macOS) and reacts to the user's vocal emotions in real time.

> **Scope Note for Coding Agent:** You are building the **desktop application shell, UI, window management, audio capture pipeline (stubbed), and state machine only**. The Speech Emotion Recognition (SER) deep learning model is being developed separately and will be integrated later. Build a clean, decoupled mock interface so the app is fully testable right now.

## 2. Target Platforms & Technical Stack

* **Operating Systems:** Windows (10/11) and macOS (Intel & Apple Silicon).
* **Required Framework:** **Python 3.10+ with PyQt6 (or PySide6)**.
  * *Why:* Native Python execution allows direct, zero-overhead integration with deep learning frameworks (PyTorch, TensorFlow, ONNX Runtime, HuggingFace, Librosa/Torchaudio) without needing an external local web server or IPC serialization.
* **Performance & Threading:**
  * UI animations must run smoothly (30–60 FPS) with zero blocking on the main Qt event loop.
  * Audio capture and future ML model inference **must** run in dedicated background worker threads (`QThread` / `asyncio`), communicating with the UI strictly via Qt Signals/Slots to keep latency minimal.

## 3. Window & Interaction Behavior

1. **Frameless & Transparent:**
   * No OS title bar, borders, or background box (`Qt.WindowType.FramelessWindowHint`, `Qt.WidgetAttribute.WA_TranslucentBackground`).
   * Only the pixel-art Tamagotchi shell and its elements are visible; everything outside the shell silhouette must be 100% transparent.
2. **Always on Top:**
   * The window must stay pinned above all other standard application windows (`Qt.WindowType.WindowStaysOnTopHint`).
3. **Draggable:**
   * Clicking and dragging anywhere on the Tamagotchi shell (except the interactive buttons) moves the widget smoothly across the screen.
   * Support multi-monitor dragging without snapping back or clipping.
4. **Crisp Pixel Art Rendering:**
   * Disable anti-aliasing / bilinear smoothing (use `Qt.TransformationMode.FastTransformation` / nearest-neighbor scaling) so pixel art stays sharp on HiDPI/Retina displays.

## 4. UI Layout, Animations & Controls

The widget consists of an **animated** Tamagotchi shell with a central screen and **3 circular slots** along the bottom:

| Element | Position | Type | Behavior & Animation |
| ----- | ----- | ----- | ----- |
| **Tamagotchi Shell** | Background / Frame | Animated Display | Continuously loops the animated pixel-art shell (e.g., dangling keychain, sparkling accents). |
| **Pet Screen** | Center | Animated Display | Displays the looping pixel-art pet animation for the current state. Uses a smooth **app-level cross-fade (150–250ms)** when switching between states. |
| **Emotion Indicator** | Bottom-Left | Visual Indicator (Non-interactive) | Displays a small pixel-art emoticon reflecting the current detected emotion/state. Uses a smooth **app-level cross-fade (150–250ms)** when changing states. Does not respond to clicks. |
| **Voice Toggle Button (Green)** | Bottom-Center | Interactive Button | Toggles microphone listening **ON / OFF**. Shows a tactile **pressed/clicked animation** on mouse-down/mouse-up (swapping to a pressed sprite + optional 1–2px downward shift) and visually stays lit/active when ON. |
| **Close Button (Red)** | Bottom-Right | Interactive Button | Shows a tactile **pressed/clicked animation** on mouse-down/mouse-up. On release, cleanly stops audio capture, shuts down background threads, and exits the application. |

## 5. Application State Machine

The pet supports **7 states** (6 detected emotions + 1 default/listening state):

* `idle` (Default / Listening)
* `calm`
* `confident`
* `excited`
* `low_energy` (Low Energy)
* `nervous`
* `tense`

### State Transition Rules

1. **Startup:** App launches in `idle` state with Voice Input **OFF**. The animated shell and `idle` pet animation begin looping immediately.
2. **Voice Input ON:**
   * Clicking the **Green Button** plays its click animation and activates the microphone stream. The pet starts in `idle` (listening).
   * While active, the app listens for speech and passes audio chunks to the `EmotionPredictor` interface.
   * When a new emotion (`calm`, `confident`, `excited`, `low_energy`, `nervous`, or `tense`) is returned and differs from the current state, both the **Pet Screen** and the **Bottom-Left Emotion Indicator** smoothly cross-fade (150–250ms) to the new state.
3. **Silence Revert Timer (Auto-Idle):**
   * If no new emotion/speech is detected for a configurable duration (default: **4 seconds**), the pet and emotion indicator smoothly cross-fade back to `idle` (listening).
4. **Voice Input OFF:**
   * Clicking the **Green Button** again plays its click animation, stops the microphone stream, and smoothly cross-fades the pet back to `idle`.
5. **Exit:**
   * Clicking the **Red Button** plays its click animation and cleanly terminates the app on release.

## 6. Model Integration Architecture (Stubbed for Now)

Because the deep learning SER model is not ready yet, the coding agent **must** implement a clean, swappable Python interface designed for easy PyTorch/ONNX integration:

```
[Microphone Stream (QThread)] ---> [EmotionPredictor Interface] --(Qt Signal)--> [UI State Manager]
```

### Requirements for the Stub/Mock Layer

* Define an abstract base class (`EmotionPredictor`) with:
  * `start_listening(on_emotion_detected: Callable[[str], None])`
  * `stop_listening()`
  * `predict_from_audio(audio_chunk: np.ndarray, sample_rate: int) -> str` (placeholder signature ready for ML inference; returns one of the 7 valid state keys)
* **Mock Implementation (for testing):**
  * Provide a `MockEmotionPredictor` that allows testing all 7 states, cross-fade transitions, and the silence-revert timer without a real model.
  * Include a **Dev/Test Mode** (e.g., keyboard shortcuts `1`–`7` when the widget is focused, or a simulated random emotion trigger every few seconds when mic is ON) so the user can verify all animations and transitions immediately.
* Ensure the real deep learning model can be plugged in later by simply subclassing `EmotionPredictor`—no UI or threading refactors required.

## 7. Asset Checklist & Specification

All assets must be separated into layers so the app can animate the shell, cross-fade emotions, and animate button presses independently. Place all assets in an `/assets` directory:

```
assets/
├── shell/
│   └── tamagotchi_shell.gif        # Animated shell + keychain (transparent outside & transparent screen cutout)
├── pet/
│   ├── idle.gif                    # Idle / listening looping animation
│   ├── calm.gif                    # Calm looping animation
│   ├── confident.gif               # Confident looping animation
│   ├── excited.gif                 # Excited looping animation
│   ├── low_energy.gif              # Low energy looping animation
│   ├── nervous.gif                 # Nervous looping animation
│   └── tense.gif                   # Tense looping animation
├── buttons/
│   ├── mic_off.png                 # Green button (inactive/off state)
│   ├── mic_off_pressed.png         # Green button (pressed down while off)
│   ├── mic_on.png                  # Green button (active/lit state)
│   ├── mic_on_pressed.png          # Green button (pressed down while on)
│   ├── close_normal.png            # Red button (default state)
│   └── close_pressed.png           # Red button (pressed down state)
└── indicators/
    ├── ind_idle.png                # Bottom-left emoticon: idle (listening)
    ├── ind_calm.png                # Bottom-left emoticon: calm
    ├── ind_confident.png           # Bottom-left emoticon: confident
    ├── ind_excited.png             # Bottom-left emoticon: excited
    ├── ind_low_energy.png          # Bottom-left emoticon: low energy
    ├── ind_nervous.png             # Bottom-left emoticon: nervous
    └── ind_tense.png               # Bottom-left emoticon: tense
```

### Asset Guidelines for the Designer

* **Format:** Transparent GIFs (or PNG sprite sheets) for animated elements (`shell` and `pet`); transparent PNGs for static/stateful elements (`buttons` and `indicators`).
* **Shell Cutout:** Keep the center screen area of `tamagotchi_shell.gif` transparent so the pet layer renders neatly inside it.
* **Button Press Fallback:** If `*_pressed.png` assets are not yet provided, the app should still simulate a button click by shifting the button sprite down by 2 pixels and slightly darkening it on mouse-down.
* **Missing Asset Fallback:** If any asset file is missing during development, the app should gracefully render a clean pixel-art placeholder or colored shape with a text label rather than crashing.

## 8. Non-Functional Requirements & Edge Cases

* **Microphone Permissions:** Handle OS microphone permission prompts gracefully (especially on macOS). If permission is denied, keep the green button OFF and log a clear error without crashing.
* **No Memory Leaks:** Ensure GIF/sprite animations, opacity effects (`QGraphicsOpacityEffect`), and audio buffers do not leak memory over long sessions (e.g., 8+ hours running on the desktop).
* **Configuration File:** Store configurable values in `config.json`:
  * `silence_timeout_seconds`: `4.0`
  * `transition_duration_ms`: `200`
  * `window_scale`: `1.0`
  * `dev_mode`: `true`

## 9. Acceptance Criteria

* [ ] App launches on Windows and macOS using Python + PyQt6/PySide6 as a frameless, transparent, always-on-top Tamagotchi widget.
* [ ] Animated Tamagotchi shell loops smoothly without blocking UI interactions.
* [ ] User can drag the Tamagotchi smoothly anywhere on the screen.
* [ ] Green and Red buttons display a tactile pressed animation when clicked.
* [ ] Clicking the Green Button toggles listening state ON/OFF with clear visual feedback; clicking the Red Button cleanly closes the app.
* [ ] All 7 states (`idle`, `calm`, `confident`, `excited`, `low_energy`, `nervous`, `tense`) smoothly cross-fade on both the Pet Screen and the Bottom-Left Emotion Indicator.
* [ ] Pet automatically cross-fades back to `idle` (listening) after the configured silence timeout.
* [ ] `EmotionPredictor` runs on a background thread and is testable via Dev/Mock mode, ready for direct Python deep learning model integration.
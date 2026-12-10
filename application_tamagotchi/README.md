# Chi-Chi Tamagotchi Emotion Pet

A lightweight, frameless, always-on-top pixel-art Tamagotchi desktop widget built with **Python 3.10+ & PyQt6** that reacts to vocal emotions in real time.

## Quick Start

### Windows
```powershell
.\run.bat
```
*(Or directly with the project virtual environment: `.\.venv\Scripts\python.exe main.py`)*

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Controls & Dev/Test Mode

* **Drag anywhere on the Tamagotchi shell** (outside the interactive buttons) to reposition across monitors.
* **Resize Handle (Bottom-Right, appears on hover):** Hover over Chi-Chi to reveal the pixel-art `↖↘` resize button—drag it to scale smoothly (`0.5x`–`2.5x`), or click it to step through preset sizes.
* **Center Button (Voice Toggle):** Toggles microphone listening **ON / OFF** with tactile press animation.
* **Right Button (Red Close):** Tactile press animation; cleanly stops audio capture and exits on release.
* **Left Slot (Emotion Indicator):** Non-interactive pixel emoticon that cross-fades alongside Chi-Chi across all 7 states.
* **Keyboard Shortcuts (`dev_mode: true` in `config.json`):**
  * Focus Chi-Chi and press **`1`–`7`** to trigger each state immediately (`1`: `idle`, `2`: `calm`, `3`: `confident`, `4`: `excited`, `5`: `low_energy`, `6`: `nervous`, `7`: `tense`) and verify the smooth cross-fade + auto-revert timer.
  * Press **`M`** or **`Space`** to toggle voice listening ON/OFF.

## Configuration (`config.json`)

```json
{
  "silence_timeout_seconds": 4.0,
  "transition_duration_ms": 200,
  "window_scale": 1.0,
  "dev_mode": true,
  "show_splash": true
}
```
*(You can also skip the startup splash animation anytime by passing `--no-splash`, or click/press `Space` during the splash to skip immediately.)*

## Real-Time ONNX Speech Emotion Model (`emotion_int8.onnx`)

By default (`"use_onnx_model": true` in `config.json`), Chi-Chi loads `models/emotion_int8.onnx` and `models/emotion_meta.json` via `OnnxEmotionPredictor` in `chichi/predictor.py`:

* **Input:** Live 16 kHz mono `float32` microphone audio streamed in `0.5 s` hops into a pre-allocated `3.0 s` sliding ring buffer (microphones running at native `44.1`/`48 kHz` are resampled automatically).
* **Minimal latency:** ONNX Runtime is pre-warmed on startup, silent chunks are gated in `< 0.1 ms`, queued chunks coalesce to the freshest window, and speech onset reacts immediately (`~0.06–0.13 s` ONNX int8 inference on CPU).
* **Output:** Maps smoothed 6-class probabilities (`anger`, `disgust`, `fear`, `happy`, `neutral`, `sad`) and calibrated speaker loudness directly to Chi-Chi's states (`calm`, `confident`, `excited`, `low_energy`, `nervous`, `tense`, plus `idle` on silence).
* Pass `--mock` (or set `"use_onnx_model": false`) to run with `MockEmotionPredictor` instead, or `--model path/to/model.onnx` to use a custom ONNX file.

## Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

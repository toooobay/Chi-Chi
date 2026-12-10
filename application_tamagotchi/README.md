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

## Plugging In the Deep Learning SER Model

Subclass `EmotionPredictor` in `chichi/predictor.py` and pass your instance to `create_app_window(predictor=MySERPredictor())` in `main.py`:

```python
import numpy as np
from chichi.predictor import EmotionPredictor

class TorchEmotionPredictor(EmotionPredictor):
    def __init__(self, weights_path: str) -> None:
        super().__init__(sample_rate=16000, chunk_duration_seconds=1.0)
        # Load PyTorch / ONNX / HuggingFace SER model here

    def predict_from_audio(self, audio_chunk: np.ndarray, sample_rate: int) -> str:
        # Run inference on 1D float32 mono audio_chunk and return one of:
        # 'idle', 'calm', 'confident', 'excited', 'low_energy', 'nervous', 'tense'
        return "calm"
```

## Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

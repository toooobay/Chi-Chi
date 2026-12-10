# Chi-Chi — Live Application

This self-contained folder holds the live Chi-Chi web and desktop application: microphone capture, live speech emotion recognition (ONNX WavLM Base+ + openSMILE), live speech recognition (`faster-whisper`), and the virtual pet UI.

## Quick start

```powershell
cd application
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m backend.main
```

Then open http://127.0.0.1:8000 in Chrome or Edge.

- **Emotion model:** Place `emotion_int8.onnx` and `emotion_meta.json` in `models/` (exported by `model_training/training/export_onnx.py`).
- **Config:** Copy `config.example.json` to `config.json` to override defaults (`asr_model`, `asr_language`, etc.).
- **Floating desktop window (optional):** Run `cd desktop`, `npm install`, `npm start`.
- **Tests:** `python -m pytest -q tests`

# Chi-Chi

Chi-Chi is a small virtual pet that listens while you practise or give an online presentation.
It shows a live transcript of what you say (speech recognition), and its mood follows an
estimate of how your voice sounds (speech emotion recognition). Everything runs on your own laptop.

To set it up, follow [SETUP_GUIDE.md](SETUP_GUIDE.md). It covers installing, downloading the data,
training, running the app and the experiments.

## How it works
```
mic 16 kHz mono ─► capture process (ring buffer + Silero VAD)
                     ├─► emotion worker: last 3 s every 0.5 s ─► WavLM Base+ + head (ONNX int8)
                     │      ─► 6 emotion probabilities ─► EMA ─► mood rules (+ openSMILE loudness) ─► 2 s hold
                     └─► ASR worker: utterance every 1 s ─► faster-whisper (int8) ─► local agreement
main process (FastAPI) ─► WebSocket JSON ─► browser / Electron pet UI ─► session JSON + summary
```

## Repository layout

The project is split into self-contained folders (each with its own `requirements.txt`, `tests/`, and no cross-imports):

| Folder | What's in it |
|---|---|
| `application/` | **Live web / Electron app:** `backend/` (FastAPI server, capture, workers, mood rules, reports), `frontend/` (pet UI), `desktop/` (optional Electron floating window), `models/` (`emotion_int8.onnx` + `emotion_meta.json`), `scripts/`, `config.example.json`, `requirements.txt`, `tests/` |
| `application_tamagotchi/` | **PyQt6 Tamagotchi desktop app:** frameless always-on-top pixel-art desktop pet (`main.py`, `chichi/`, `assets/`, `config.json`, `requirements.txt`, `tests/`) |
| `model_training/` | **Training & evaluation:** `training/` (dataset prep for CREMA-D/RAVDESS, feature caching, baseline, WavLM head training, ONNX export), `experiments/` (LibriSpeech/AMI ASR evaluation, session latency analysis, summary tables), `results/`, `requirements.txt`, `tests/` |

## Common commands

```powershell
# Run the live web app (from application/)
cd application
python -m backend.main                       # opens at http://127.0.0.1:8000
python -m pytest -q tests

# Run the PyQt6 Tamagotchi desktop app (from application_tamagotchi/)
cd application_tamagotchi
.\run.bat                                    # or: python main.py

# Run training / experiments (from model_training/)
cd model_training
python training\export_onnx.py               # exports emotion_int8.onnx to ../application/models/
python experiments\eval_asr.py --manifest librispeech_test_clean --limit 300
python experiments\summarize_results.py      # puts all result tables in results/SUMMARY.md
python -m pytest -q tests
```

The moods are only estimates of how the voice sounds. They say nothing for certain about how someone feels.

Datasets: CREMA-D (ODbL), RAVDESS (CC BY-NC-SA 4.0), LibriSpeech (CC BY 4.0), AMI (CC BY 4.0).

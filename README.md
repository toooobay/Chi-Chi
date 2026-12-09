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

| Folder | What's in it |
|---|---|
| `backend/` | the live app: `main.py` (server and sessions), `capture.py`, `emotion_worker.py`, `asr_worker.py`, `mood_rules.py`, `report.py`, `config.py` |
| `frontend/` | the pet UI: `index.html`, `app.js`, `style.css`, and `pet/` (the SVG pet with one animation per mood) |
| `desktop/` | optional Electron window that stays on top |
| `training/` | dataset prep (CREMA-D, RAVDESS), feature caching, baseline, head training, ONNX export |
| `experiments/` | ASR datasets (LibriSpeech, AMI, own recordings), WER/CER/RTF evaluation, latency analysis, results summary |
| `docs/` | report differences, user test kit, AI usage log |
| `tests/` | unit tests (`python -m pytest -q tests`) |

Commands we use a lot (after setup):
```
python -m backend.main                       # run the app at http://127.0.0.1:8000
python experiments/eval_asr.py --manifest librispeech_test_clean --limit 300
python experiments/summarize_results.py      # puts all result tables in results/SUMMARY.md
```

The moods are only estimates of how the voice sounds. They say nothing for certain about how someone feels.

Datasets: CREMA-D (ODbL), RAVDESS (CC BY-NC-SA 4.0), LibriSpeech (CC BY 4.0), AMI (CC BY 4.0).

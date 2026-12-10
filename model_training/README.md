# Chi-Chi — Model Training & Experiments

This self-contained folder holds dataset preparation, feature extraction, baseline and WavLM head training, ONNX int8 export, and ASR/latency evaluation scripts.

## Quick start

```powershell
cd model_training
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Main commands

```powershell
# Emotion model pipeline (CREMA-D + RAVDESS)
python training\prepare_cremad.py --cremad-dir data\raw\CREMA-D
python training\prepare_ravdess.py --download
python training\extract_features.py --dataset cremad  --kind wavlm
python training\extract_features.py --dataset ravdess --kind wavlm
python training\extract_features.py --dataset cremad  --kind egemaps
python training\extract_features.py --dataset ravdess --kind egemaps
python training\train_baseline.py
python training\train_head.py
python training\export_onnx.py                 # exports to ../application/models/ by default (or use --out-dir)

# ASR & latency evaluation
python experiments\eval_asr.py --manifest librispeech_test_clean --limit 300
python experiments\analyze_sessions.py         # reads ../application/sessions/ by default (or use --sessions-dir)
python experiments\summarize_results.py        # writes results/SUMMARY.md

# Tests
python -m pytest -q tests
```

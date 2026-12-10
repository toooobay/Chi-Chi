"""Helper functions used by the training and evaluation scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Must stay in sync with application/backend/mood_rules.py (validated at runtime via emotion_meta.json)
LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]

SR = 16_000
DATA = ROOT / "data"
MANIFESTS = DATA / "manifests"
FEATURES = DATA / "features"
CHECKPOINTS = ROOT / "checkpoints"
APP_MODELS = ROOT.parent / "application" / "models"
MODELS = APP_MODELS if APP_MODELS.parent.exists() else ROOT / "models"
RESULTS = ROOT / "results"


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray:
    """Reads a wav/flac file as mono float32 at `sr` Hz."""
    import soundfile as sf
    import soxr

    audio, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if file_sr != sr:
        audio = soxr.resample(audio, file_sr, sr).astype(np.float32)
    return audio


def emotion_metrics(y_true, y_pred, labels=LABELS) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                                 confusion_matrix, f1_score)

    idx = list(range(len(labels)))
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "uar": float(balanced_accuracy_score(y_true, y_pred)),  # unweighted average recall
        "macro_f1": float(f1_score(y_true, y_pred, labels=idx, average="macro", zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=idx, target_names=labels,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
        "labels": list(labels),
    }


def save_confusion_png(cm, labels, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def report_metrics(name: str, m: dict) -> None:
    print(f"  {name:<28} n={m['n']:<5} acc={m['accuracy']:.3f}  UAR={m['uar']:.3f}  macroF1={m['macro_f1']:.3f}")


def load_manifest(path: Path):
    import pandas as pd
    return pd.read_csv(path)

"""Downloads RAVDESS (optional) and makes its manifest. We only use it as a second test set.

How to run:
    python training/prepare_ravdess.py --download          # fetches ~208 MB from Zenodo
    python training/prepare_ravdess.py --ravdess-dir data/raw/RAVDESS

File names: 03-01-05-01-02-01-12.wav = modality-channel-EMOTION-intensity-statement-repetition-ACTOR.
We drop calm (02) and surprised (08) because CREMA-D doesn't have those classes.
"""
from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from common import DATA, LABELS, MANIFESTS

URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
EMO = {"01": "neutral", "03": "happy", "04": "sad", "05": "anger", "06": "fear", "07": "disgust"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ravdess-dir", default=str(DATA / "raw" / "RAVDESS"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default=str(MANIFESTS / "ravdess.csv"))
    args = ap.parse_args()
    root = Path(args.ravdess_dir)

    if args.download:
        root.mkdir(parents=True, exist_ok=True)
        zpath = root / "Audio_Speech_Actors_01-24.zip"
        if not zpath.exists():
            print("Downloading RAVDESS speech audio (~208 MB) ...")
            urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(root)

    rows = []
    for p in sorted(root.rglob("*.wav")):
        parts = p.stem.split("-")
        if len(parts) != 7 or parts[1] != "01":  # speech only
            continue
        if parts[2] not in EMO:
            continue
        rows.append({"path": str(p.resolve()), "label": EMO[parts[2]], "actor": int(parts[6]),
                     "intensity": "normal" if parts[3] == "01" else "strong", "split": "test"})
    if not rows:
        raise SystemExit(f"No RAVDESS wav files under {root}. Use --download or check the path.")
    df = pd.DataFrame(rows)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} clips to {args.out}")
    print(df.label.value_counts().reindex(LABELS))


if __name__ == "__main__":
    main()

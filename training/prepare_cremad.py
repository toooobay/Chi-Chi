"""Makes the CREMA-D manifest and splits the actors 70/15/15.

How to run:
    python training/prepare_cremad.py --cremad-dir data/raw/CREMA-D

`--cremad-dir` is the cloned CREMA-D repo. It needs AudioWAV/, and if VideoDemographics.csv
is there we also balance the split by sex. The file names look like
1001_DFA_ANG_XX.wav  ->  actor 1001, sentence DFA, emotion ANG, intensity XX.
"""
from __future__ import annotations

import argparse
import random

import pandas as pd
import soundfile as sf

from common import LABELS, MANIFESTS

CODE = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cremad-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(MANIFESTS / "cremad.csv"))
    args = ap.parse_args()

    from pathlib import Path
    root = Path(args.cremad_dir)
    wav_dir = root / "AudioWAV" if (root / "AudioWAV").exists() else root
    rows, bad = [], []
    for p in sorted(wav_dir.glob("*.wav")):
        actor, sentence, emo, intensity = p.stem.split("_")
        try:
            info = sf.info(str(p))
            if info.frames < 1600:  # under 0.1 s: a few CREMA-D files are empty or broken
                raise ValueError("too short")
        except Exception as exc:
            bad.append((p.name, str(exc)))
            continue
        rows.append({"path": str(p.resolve()), "label": CODE[emo], "actor": int(actor),
                     "sentence": sentence, "intensity": intensity, "duration": info.frames / info.samplerate})
    if not rows:
        raise SystemExit(f"No wav files found in {wav_dir}. Did `git lfs pull` finish?")
    df = pd.DataFrame(rows)

    # split by actor so the same voice is never in two sets, and balance by sex if we can
    actors = sorted(df.actor.unique())
    demo_path = root / "VideoDemographics.csv"
    rng = random.Random(args.seed)
    groups = {"all": actors}
    if demo_path.exists():
        demo = pd.read_csv(demo_path)
        sex = dict(zip(demo.ActorID, demo.Sex))
        groups = {s: [a for a in actors if sex.get(a) == s] for s in set(sex.values())}
    split = {}
    for members in groups.values():
        members = members[:]
        rng.shuffle(members)
        n = len(members)
        n_train, n_val = round(0.70 * n), round(0.15 * n)
        for i, a in enumerate(members):
            split[a] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    df["split"] = df.actor.map(split)

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} clips to {args.out} ({len(bad)} unreadable files skipped)")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(columns=LABELS))
    print("Actors per split:", df.groupby("split").actor.nunique().to_dict())
    for name, err in bad:
        print("  skipped", name, err)


if __name__ == "__main__":
    main()

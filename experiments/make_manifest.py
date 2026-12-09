"""Makes a manifest from our own recordings (e.g. Indonesian practice talks, different
microphones, or user test sessions if people agreed to be recorded).

Put the files in one folder in pairs:   talk01.wav + talk01.txt (the exact words spoken)
    python experiments/make_manifest.py --folder data/own/indonesian --name own_id
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import MANIFESTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    rows = []
    for audio in sorted(Path(args.folder).iterdir()):
        if audio.suffix.lower() not in (".wav", ".flac"):
            continue
        txt = audio.with_suffix(".txt")
        if not txt.exists():
            print("  no transcript for", audio.name)
            continue
        rows.append({"id": audio.stem, "path": str(audio.resolve()),
                     "text": txt.read_text(encoding="utf-8").strip(), "speaker": audio.stem.split("_")[0]})
    out = MANIFESTS / f"{args.name}.csv"
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} utterances to {out}")


if __name__ == "__main__":
    main()

"""Downloads LibriSpeech test-clean (CC BY 4.0, ~346 MB) and makes a manifest.

    python experiments/prepare_librispeech.py                 # test-clean
    python experiments/prepare_librispeech.py --subset test-other
"""
from __future__ import annotations

import argparse
import tarfile
import urllib.request

import pandas as pd

from common import DATA, MANIFESTS

MIRRORS = ["https://www.openslr.org/resources/12/{s}.tar.gz",
           "https://us.openslr.org/resources/12/{s}.tar.gz",
           "https://openslr.elda.org/resources/12/{s}.tar.gz"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="test-clean", choices=["test-clean", "test-other", "dev-clean"])
    args = ap.parse_args()
    raw = DATA / "raw" / "LibriSpeech"
    raw.mkdir(parents=True, exist_ok=True)
    tgz = raw / f"{args.subset}.tar.gz"
    if not (raw / "LibriSpeech" / args.subset).exists():
        if not tgz.exists():
            for url in MIRRORS:
                try:
                    print("Downloading", url.format(s=args.subset))
                    urllib.request.urlretrieve(url.format(s=args.subset), tgz)
                    break
                except Exception as exc:
                    print("  failed:", exc)
            else:
                raise SystemExit("All mirrors failed; download the file by hand into " + str(raw))
        with tarfile.open(tgz) as t:
            t.extractall(raw, filter="data")
    rows = []
    for trans in sorted((raw / "LibriSpeech" / args.subset).rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, text = line.split(" ", 1)
            spk = uid.split("-")[0]
            rows.append({"id": uid, "path": str((trans.parent / f"{uid}.flac").resolve()),
                         "text": text, "speaker": spk})
    out = MANIFESTS / f"librispeech_{args.subset.replace('-', '_')}.csv"
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} utterances to {out}")


if __name__ == "__main__":
    main()

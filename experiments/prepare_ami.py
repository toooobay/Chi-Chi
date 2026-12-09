"""Downloads AMI test meetings (individual headset mic, CC BY 4.0) from the Hugging Face
mirror edinburghcstr/ami and makes a manifest of the utterances.

    python experiments/prepare_ami.py --meetings 2      # first 2 of the 16 test meetings (smaller)
    python experiments/prepare_ami.py                   # all 16 test meetings (~1.3 GB)

On the mirror each split is a set of parquet files (ihm/test-0000N-of-00004.parquet) with
one row per utterance: meeting_id, audio_id, text, audio {bytes, path}, speaker_id, ...
We only read the row groups that have the meetings we want, so --meetings 2 only downloads
a small part. The clips get saved as 16 kHz WAV in data/raw/AMI/ihm/<meeting>/.

AMI is unscripted meeting speech. That's the closest open dataset to how the app is used
in meetings, so it's a good second condition next to the clean LibriSpeech audio.
"""
from __future__ import annotations

import argparse
import io

import numpy as np
import pandas as pd

from common import DATA, MANIFESTS, SR

REPO = "datasets/edinburghcstr/ami"
SPLIT_GLOB = "ihm/test-*.parquet"


def main():
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr
    from huggingface_hub import HfFileSystem

    ap = argparse.ArgumentParser()
    ap.add_argument("--meetings", type=int, default=0, help="number of test meetings (0 = all 16)")
    ap.add_argument("--min-words", type=int, default=3, help="skip very short back-channel utterances")
    args = ap.parse_args()
    raw = DATA / "raw" / "AMI" / "ihm"
    raw.mkdir(parents=True, exist_ok=True)

    fs = HfFileSystem()
    shards = sorted(fs.glob(f"{REPO}/{SPLIT_GLOB}"))
    if not shards:
        raise SystemExit(f"No files match {REPO}/{SPLIT_GLOB}; the mirror layout may have changed.")

    # 1) find out which meetings there are and where they are (only reads the small meeting_id
    #    column). The files are sorted by meeting, so with --meetings N we can stop early.
    where: dict[str, list[tuple[str, int]]] = {}
    for shard in shards:
        with fs.open(shard, block_size=8 * 2**20) as fh:
            pf = pq.ParquetFile(fh)
            ids = pf.read(columns=["meeting_id"]).column(0).to_pylist()
        start = 0
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            for mid in dict.fromkeys(ids[start:start + n]):
                where.setdefault(mid, []).append((shard, rg))
            start += n
        if args.meetings and len(where) > args.meetings:
            break
    meetings = list(where)
    if args.meetings:
        meetings = meetings[: args.meetings]
    print(f"Using {len(meetings)} test meeting(s): {', '.join(meetings)}")

    # 2) read only the row groups with those meetings and save the clips
    wanted = set(meetings)
    groups = sorted({sg for m in meetings for sg in where[m]})
    rows, downloaded = [], 0
    for shard, rg in groups:
        with fs.open(shard) as fh:
            pf = pq.ParquetFile(fh)
            table = pf.read_row_group(rg)
            meta = pf.metadata.row_group(rg)
            downloaded += sum(meta.column(c).total_compressed_size for c in range(meta.num_columns))
        for r in table.to_pylist():
            if r["meeting_id"] not in wanted:
                continue
            text = (r["text"] or "").strip()
            if len(text.split()) < args.min_words:
                continue
            out = raw / r["meeting_id"] / f"{r['audio_id']}.wav"
            if not out.exists():
                audio, file_sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                if file_sr != SR:
                    audio = soxr.resample(audio, file_sr, SR).astype(np.float32)
                out.parent.mkdir(parents=True, exist_ok=True)
                sf.write(out, audio, SR, subtype="PCM_16")
            rows.append({"id": r["audio_id"], "path": str(out.resolve()), "text": text,
                         "speaker": r["speaker_id"], "meeting": r["meeting_id"]})
        print(f"  {shard.split('/')[-1]} row group {rg}: {len(rows)} utterances so far")

    if not rows:
        raise SystemExit("No utterances matched; check --meetings / --min-words.")
    df = pd.DataFrame(rows).drop_duplicates("id").sort_values(["meeting", "id"])
    out = MANIFESTS / "ami_ihm_test.csv"
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} utterances to {out} (downloaded ~{downloaded / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

"""Makes the latency table from our real sessions (the numbers for "Targets to measure").

    python experiments/analyze_sessions.py                 # all sessions in ../application/sessions/
    python experiments/analyze_sessions.py --since 20261210
    python experiments/analyze_sessions.py --sessions-dir /path/to/sessions

Emotion update delay  = time from the last audio sample of a 3 s window to the mood message.
Transcript delay      = time from the last audio sample sent to Whisper to the text message.
Real-time factor      = processing time / audio length (below 1 means faster than real time).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import RESULTS, ROOT, write_json


def stats(v):
    if not v:
        return None
    a = np.asarray(v, dtype=float)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "max": float(a.max())}


def main():
    default_sessions = ROOT.parent / "application" / "sessions"
    if not default_sessions.parent.exists():
        default_sessions = ROOT / "sessions"
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="", help="only session ids >= this prefix (YYYYMMDD)")
    ap.add_argument("--sessions-dir", type=Path, default=default_sessions,
                    help="directory containing saved session JSON files")
    args = ap.parse_args()
    files = sorted(p for p in args.sessions_dir.glob("*.json") if p.stem >= args.since)
    emo, emo_rtf, part, fin, asr_rtf, models = [], [], [], [], [], set()
    for p in files:
        s = json.loads(p.read_text(encoding="utf-8"))
        for m in s["moods"]:
            if m.get("latency_ms") is not None:
                emo.append(m["latency_ms"])
                emo_rtf.append(m["rtf"])
        for t in s["transcripts"]:
            (fin if t["final"] else part).append(t["latency_ms"])
            asr_rtf.append(t["rtf"])
            models.add(t.get("asr_model"))
    table = {
        "sessions": len(files), "asr_models": sorted(m for m in models if m),
        "emotion_update_delay_ms": stats(emo), "emotion_rtf": stats(emo_rtf),
        "transcript_partial_delay_ms": stats(part), "transcript_final_delay_ms": stats(fin),
        "asr_rtf": stats(asr_rtf),
        "targets": {"emotion_update_delay_ms": "< 1000", "transcript_delay_ms": "1000-2000", "rtf": "< 1"},
    }
    write_json(table, RESULTS / "live_latency.json")
    print(f"{len(files)} session(s)")
    for k in ("emotion_update_delay_ms", "transcript_partial_delay_ms", "transcript_final_delay_ms",
              "emotion_rtf", "asr_rtf"):
        s = table[k]
        print(f"  {k:<30} " + ("no data" if s is None else
              f"median {s['median']:.2f}  p90 {s['p90']:.2f}  max {s['max']:.2f}  (n={s['n']})"))


if __name__ == "__main__":
    main()

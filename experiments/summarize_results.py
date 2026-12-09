"""Puts all the result files together in results/SUMMARY.md (tables we can paste into the report).

    python experiments/summarize_results.py
"""
from __future__ import annotations

import json

from common import RESULTS


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    lines = ["# Results summary", "", "Generated from files in results/. Paste into the Technical Experiment section.", ""]

    asr = sorted((RESULTS / "asr").glob("*.json")) if (RESULTS / "asr").exists() else []
    if asr:
        lines += ["## Speech recognition (WER / CER / RTF)", "",
                  "| run | data | condition | model | beam | utts | WER | CER | S | D | I | RTF |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in asr:
            r = load(p)
            lines.append(f"| {r['run']} | {r['manifest']} | {r['condition']} | {r['model']} {r['compute_type']} | "
                         f"{r['beam']} | {r['utterances']} | {r['wer']:.3f} | {r['cer']:.3f} | {r['substitutions']} | "
                         f"{r['deletions']} | {r['insertions']} | {r['rtf']:.3f} |")
        lines.append("")

    emo_dir = RESULTS / "emotion"
    emo = [p for p in sorted(emo_dir.glob("*.json")) if p.stem not in ("quantization", "wavlm_head_training")] \
        if emo_dir.exists() else []
    if emo:
        lines += ["## Emotion recognition (6 classes)", "",
                  "| model / test set | n | accuracy | UAR | macro-F1 |", "|---|---|---|---|---|"]
        for p in emo:
            r = load(p)
            lines.append(f"| {p.stem} | {r['n']} | {r['accuracy']:.3f} | {r['uar']:.3f} | {r['macro_f1']:.3f} |")
        lines.append("")
        tr = emo_dir / "wavlm_head_training.json"
        if tr.exists():
            t = load(tr)
            lines += [f"WavLM head, CREMA-D test UAR over {len(t['seeds'])} seeds: "
                      f"{t['test_uar_mean']:.3f} +/- {t['test_uar_std']:.3f}", ""]
    q = emo_dir / "quantization.json"
    if q.exists():
        r = load(q)
        lines += ["## Emotion model quantization (fp32 vs int8)", "",
                  "| | size (MB) | latency per 3 s window, median (ms) | p95 (ms) | CREMA-D test UAR |",
                  "|---|---|---|---|---|"]
        for k in ("fp32", "int8"):
            lat = r["latency_3s_window"][k]
            uar = r.get(f"cremad_test_{k}", {}).get("uar")
            lines.append(f"| {k} | {r['size_mb'][k]:.0f} | {lat['median_ms']:.0f} | {lat['p95_ms']:.0f} | "
                         f"{'n/a' if uar is None else f'{uar:.3f}'} |")
        if "prediction_agreement_fp32_int8" in r:
            lines.append(f"\nSame prediction fp32 vs int8: {100 * r['prediction_agreement_fp32_int8']:.1f}% of clips")
        lines.append("")

    live = RESULTS / "live_latency.json"
    if live.exists():
        r = load(live)
        lines += [f"## Live app latency ({r['sessions']} sessions, Whisper {', '.join(r['asr_models'])})", "",
                  "| measure | median | p90 | max | target |", "|---|---|---|---|---|"]
        for k, target in [("emotion_update_delay_ms", "< 1000 ms"), ("transcript_partial_delay_ms", "1000-2000 ms"),
                          ("transcript_final_delay_ms", "1000-2000 ms"), ("emotion_rtf", "< 1"), ("asr_rtf", "< 1")]:
            s = r.get(k)
            if s:
                lines.append(f"| {k} | {s['median']:.2f} | {s['p90']:.2f} | {s['max']:.2f} | {target} |")
        lines.append("")

    out = RESULTS / "SUMMARY.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

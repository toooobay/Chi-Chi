"""ASR experiment: WER, CER, S/D/I, real-time factor and an error analysis table.

Baseline (clean speech):
    python experiments/eval_asr.py --manifest librispeech_test_clean --model small --limit 300
Conditions (the course wants at least 1 condition next to the baseline):
    python experiments/eval_asr.py --manifest librispeech_test_clean --condition noise --noise white  --snr 10
    python experiments/eval_asr.py --manifest librispeech_test_clean --condition noise --noise babble --snr 5
    python experiments/eval_asr.py --manifest librispeech_test_clean --condition speed --speed 1.25
    python experiments/eval_asr.py --manifest ami_ihm_test --limit 300          # spontaneous meeting speech
    python experiments/eval_asr.py --manifest own_id --language id              # our own Indonesian recordings
Model size comparison (for the "Whisper size" decision):
    python experiments/eval_asr.py --manifest librispeech_test_clean --model base --limit 100
    python experiments/eval_asr.py --manifest librispeech_test_clean --model tiny --limit 100

It saves these in results/asr/:  <run>.json (summary), <run>_utts.csv (per utterance), <run>_errors.md
(top substitutions/deletions/insertions + worst examples for the report).
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import pandas as pd

from common import MANIFESTS, RESULTS, SR, get_normalizer, load_audio, write_json


# ------------------------------------------------------------------ conditions
def add_noise(audio, snr_db, kind, rng, babble_pool=None, noise_file=None):
    n = len(audio)
    if kind == "white":
        noise = rng.standard_normal(n)
    elif kind == "pink":
        white = np.fft.rfft(rng.standard_normal(n))
        f = np.maximum(np.arange(len(white)), 1)
        noise = np.fft.irfft(white / np.sqrt(f), n)
    elif kind == "babble":  # 4 other talkers mixed together
        noise = np.zeros(n)
        for clip in rng.choice(babble_pool, size=4, replace=False):
            c = load_audio(clip)
            c = np.tile(c, int(np.ceil(n / len(c))))[:n]
            noise += c / (np.sqrt(np.mean(c ** 2)) + 1e-9)
    elif kind == "file":
        c = load_audio(noise_file)
        start = rng.integers(0, max(len(c) - n, 1))
        noise = np.tile(c, int(np.ceil((n + start) / len(c))))[start:start + n]
    else:
        raise ValueError(kind)
    p_sig = np.mean(audio ** 2) + 1e-12
    p_noise = np.mean(noise ** 2) + 1e-12
    noise = noise * np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    mixed = audio + noise
    peak = np.max(np.abs(mixed))
    return (mixed / peak * 0.95 if peak > 1 else mixed).astype(np.float32)


def change_speed(audio, factor):
    import soxr
    # done by resampling, so faster speech is also higher (like playing a tape faster)
    return soxr.resample(audio, SR * factor, SR).astype(np.float32)


# ------------------------------------------------------------------ analysis
def error_tables(outputs, top=15):
    subs, dels, ins = Counter(), Counter(), Counter()
    for out in outputs:
        for chunk in out.alignments[0]:
            ref = out.references[0][chunk.ref_start_idx:chunk.ref_end_idx]
            hyp = out.hypotheses[0][chunk.hyp_start_idx:chunk.hyp_end_idx]
            if chunk.type == "substitute":
                for r, h in zip(ref, hyp):
                    subs[(r, h)] += 1
            elif chunk.type == "delete":
                dels.update(ref)
            elif chunk.type == "insert":
                ins.update(hyp)
    return subs.most_common(top), dels.most_common(top), ins.most_common(top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="name in data/manifests (without .csv)")
    ap.add_argument("--model", default="small")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--language", default="en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--condition", default="clean", choices=["clean", "noise", "speed"])
    ap.add_argument("--noise", default="white", choices=["white", "pink", "babble", "file"])
    ap.add_argument("--noise-file", default=None)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=1.25)
    ap.add_argument("--limit", type=int, default=0, help="random subset size (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalizer", default="whisper", choices=["whisper", "basic"])
    ap.add_argument("--name", default=None, help="run name (default built from the settings)")
    args = ap.parse_args()

    import jiwer
    from faster_whisper import WhisperModel

    df = pd.read_csv(MANIFESTS / f"{args.manifest}.csv")
    if args.limit and args.limit < len(df):
        df = df.sample(n=args.limit, random_state=args.seed).reset_index(drop=True)
    cond = {"clean": "clean", "noise": f"{args.noise}{args.snr:g}dB", "speed": f"speed{args.speed:g}"}[args.condition]
    name = args.name or f"{args.manifest}_{args.model}_{args.compute_type}_b{args.beam}_{cond}"
    norm, norm_name = get_normalizer(args.normalizer if args.language == "en" else "basic")
    rng = np.random.default_rng(args.seed)
    babble_pool = pd.read_csv(MANIFESTS / f"{args.manifest}.csv").path.to_numpy()

    t = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type, cpu_threads=args.threads)
    load_s = time.perf_counter() - t
    model.transcribe(np.zeros(SR, dtype=np.float32), language=args.language)  # warm-up

    rows, refs, hyps = [], [], []
    total_audio = total_proc = 0.0
    for i, row in enumerate(df.itertuples()):
        audio = load_audio(row.path)
        if args.condition == "noise":
            audio = add_noise(audio, args.snr, args.noise, rng, babble_pool, args.noise_file)
        elif args.condition == "speed":
            audio = change_speed(audio, args.speed)
        dur = len(audio) / SR
        t = time.perf_counter()
        segments, _ = model.transcribe(audio, language=args.language, beam_size=args.beam,
                                       condition_on_previous_text=False, vad_filter=False)
        hyp_raw = " ".join(s.text.strip() for s in segments)
        proc = time.perf_counter() - t
        ref, hyp = norm(str(row.text)), norm(hyp_raw)
        if not ref:
            continue
        w = jiwer.process_words(ref, hyp)
        rows.append({"id": getattr(row, "id", i), "ref": ref, "hyp": hyp, "hyp_raw": hyp_raw,
                     "n_words": len(ref.split()), "S": w.substitutions, "D": w.deletions, "I": w.insertions,
                     "wer": w.wer, "cer": jiwer.cer(ref, hyp) if hyp else 1.0,
                     "audio_s": round(dur, 2), "proc_s": round(proc, 3), "rtf": round(proc / dur, 3)})
        refs.append(ref)
        hyps.append(hyp)
        total_audio += dur
        total_proc += proc
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(df)}  running WER {np.sum([r['S'] + r['D'] + r['I'] for r in rows]) / np.sum([r['n_words'] for r in rows]):.3f}")

    out = jiwer.process_words(refs, hyps)
    N = sum(r["n_words"] for r in rows)
    summary = {
        "run": name, "manifest": args.manifest, "condition": cond, "model": args.model,
        "compute_type": args.compute_type, "beam": args.beam, "language": args.language,
        "normalizer": norm_name, "utterances": len(rows), "ref_words": N,
        "wer": out.wer, "cer": jiwer.cer(refs, hyps),
        "substitutions": out.substitutions, "deletions": out.deletions, "insertions": out.insertions,
        "audio_s": round(total_audio, 1), "proc_s": round(total_proc, 1),
        "rtf": total_proc / total_audio, "model_load_s": round(load_s, 1),
        "settings": vars(args),
    }
    RESULTS.joinpath("asr").mkdir(parents=True, exist_ok=True)
    write_json(summary, RESULTS / "asr" / f"{name}.json")
    utts = pd.DataFrame(rows)
    utts.to_csv(RESULTS / "asr" / f"{name}_utts.csv", index=False)

    per_utt = [jiwer.process_words(r, h) for r, h in zip(refs, hyps)]
    subs, dels, ins = error_tables(per_utt)
    lines = [f"# Error analysis: {name}", "",
             f"WER {out.wer:.3f} | CER {summary['cer']:.3f} | S {out.substitutions} | D {out.deletions} | "
             f"I {out.insertions} | N {N} | RTF {summary['rtf']:.3f}", "",
             "## Most frequent substitutions", "", "| reference | recognised as | count |", "|---|---|---|"]
    lines += [f"| {r} | {h} | {c} |" for (r, h), c in subs]
    lines += ["", "## Most frequently deleted words", "", "| word | count |", "|---|---|"]
    lines += [f"| {w} | {c} |" for w, c in dels]
    lines += ["", "## Most frequently inserted words", "", "| word | count |", "|---|---|"]
    lines += [f"| {w} | {c} |" for w, c in ins]
    lines += ["", "## Worst utterances (transcription examples)", ""]
    for r in utts.sort_values("wer", ascending=False).head(5).itertuples():
        lines += [f"- **WER {r.wer:.2f}**", f"  - REF: {r.ref}", f"  - HYP: {r.hyp}"]
    (RESULTS / "asr" / f"{name}_errors.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n{name}\n  WER {out.wer:.3f}  CER {summary['cer']:.3f}  (S {out.substitutions}, D {out.deletions}, "
          f"I {out.insertions}, N {N})\n  RTF {summary['rtf']:.3f}  ({total_proc:.0f} s for {total_audio:.0f} s audio)")


if __name__ == "__main__":
    main()

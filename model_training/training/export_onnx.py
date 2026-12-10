"""Puts WavLM Base+ and our trained head into one model, exports it to ONNX, quantizes it
to int8, and checks how much accuracy we lose and how much speed and size we gain.

    python training/export_onnx.py                  # full export + comparison
    python training/export_onnx.py --eval-clips 300 # compare on fewer test clips (faster)

What it makes:
    checkpoints/emotion_fp32.onnx                intermediate fp32 ONNX model
    ../application/models/emotion_int8.onnx      quantized live app model (override with --out-dir)
    ../application/models/emotion_meta.json      label order & model metadata
    results/emotion/quantization.json            fp32 vs int8: size, latency per 3 s window, accuracy/UAR
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import CHECKPOINTS, LABELS, MANIFESTS, MODELS, RESULTS, SR, emotion_metrics, load_audio, write_json
from model import EmotionHead, WavLMEmotion

WAVLM = "microsoft/wavlm-base-plus"


def build(random_init: bool = False, checkpoint: Path | None = None):
    from transformers import AutoFeatureExtractor, WavLMConfig, WavLMModel

    if random_init:  # only for the self-test (nothing to download)
        wavlm, normalize = WavLMModel(WavLMConfig()), False
        head = EmotionHead()
    else:
        fe = AutoFeatureExtractor.from_pretrained(WAVLM)
        normalize = bool(getattr(fe, "do_normalize", False))
        wavlm = WavLMModel.from_pretrained(WAVLM)
        ckpt_path = checkpoint or (CHECKPOINTS / "emotion_head.pt")
        if not ckpt_path.exists() and (MODELS / "emotion_head.pt").exists():
            ckpt_path = MODELS / "emotion_head.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu")
        assert ckpt["labels"] == LABELS, "label order changed since training"
        head = EmotionHead(**ckpt["config"])
        head.load_state_dict(ckpt["state_dict"])
    wavlm.config.output_hidden_states = True
    model = WavLMEmotion(wavlm, head, normalize).eval()
    return model, normalize


def export(model, path):
    dummy = torch.randn(1, 3 * SR) * 0.05
    torch.onnx.export(
        model, (dummy,), str(path),
        input_names=["input_values"], output_names=["logits"],
        dynamic_axes={"input_values": {1: "samples"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )


def quantize(fp32, int8):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    # We only quantize MatMul/Gemm. They hold almost all the transformer weights, and keeping
    # the conv feature encoder in fp32 avoids problems with ConvInteger support.
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])


def session(path, threads=2):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def latency(sess, n=30):
    x = (np.random.randn(1, 3 * SR) * 0.05).astype(np.float32)
    sess.run(None, {"input_values": x})
    times = []
    for _ in range(n):
        t = time.perf_counter()
        sess.run(None, {"input_values": x})
        times.append((time.perf_counter() - t) * 1000)
    return {"mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-clips", type=int, default=0, help="0 = all CREMA-D test clips")
    ap.add_argument("--self-test", action="store_true", help="random weights, checks the export only")
    ap.add_argument("--checkpoint", type=Path, default=None, help="path to emotion_head.pt")
    ap.add_argument("--out-dir", type=Path, default=MODELS, help="where to write emotion_int8.onnx and emotion_meta.json")
    args = ap.parse_args()

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.self_test:
        fp32, int8 = CHECKPOINTS / "selftest_fp32.onnx", CHECKPOINTS / "selftest_int8.onnx"
    else:
        fp32, int8 = CHECKPOINTS / "emotion_fp32.onnx", out_dir / "emotion_int8.onnx"
    model, normalize = build(random_init=args.self_test, checkpoint=args.checkpoint)

    print("Exporting to ONNX ...")
    export(model, fp32)
    print("Quantizing to int8 ...")
    quantize(fp32, int8)

    s32, s8 = session(fp32), session(int8)
    x = (np.random.randn(1, int(2.3 * SR)) * 0.05).astype(np.float32)  # a different length on purpose
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    diff = float(np.abs(s32.run(None, {"input_values": x})[0] - ref).max())
    print(f"PyTorch vs ONNX fp32 max |diff| = {diff:.2e}")

    report = {
        "size_mb": {"fp32": fp32.stat().st_size / 1e6, "int8": int8.stat().st_size / 1e6},
        "latency_3s_window": {"fp32": latency(s32), "int8": latency(s8)},
        "pytorch_vs_onnx_max_abs_diff": diff,
    }

    if not args.self_test:
        meta = {"labels": LABELS, "sample_rate": SR, "normalize_inside_model": normalize,
                "encoder": WAVLM, "window_s": 3.0}
        (out_dir / "emotion_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        import pandas as pd
        df = pd.read_csv(MANIFESTS / "cremad.csv")
        df = df[df.split == "test"]
        if args.eval_clips:
            df = df.sample(n=min(args.eval_clips, len(df)), random_state=0)
        y = df.label.map({l: i for i, l in enumerate(LABELS)}).to_numpy()
        preds = {"fp32": [], "int8": []}
        for p in df.path:
            a = load_audio(p)[: 6 * SR][None, :]
            preds["fp32"].append(int(np.argmax(s32.run(None, {"input_values": a})[0])))
            preds["int8"].append(int(np.argmax(s8.run(None, {"input_values": a})[0])))
        for k in preds:
            m = emotion_metrics(y, np.array(preds[k]))
            report[f"cremad_test_{k}"] = {"accuracy": m["accuracy"], "uar": m["uar"], "macro_f1": m["macro_f1"]}
        report["prediction_agreement_fp32_int8"] = float(np.mean(np.array(preds["fp32"]) == np.array(preds["int8"])))
        write_json(report, RESULTS / "emotion" / "quantization.json")

    print(json.dumps(report, indent=2))
    print(f"\nLive app model: {int8}")


if __name__ == "__main__":
    main()

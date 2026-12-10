"""Saves the features once so training is fast later (WavLM itself stays frozen).

    python training/extract_features.py --dataset cremad  --kind wavlm
    python training/extract_features.py --dataset ravdess --kind wavlm
    python training/extract_features.py --dataset cremad  --kind egemaps
    python training/extract_features.py --dataset ravdess --kind egemaps

wavlm   : the mean-pooled output of all 13 hidden states (input embedding + 12 layers),
          shape (N, 13, 768), saved as float16.
egemaps : 88 eGeMAPSv02 functionals from openSMILE, shape (N, 88).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from tqdm import tqdm

from common import FEATURES, LABELS, MANIFESTS, SR, load_audio, load_manifest

WAVLM = "microsoft/wavlm-base-plus"


def wavlm_extractor(device: str):
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel

    fe = AutoFeatureExtractor.from_pretrained(WAVLM)
    model = WavLMModel.from_pretrained(WAVLM).to(device).eval()

    @torch.inference_mode()
    def run(audio: np.ndarray) -> np.ndarray:
        inputs = fe(audio, sampling_rate=SR, return_tensors="pt")
        out = model(inputs["input_values"].to(device), output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)[0]  # (13, T, 768)
        return hs.mean(dim=1).float().cpu().numpy()      # (13, 768)

    return run


def egemaps_extractor():
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    names = list(smile.feature_names)

    def run(audio: np.ndarray) -> np.ndarray:
        return smile.process_signal(audio, SR).to_numpy()[0].astype(np.float32)

    run.names = names
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="manifest name in data/manifests, e.g. cremad")
    ap.add_argument("--kind", choices=["wavlm", "egemaps"], required=True)
    ap.add_argument("--max-seconds", type=float, default=6.0, help="crop long clips (centre)")
    ap.add_argument("--device", default=None, help="cuda / cpu (auto if omitted)")
    args = ap.parse_args()

    df = load_manifest(MANIFESTS / f"{args.dataset}.csv")
    if args.kind == "wavlm":
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading {WAVLM} on {device} ...")
        run = wavlm_extractor(device)
    else:
        run = egemaps_extractor()

    feats, keep = [], []
    max_len = int(args.max_seconds * SR)
    t0 = time.time()
    for i, row in enumerate(tqdm(df.itertuples(), total=len(df), desc=f"{args.kind}:{args.dataset}")):
        try:
            audio = load_audio(row.path)
        except Exception as exc:
            print("  skip", row.path, exc)
            continue
        if len(audio) > max_len:
            s = (len(audio) - max_len) // 2
            audio = audio[s:s + max_len]
        if len(audio) < SR // 4:
            audio = np.pad(audio, (0, SR // 4 - len(audio)))
        feats.append(run(audio))
        keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    X = np.stack(feats)
    if args.kind == "wavlm":
        X = X.astype(np.float16)
    y = df.label.map({l: i for i, l in enumerate(LABELS)}).to_numpy()

    FEATURES.mkdir(parents=True, exist_ok=True)
    out = FEATURES / f"{args.dataset}_{args.kind}.npz"
    extra = {"feature_names": np.array(run.names)} if args.kind == "egemaps" else {}
    np.savez_compressed(out, X=X, y=y, split=df.split.to_numpy().astype(str),
                        path=df.path.to_numpy().astype(str), actor=df.actor.to_numpy(), **extra)
    print(f"Saved {X.shape} to {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

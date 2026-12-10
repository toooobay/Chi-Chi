"""Trains the 6-class emotion head on the cached WavLM features (CREMA-D) and tests it on CREMA-D and RAVDESS.

    python training/train_head.py                 # 3 seeds, keeps the one with the best validation UAR
    python training/train_head.py --seeds 0 --epochs 30

What it makes:
    checkpoints/emotion_head.pt                head weights + config (used by export_onnx.py)
    results/emotion/wavlm_head_*.json          accuracy, UAR, macro-F1, per-class, confusion matrix
    results/emotion/wavlm_head_*_cm.png        confusion matrix figures for the report
    results/emotion/wavlm_layer_weights.png    which WavLM layers the head relies on
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import torch
from torch import nn

from common import (CHECKPOINTS, FEATURES, LABELS, RESULTS, emotion_metrics, report_metrics,
                    save_confusion_png, write_json)
from model import EmotionHead


def load(name):
    d = np.load(FEATURES / f"{name}_wavlm.npz", allow_pickle=False)
    return d["X"].astype(np.float32), d["y"].astype(np.int64), d["split"]


def predict(model, X, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i:i + batch])).argmax(1).numpy())
    return np.concatenate(out)


def train_one(seed, Xtr, ytr, Xva, yva, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EmotionHead(hidden=args.hidden, dropout=args.dropout)
    counts = np.bincount(ytr, minlength=len(LABELS))
    weights = torch.tensor(len(ytr) / (len(LABELS) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)  # weighted cross-entropy
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)

    best, best_uar, bad_epochs, history = None, -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        total = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = emotion_metrics(yva, predict(model, Xva))
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_uar": val["uar"],
                        "val_acc": val["accuracy"]})
        if val["uar"] > best_uar:
            best_uar, best, bad_epochs = val["uar"], copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    model.load_state_dict(best)
    print(f"  seed {seed}: best val UAR {best_uar:.3f} after {len(history)} epochs")
    return model, best_uar, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    args = ap.parse_args()

    X, y, split = load("cremad")
    tr, va, te = split == "train", split == "val", split == "test"
    print(f"CREMA-D clips: train {tr.sum()}, val {va.sum()}, test {te.sum()}")

    runs = [train_one(s, X[tr], y[tr], X[va], y[va], args) for s in args.seeds]
    out_dir = RESULTS / "emotion"
    seed_results = []
    for (model, val_uar, _), seed in zip(runs, args.seeds):
        m = emotion_metrics(y[te], predict(model, X[te]))
        seed_results.append({"seed": seed, "val_uar": val_uar, "test_uar": m["uar"],
                             "test_acc": m["accuracy"], "test_macro_f1": m["macro_f1"]})
    best_i = int(np.argmax([r[1] for r in runs]))
    model, _, history = runs[best_i]

    print("\nResults (best seed on validation):")
    results = {}
    tests = {"cremad_test": (X[te], y[te])}
    if (FEATURES / "ravdess_wavlm.npz").exists():
        Xr, yr, _ = load("ravdess")
        tests["ravdess"] = (Xr, yr)
    else:
        print("  (no ravdess_wavlm.npz yet: run extract_features.py --dataset ravdess --kind wavlm)")
    for name, (Xt, yt) in tests.items():
        m = emotion_metrics(yt, predict(model, Xt))
        report_metrics(f"WavLM head / {name}", m)
        results[name] = m
        write_json(m, out_dir / f"wavlm_head_{name}.json")
        save_confusion_png(m["confusion_matrix"], LABELS, out_dir / f"wavlm_head_{name}_cm.png",
                           f"WavLM Base+ head - {name}")

    summary = {"seeds": seed_results,
               "test_uar_mean": float(np.mean([r["test_uar"] for r in seed_results])),
               "test_uar_std": float(np.std([r["test_uar"] for r in seed_results])),
               "best_seed": args.seeds[best_i], "history": history, "args": vars(args),
               "layer_weights": model.layer_weights().detach().numpy().round(4).tolist()}
    write_json(summary, out_dir / "wavlm_head_training.json")
    print(f"  CREMA-D test UAR over seeds: {summary['test_uar_mean']:.3f} +/- {summary['test_uar_std']:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.bar(range(13), summary["layer_weights"], color="#3a86ff")
    ax.set_xticks(range(13), ["emb"] + [str(i) for i in range(1, 13)])
    ax.set_xlabel("WavLM Base+ layer")
    ax.set_ylabel("learned weight")
    fig.tight_layout()
    fig.savefig(out_dir / "wavlm_layer_weights.png", dpi=160)

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS / "emotion_head.pt"
    torch.save({"state_dict": model.state_dict(), "config": model.config, "labels": LABELS}, ckpt_path)
    print(f"\nSaved head to {ckpt_path}. Next: python training/export_onnx.py")


if __name__ == "__main__":
    main()

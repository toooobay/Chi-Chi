"""Baseline: 88 eGeMAPS features (openSMILE) + SVM and LightGBM classifiers.

    python training/train_baseline.py

It uses the same CREMA-D actor split and the same RAVDESS test set as the WavLM head,
so the numbers can be compared directly. Hyper-parameters are picked on the validation split.
"""
from __future__ import annotations

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (FEATURES, LABELS, RESULTS, emotion_metrics, report_metrics, save_confusion_png,
                    write_json)


def load(name):
    d = np.load(FEATURES / f"{name}_egemaps.npz", allow_pickle=False)
    return np.nan_to_num(d["X"].astype(np.float32)), d["y"], d["split"]


def main():
    X, y, split = load("cremad")
    tr, va, te = split == "train", split == "val", split == "test"
    tests = {"cremad_test": (X[te], y[te])}
    if (FEATURES / "ravdess_egemaps.npz").exists():
        Xr, yr, _ = load("ravdess")
        tests["ravdess"] = (Xr, yr)

    candidates = {}
    # --- SVM (RBF), C chosen on validation UAR ---
    best = None
    for C in [0.1, 0.3, 1, 3, 10, 30]:
        clf = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        uar = emotion_metrics(y[va], clf.predict(X[va]))["uar"]
        if best is None or uar > best[0]:
            best = (uar, C, clf)
    print(f"SVM: best C={best[1]} (val UAR {best[0]:.3f})")
    candidates["egemaps_svm"] = (best[2], {"C": best[1], "val_uar": best[0]})

    # --- LightGBM ---
    try:
        from lightgbm import LGBMClassifier
        best = None
        for leaves in [15, 31, 63]:
            clf = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=leaves,
                                 class_weight="balanced", subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, random_state=0, verbose=-1)
            clf.fit(X[tr], y[tr])
            uar = emotion_metrics(y[va], clf.predict(X[va]))["uar"]
            if best is None or uar > best[0]:
                best = (uar, leaves, clf)
        print(f"LightGBM: best num_leaves={best[1]} (val UAR {best[0]:.3f})")
        candidates["egemaps_lgbm"] = (best[2], {"num_leaves": best[1], "val_uar": best[0]})
    except ImportError:
        print("lightgbm not installed; skipping")

    out = RESULTS / "emotion"
    print("\nResults:")
    for name, (clf, params) in candidates.items():
        for tname, (Xt, yt) in tests.items():
            m = emotion_metrics(yt, clf.predict(Xt))
            m["params"] = params
            report_metrics(f"{name} / {tname}", m)
            write_json(m, out / f"{name}_{tname}.json")
            save_confusion_png(m["confusion_matrix"], LABELS, out / f"{name}_{tname}_cm.png",
                               f"{name} - {tname}")


if __name__ == "__main__":
    main()

"""Emotion worker: ONNX WavLM Base+ and our head -> openSMILE loudness -> mood rules.

What capture.py puts in the queue:
    {"kind": "window", "audio": float32[48000], "t_end": wall time of last sample}
    {"kind": "silence", "t_end": ...}
    {"kind": "reset"}   (new session)
We send {"type": "emotion", ...} messages back on the shared output queue.
"""
from __future__ import annotations

import json
import queue
import time

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class EmotionModel:
    """Small wrapper so we can also use the ONNX model in tests and scripts."""

    def __init__(self, model_path, meta_path, threads: int = 2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        meta = json.loads(open(meta_path, encoding="utf-8").read())
        self.labels = meta["labels"]

    def predict(self, audio: np.ndarray) -> np.ndarray:
        logits = self.sess.run(None, {self.input_name: audio[None, :].astype(np.float32)})[0][0]
        return softmax(logits)


def emotion_process(cfg_dict: dict, in_q, out_q, stop_event) -> None:
    from backend.config import from_dict
    from backend.mood_rules import LABELS, MoodTracker

    cfg = from_dict(cfg_dict)
    model_path, meta_path = cfg.path(cfg.emotion_model), cfg.path(cfg.emotion_meta)
    model = None
    if model_path.exists() and meta_path.exists():
        t0 = time.perf_counter()
        model = EmotionModel(model_path, meta_path, cfg.emotion_threads)
        if model.labels != LABELS:
            raise ValueError(f"Model labels {model.labels} do not match mood rules {LABELS}")
        model.predict(np.zeros(cfg.sample_rate * 3, dtype=np.float32))  # warm-up
        out_q.put({"type": "status", "level": "info", "source": "emotion",
                   "message": f"Emotion model loaded ({time.perf_counter() - t0:.1f} s)",
                   "emotion_ready": True})
    else:
        out_q.put({"type": "status", "level": "warning", "source": "emotion", "emotion_ready": False,
                   "message": f"No emotion model at {model_path.name}. Train it first "
                              "(see SETUP_GUIDE.md, Part 4). Transcription still works."})

    smile = None
    if cfg.use_opensmile:
        try:
            import opensmile
            smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                    feature_level=opensmile.FeatureLevel.Functionals)
            smile.process_signal(np.zeros(cfg.sample_rate, dtype=np.float32), cfg.sample_rate)  # warm-up
        except Exception as exc:  # carry on without loudness
            out_q.put({"type": "status", "level": "warning", "source": "emotion",
                       "message": f"openSMILE unavailable ({exc}); calm/confident use emotion only"})

    tracker = MoodTracker(cfg.ema_alpha, cfg.mood_hold_s, cfg.loudness_calib_s, cfg.happy_excited_threshold)
    tracker.reset(time.time())

    while not stop_event.is_set():
        try:
            item = in_q.get(timeout=0.5)
        except queue.Empty:
            continue
        if item["kind"] == "reset":
            tracker.reset(time.time())
            continue
        if item["kind"] == "silence":
            msg = tracker.update_silence(time.time())
            out_q.put({"type": "emotion", **msg, "t_audio_end": item["t_end"], "t_sent": time.time()})
            continue
        if model is None:
            continue

        audio = item["audio"]
        t0 = time.perf_counter()
        probs = model.predict(audio)
        t_model = time.perf_counter() - t0
        loudness = pitch = None
        if smile is not None:
            feats = smile.process_signal(audio, cfg.sample_rate)
            loudness = float(feats["loudness_sma3_amean"].iloc[0])
            pitch = float(feats["F0semitoneFrom27.5Hz_sma3nz_amean"].iloc[0])
        proc = time.perf_counter() - t0
        msg = tracker.update(probs, loudness, time.time())
        now = time.time()
        out_q.put({
            "type": "emotion", **msg,
            "pitch_semitones": None if pitch is None else round(pitch, 2),
            "speech_ratio": round(item.get("speech_ratio", 1.0), 2),
            "t_audio_end": item["t_end"], "t_sent": now,
            "latency_ms": round((now - item["t_end"]) * 1000, 1),   # emotion update delay
            "model_ms": round(t_model * 1000, 1),
            "proc_ms": round(proc * 1000, 1),
            "rtf": round(proc / (len(audio) / cfg.sample_rate), 4),
        })

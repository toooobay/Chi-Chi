"""All the settings for the live app.

The numbers here are the starting values from our System Design chapter.
To change one, put it in `config.json` in the project folder instead of editing this file, e.g.

    {"asr_model": "base", "asr_language": "id", "ema_alpha": 0.4}
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # --- audio capture -------------------------------------------------
    sample_rate: int = 16_000          # both models expect 16 kHz mono
    block_ms: int = 20                 # capture callback block (320 samples)
    ring_seconds: float = 40.0         # size of the shared ring buffer

    # --- voice activity detection (Silero VAD) -------------------------
    vad_chunk: int = 512               # 32 ms at 16 kHz (fixed by Silero)
    vad_threshold: float = 0.5         # speech probability threshold
    vad_min_silence_ms: int = 500      # utterance ends after this much silence
    vad_speech_pad_ms: int = 200       # margin kept before speech start
    max_utterance_s: float = 20.0      # long utterances are split at a quiet point

    # --- emotion branch ------------------------------------------------
    emotion_model: str = "models/emotion_int8.onnx"
    emotion_meta: str = "models/emotion_meta.json"
    emotion_window_s: float = 3.0      # last 3 s of audio
    emotion_hop_s: float = 0.5         # one update every 0.5 s
    emotion_min_speech_s: float = 1.0  # need at least 1 s of speech in the window
    emotion_threads: int = 2
    use_opensmile: bool = True         # loudness for the calm/confident rules

    # --- mood rules ----------------------------------------------------
    ema_alpha: float = 0.3             # new value 30 %, running value 70 %
    mood_hold_s: float = 2.0           # a new mood must hold 2 s before it shows
    listening_after_s: float = 3.0     # no speech for 3 s -> "listening"
    loudness_calib_s: float = 30.0     # user's own loudness average, first 30 s
    happy_excited_threshold: float = 0.6

    # --- transcription branch (faster-whisper) --------------------------
    asr_model: str = "small"           # fallback below if real-time factor > 1
    asr_fallback_model: str = "base"
    asr_device: str = "cpu"            # "cuda" if you have an NVIDIA GPU
    asr_compute_type: str = "int8"
    asr_language: str = "en"           # "id" for Indonesian
    asr_beam_partial: int = 1
    asr_beam_final: int = 5
    asr_partial_every_s: float = 1.0
    asr_rtf_switch: float = 1.0        # switch to fallback when RTF stays above this
    asr_cpu_threads: int = 4
    asr_queue_size: int = 8

    # --- app -----------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000
    sessions_dir: str = "sessions"
    save_raw_audio: bool = False       # off by default (privacy)

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else ROOT / p

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    path = Path(path) if path else ROOT / "config.json"
    if path.exists():
        overrides = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Config)}
        for key, value in overrides.items():
            if key not in known:
                raise KeyError(f"Unknown setting in {path.name}: {key}")
            setattr(cfg, key, value)
    return cfg


def from_dict(d: dict) -> Config:
    cfg = Config()
    for k, v in d.items():
        setattr(cfg, k, v)
    return cfg

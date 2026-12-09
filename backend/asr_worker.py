"""Speech recognition worker (faster-whisper with local agreement).

While someone is talking, capture.py sends us the whole utterance so far about
once a second (a "partial"). We decode it with beam size 1 and only confirm the
words that the last two decodes agree on (local agreement, Machacek et al., 2023).
When the VAD says the utterance is over (a "final"), we decode it one more time
with beam size 5 and that becomes the final text.
"""
from __future__ import annotations

import queue
import re
import time
from collections import deque

import numpy as np

_PUNCT = re.compile(r"[^\w']+", re.UNICODE)


def _norm(word: str) -> str:
    return _PUNCT.sub("", word.lower())


class LocalAgreement:
    """Keeps the words that two decodes in a row agree on."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.prev: list[str] = []
        self.confirmed: list[str] = []

    def update(self, words: list[str]) -> tuple[list[str], list[str]]:
        n = 0
        for a, b in zip(self.prev, words):
            if _norm(a) != _norm(b):
                break
            n += 1
        if n > len(self.confirmed):
            # confirmed words only get added, never taken back
            self.confirmed = self.confirmed + words[len(self.confirmed):n]
        self.prev = words
        provisional = words[len(self.confirmed):] if len(words) > len(self.confirmed) else []
        return list(self.confirmed), provisional


def load_whisper(name: str, cfg):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device=cfg.asr_device, compute_type=cfg.asr_compute_type,
                        cpu_threads=cfg.asr_cpu_threads)


def transcribe(model, audio: np.ndarray, cfg, beam: int, final: bool):
    segments, _info = model.transcribe(
        audio,
        language=cfg.asr_language,
        task="transcribe",
        beam_size=beam,
        word_timestamps=True,
        condition_on_previous_text=False,     # otherwise one wrong phrase can keep repeating
        vad_filter=final,                     # extra check on finals (audio is already cut by our VAD)
        vad_parameters={"min_silence_duration_ms": 500} if final else None,
        temperature=0.0 if not final else [0.0, 0.2, 0.4],
    )
    words = []
    for seg in segments:  # the decoding actually happens in this loop
        for w in seg.words or []:
            words.append({"w": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2),
                          "p": round(w.probability, 3)})
    return [w for w in words if w["w"]]


def asr_process(cfg_dict: dict, in_q, out_q, stop_event) -> None:
    from backend.config import from_dict

    cfg = from_dict(cfg_dict)
    sr = cfg.sample_rate
    model_name = cfg.asr_model
    t0 = time.perf_counter()
    try:
        model = load_whisper(model_name, cfg)
    except Exception as exc:
        out_q.put({"type": "status", "level": "error", "source": "asr", "asr_ready": False,
                   "message": f"Could not load Whisper '{model_name}': {exc}"})
        return
    transcribe(model, np.zeros(sr, dtype=np.float32), cfg, 1, False)  # warm-up
    out_q.put({"type": "status", "level": "info", "source": "asr", "asr_ready": True,
               "message": f"Whisper {model_name} ({cfg.asr_compute_type}) loaded "
                          f"({time.perf_counter() - t0:.1f} s)", "asr_model": model_name})

    agreement = LocalAgreement()
    current_utt = None
    recent_rtf: deque = deque(maxlen=5)

    while not stop_event.is_set():
        try:
            item = in_q.get(timeout=0.5)
        except queue.Empty:
            continue
        if item["kind"] == "reset":
            agreement.reset()
            current_utt = None
            recent_rtf.clear()
            continue

        audio = item["audio"]
        dur = len(audio) / sr
        if dur < 0.3:
            continue
        if item["utt_id"] != current_utt:
            agreement.reset()
            current_utt = item["utt_id"]
        final = item["kind"] == "final"

        t_start = time.perf_counter()
        words = transcribe(model, audio, cfg, cfg.asr_beam_final if final else cfg.asr_beam_partial, final)
        proc = time.perf_counter() - t_start
        rtf = proc / dur
        now = time.time()
        common = {"type": "transcript", "utt_id": item["utt_id"], "final": final,
                  "audio_s": round(dur, 2), "proc_ms": round(proc * 1000, 1), "rtf": round(rtf, 3),
                  "t_audio_end": item["t_end"], "t_sent": now,
                  "latency_ms": round((now - item["t_end"]) * 1000, 1), "asr_model": model_name}
        if final:
            out_q.put({**common, "text": " ".join(w["w"] for w in words), "words": words,
                       "confirmed": "", "provisional": "", "reason": item.get("reason")})
            agreement.reset()
            current_utt = None
            recent_rtf.append(rtf)
        else:
            confirmed, provisional = agreement.update([w["w"] for w in words])
            out_q.put({**common, "confirmed": " ".join(confirmed), "provisional": " ".join(provisional)})
            recent_rtf.append(rtf)

        # if this model can't keep up with live speech, switch to the smaller one
        if (model_name != cfg.asr_fallback_model and len(recent_rtf) == recent_rtf.maxlen
                and float(np.median(recent_rtf)) > cfg.asr_rtf_switch):
            out_q.put({"type": "status", "level": "warning", "source": "asr",
                       "message": f"Whisper {model_name} is slower than real time "
                                  f"(RTF {np.median(recent_rtf):.2f}); switching to {cfg.asr_fallback_model}"})
            model_name = cfg.asr_fallback_model
            model = load_whisper(model_name, cfg)
            recent_rtf.clear()
            out_q.put({"type": "status", "level": "info", "source": "asr", "asr_model": model_name,
                       "message": f"Now using Whisper {model_name}"})

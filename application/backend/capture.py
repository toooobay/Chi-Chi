"""Audio capture: microphone -> 16 kHz ring buffer -> Silero VAD -> the two workers.

The sounddevice callback only copies each 20 ms block into a queue so it
returns fast and we don't lose audio. Everything else (resampling, VAD and
deciding what to send to the workers) runs in the main loop of this process.
"""
from __future__ import annotations

import queue
import time
from pathlib import Path

import numpy as np


class RingBuffer:
    """Fixed size float32 buffer. Positions are counted in samples since the start."""

    def __init__(self, size: int):
        self.buf = np.zeros(size, dtype=np.float32)
        self.size = size
        self.total = 0  # samples written since start

    def write(self, x: np.ndarray) -> None:
        n = len(x)
        if n >= self.size:
            self.buf[:] = x[-self.size:]
            self.total += n
            return
        start = self.total % self.size
        end = start + n
        if end <= self.size:
            self.buf[start:end] = x
        else:
            k = self.size - start
            self.buf[start:] = x[:k]
            self.buf[: n - k] = x[k:]
        self.total += n

    def read(self, start_abs: int, end_abs: int) -> np.ndarray:
        start_abs = max(start_abs, self.total - self.size, 0)
        end_abs = min(end_abs, self.total)
        n = end_abs - start_abs
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        s = start_abs % self.size
        if s + n <= self.size:
            return self.buf[s:s + n].copy()
        k = self.size - s
        return np.concatenate([self.buf[s:], self.buf[: n - k]])


def put_latest(q, item) -> None:
    """Throw away anything the worker hasn't picked up yet, so it always gets the newest audio."""
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


def list_input_devices() -> list[dict]:
    import sounddevice as sd
    devices = []
    default_in = sd.default.device[0] if sd.default.device else None
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            hostapi = sd.query_hostapis(d["hostapi"])["name"]
            devices.append({"id": i, "name": d["name"], "hostapi": hostapi,
                            "default_samplerate": d["default_samplerate"],
                            "is_default": i == default_in})
    return devices


def capture_process(cfg_dict: dict, device, emo_q, asr_q, out_q, stop_event,
                    raw_audio_path: str | None = None) -> None:
    try:
        _capture(cfg_dict, device, emo_q, asr_q, out_q, stop_event, raw_audio_path)
    except Exception as exc:  # e.g. PortAudio is missing or the VAD model didn't load
        out_q.put({"type": "status", "level": "error", "source": "capture",
                   "message": f"Audio capture failed: {exc}", "mic_active": False})


def _capture(cfg_dict, device, emo_q, asr_q, out_q, stop_event, raw_audio_path) -> None:
    import sounddevice as sd
    import soxr
    import torch
    from silero_vad import load_silero_vad

    from backend.config import from_dict

    cfg = from_dict(cfg_dict)
    sr = cfg.sample_rate
    torch.set_num_threads(1)
    vad = load_silero_vad(onnx=True)  # the ONNX version is lighter and doesn't start extra threads

    blocks: queue.Queue = queue.Queue(maxsize=500)  # ~10 s of 20 ms blocks

    def callback(indata, frames, time_info, status):  # this runs on PortAudio's thread
        try:
            blocks.put_nowait((time.time(), indata[:, 0].copy(), bool(status)))
        except queue.Full:
            pass  # counted as lost audio further down

    # try 16 kHz first, if the device can't do that use its own rate and resample
    stream_rate = sr
    try:
        sd.check_input_settings(device=device, samplerate=sr, channels=1, dtype="float32")
    except Exception:
        info = sd.query_devices(device, "input")
        stream_rate = int(info["default_samplerate"])
    resampler = None if stream_rate == sr else soxr.ResampleStream(stream_rate, sr, 1, dtype="float32")
    blocksize = int(stream_rate * cfg.block_ms / 1000)

    ring = RingBuffer(int(cfg.ring_seconds * sr))
    hop = int(cfg.emotion_hop_s * sr)
    win = int(cfg.emotion_window_s * sr)
    min_silence_chunks = int(cfg.vad_min_silence_ms / 1000 * sr / cfg.vad_chunk)
    pad = int(cfg.vad_speech_pad_ms / 1000 * sr)
    partial_every = int(cfg.asr_partial_every_s * sr)
    max_utt = int(cfg.max_utterance_s * sr)

    vad_pending = np.zeros(0, dtype=np.float32)
    vad_pos = 0                 # sample index of the next VAD chunk
    speech_flags: list[tuple[int, bool]] = []   # (chunk start, is_speech) for the emotion window
    in_speech = False
    silence_run = 0
    utt_start = None            # absolute sample index
    utt_probs: list[tuple[int, float]] = []
    utt_id = 0
    last_partial_at = 0
    last_emotion_at = 0
    last_speech_abs = 0         # sample index of the latest speech chunk
    last_level_sent = 0.0
    lost_blocks = 0
    raw_writer = None

    if raw_audio_path:
        import soundfile as sf
        Path(raw_audio_path).parent.mkdir(parents=True, exist_ok=True)
        raw_writer = sf.SoundFile(raw_audio_path, "w", samplerate=sr, channels=1, subtype="PCM_16")

    def end_utterance(end_abs: int, t_wall: float, reason: str):
        nonlocal utt_start, utt_id, utt_probs
        audio = ring.read(utt_start, end_abs)
        item = {"kind": "final", "utt_id": utt_id, "audio": audio, "t_end": t_wall,
                "t_start_session": (utt_start / sr), "reason": reason}
        try:
            asr_q.put(item, timeout=2.0)
            out_q.put({"type": "utterance_queued", "utt_id": utt_id})
        except queue.Full:
            out_q.put({"type": "status", "level": "warning", "source": "capture",
                       "message": "Transcription is falling behind; an utterance was not transcribed."})
        utt_id += 1
        utt_probs = []

    try:
        with sd.InputStream(device=device, samplerate=stream_rate, channels=1, dtype="float32",
                            blocksize=blocksize, callback=callback):
            out_q.put({"type": "status", "level": "info", "source": "capture",
                       "message": f"Microphone on ({stream_rate} Hz)", "mic_active": True})
            while not stop_event.is_set():
                try:
                    t_wall, block, overflow = blocks.get(timeout=0.2)
                except queue.Empty:
                    continue
                if overflow:
                    lost_blocks += 1
                if resampler is not None:
                    block = resampler.resample_chunk(block)
                ring.write(block)
                if raw_writer is not None:
                    raw_writer.write(block)
                vad_pending = np.concatenate([vad_pending, block])

                # ---- VAD on 512-sample chunks ----------------------------------
                while len(vad_pending) >= cfg.vad_chunk:
                    chunk, vad_pending = vad_pending[: cfg.vad_chunk], vad_pending[cfg.vad_chunk:]
                    prob = float(vad(torch.from_numpy(chunk), sr).item())
                    is_speech = prob >= cfg.vad_threshold
                    speech_flags.append((vad_pos, is_speech))
                    if is_speech:
                        last_speech_abs = vad_pos + cfg.vad_chunk
                        silence_run = 0
                        if not in_speech:
                            in_speech = True
                            utt_start = max(vad_pos - pad, ring.total - ring.size, 0)
                            last_partial_at = vad_pos
                            out_q.put({"type": "vad", "speaking": True, "t": t_wall})
                    elif in_speech:
                        silence_run += 1
                    if in_speech:
                        utt_probs.append((vad_pos, prob))
                    vad_pos += cfg.vad_chunk

                    if in_speech and silence_run >= min_silence_chunks:
                        in_speech = False
                        end_utterance(vad_pos, t_wall, "silence")
                        out_q.put({"type": "vad", "speaking": False, "t": t_wall})
                    elif in_speech and vad_pos - utt_start >= max_utt:
                        # cut long utterances at the quietest chunk in the last 1.5 s
                        recent = [(p, s) for s, p in utt_probs if s >= vad_pos - int(1.5 * sr)]
                        split_at = min(recent)[1] + cfg.vad_chunk if recent else vad_pos
                        end_utterance(split_at, t_wall, "max_length")
                        utt_start = split_at
                        last_partial_at = vad_pos

                # only keep the flags inside the emotion window
                cutoff = ring.total - win
                while speech_flags and speech_flags[0][0] < cutoff:
                    speech_flags.pop(0)

                # ---- emotion: newest 3 s window every 0.5 s -------------------
                if ring.total - last_emotion_at >= hop:
                    last_emotion_at = ring.total
                    speech_samples = sum(cfg.vad_chunk for _, s in speech_flags if s)
                    if speech_samples >= cfg.emotion_min_speech_s * sr:
                        put_latest(emo_q, {"kind": "window", "audio": ring.read(ring.total - win, ring.total),
                                           "t_end": t_wall, "speech_ratio": speech_samples / win})
                    elif (ring.total - last_speech_abs) / sr >= cfg.listening_after_s:
                        put_latest(emo_q, {"kind": "silence", "t_end": t_wall})

                # ---- transcription: growing utterance every 1 s ----------------
                if in_speech and vad_pos - last_partial_at >= partial_every:
                    last_partial_at = vad_pos
                    if asr_q.empty():  # skip this partial if the worker is busy, a newer one comes soon
                        try:
                            asr_q.put_nowait({"kind": "partial", "utt_id": utt_id,
                                              "audio": ring.read(utt_start, ring.total), "t_end": t_wall})
                        except queue.Full:
                            pass

                # ---- mic level for the "mic active" indicator (5 per second) ----
                if t_wall - last_level_sent >= 0.2:
                    last_level_sent = t_wall
                    rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
                    out_q.put({"type": "level", "db": round(20 * np.log10(rms), 1),
                               "speaking": in_speech})
                if lost_blocks:
                    out_q.put({"type": "status", "level": "warning", "source": "capture",
                               "message": f"Audio overflow: {lost_blocks} block(s) lost"})
                    lost_blocks = 0

            if in_speech and utt_start is not None:
                end_utterance(ring.total, time.time(), "stopped")
    except Exception as exc:  # e.g. the mic was unplugged or permission was denied
        out_q.put({"type": "status", "level": "error", "source": "capture",
                   "message": f"Microphone error: {exc}", "mic_active": False})
    finally:
        if raw_writer is not None:
            raw_writer.close()
        out_q.put({"type": "status", "level": "info", "source": "capture",
                   "message": "Microphone off", "mic_active": False})

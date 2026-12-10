"""Run the real capture loop on synthetic audio with a fake microphone and a fake VAD."""
import queue
import sys
import threading
import time
import types

import numpy as np

from backend.config import Config


def test_capture_sends_utterances_partials_and_emotion_windows(monkeypatch):
    sr = 16000
    # 1 s silence, 4.5 s "speech" (loud noise), 4 s silence
    signal = np.concatenate([np.zeros(sr), np.random.default_rng(0).normal(0, 0.3, int(4.5 * sr)),
                             np.zeros(4 * sr)]).astype(np.float32)

    class FakeStream:
        def __init__(self, callback, blocksize, **kw):
            self.cb, self.bs = callback, blocksize
        def __enter__(self):
            def feed():
                for i in range(0, len(signal), self.bs):
                    self.cb(signal[i:i + self.bs, None], self.bs, None, None)
                    time.sleep(0.002)   # ~10x faster than real time
            threading.Thread(target=feed, daemon=True).start()
            return self
        def __exit__(self, *a):
            return False

    fake_sd = types.SimpleNamespace(InputStream=FakeStream, check_input_settings=lambda **kw: None)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    class FakeVad:
        def __call__(self, chunk, sr):
            import torch
            return torch.tensor([[1.0 if float(chunk.abs().mean()) > 0.05 else 0.0]])
    import silero_vad
    monkeypatch.setattr(silero_vad, "load_silero_vad", lambda **kw: FakeVad())

    from backend.capture import capture_process
    cfg = Config(emotion_window_s=3.0, listening_after_s=1.0)
    emo_q, asr_q, out_q = queue.Queue(maxsize=1), queue.Queue(maxsize=8), queue.Queue()
    stop = threading.Event()
    emo_items, asr_items = [], []

    def drain():
        while not stop.is_set():
            for q, sink in ((emo_q, emo_items), (asr_q, asr_items)):
                try:
                    sink.append(q.get_nowait())
                except queue.Empty:
                    pass
            time.sleep(0.001)
    threading.Thread(target=drain, daemon=True).start()
    t = threading.Thread(target=capture_process, args=(cfg.to_dict(), None, emo_q, asr_q, out_q, stop))
    t.start()
    time.sleep(len(signal) / 320 * 0.002 + 1.5)
    stop.set()
    t.join(5)

    finals = [i for i in asr_items if i["kind"] == "final"]
    partials = [i for i in asr_items if i["kind"] == "partial"]
    windows = [i for i in emo_items if i["kind"] == "window"]
    silences = [i for i in emo_items if i["kind"] == "silence"]
    assert len(finals) == 1
    # utterance = 4.5 s speech + 200 ms pad + ~500 ms silence tail
    assert 4.8 < len(finals[0]["audio"]) / sr < 5.6
    assert len(partials) >= 2
    assert windows and all(sr <= len(w["audio"]) <= 3 * sr for w in windows)
    assert any(len(w["audio"]) == 3 * sr for w in windows)
    assert silences, "listening marker after silence"
    msgs = []
    while not out_q.empty():
        msgs.append(out_q.get())
    assert any(m["type"] == "utterance_queued" for m in msgs)
    assert [m["speaking"] for m in msgs if m["type"] == "vad"] == [True, False]

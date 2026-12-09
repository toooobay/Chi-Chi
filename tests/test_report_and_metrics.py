import numpy as np

from backend.report import build_report


def test_report():
    s = {"id": "x", "mode": "practice", "started_at": 0.0, "ended_at": 60.0, "config": {"asr_language": "en"},
         "moods": [{"t": 0, "mood": "calm", "top_emotion": "neutral", "latency_ms": 300, "rtf": 0.1},
                   {"t": 30, "mood": "nervous", "top_emotion": "fear", "latency_ms": 500, "rtf": 0.2}],
         "transcripts": [{"final": True, "text": "um so I think this is like good", "audio_s": 30.0,
                          "latency_ms": 900, "rtf": 0.3},
                         {"final": False, "latency_ms": 700, "rtf": 0.2}]}
    r = build_report(s)
    assert r["words"] == 8
    assert r["words_per_minute"] == 16.0
    assert r["fillers"] == {"um": 1, "like": 1, "so": 1}
    assert r["hedges"] == {"i think": 1}
    assert r["mood_time_percent"] == {"calm": 50.0, "nervous": 50.0}
    assert r["latency"]["emotion_update_ms"]["median"] == 400.0


def test_emotion_metrics():
    from training.common import emotion_metrics
    m = emotion_metrics([0, 0, 1, 1, 2, 2], [0, 0, 1, 0, 2, 2])
    assert abs(m["accuracy"] - 5 / 6) < 1e-9
    assert abs(m["uar"] - (1 + 0.5 + 1) / 3) < 1e-9


def test_normalizer_and_error_tables():
    import importlib.util, pathlib, sys
    root = pathlib.Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("exp_common", root / "experiments" / "common.py")
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)
    assert exp.basic_normalize("Hello, World! It's  'fine'-ish.") == "hello world it's fine ish"

    sys.modules.setdefault("common", exp)
    spec2 = importlib.util.spec_from_file_location("eval_asr", root / "experiments" / "eval_asr.py")
    ev = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ev)
    import jiwer
    out = [jiwer.process_words("the cat sat on a mat", "the bat sat on a mat"),
           jiwer.process_words("we will meet at noon", "we will meet noon"),
           jiwer.process_words("good morning", "good morning everyone")]
    subs, dels, ins = ev.error_tables(out)
    assert subs == [(("cat", "bat"), 1)] and dels == [("at", 1)] and ins == [("everyone", 1)]

    rng = np.random.default_rng(0)
    x = np.sin(np.linspace(0, 200, 16000)).astype(np.float32) * 0.3
    y = ev.add_noise(x, 10.0, "white", rng)
    snr = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert abs(snr - 10.0) < 0.1

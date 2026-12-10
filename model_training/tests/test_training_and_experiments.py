import importlib.util
import pathlib
import sys

import numpy as np


def test_emotion_metrics():
    from training.common import emotion_metrics
    m = emotion_metrics([0, 0, 1, 1, 2, 2], [0, 0, 1, 0, 2, 2])
    assert abs(m["accuracy"] - 5 / 6) < 1e-9
    assert abs(m["uar"] - (1 + 0.5 + 1) / 3) < 1e-9


def test_normalizer_and_error_tables():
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

import numpy as np

from backend.mood_rules import LABELS, MoodTracker, rule_mood


def p(**kw):
    v = np.full(len(LABELS), 0.01)
    for k, x in kw.items():
        v[LABELS.index(k)] = x
    return v / v.sum()


def test_rules_top_to_bottom():
    assert rule_mood(p(fear=0.5), None, None) == "nervous"
    assert rule_mood(p(anger=0.5), None, None) == "tense"
    assert rule_mood(p(disgust=0.5), None, None) == "tense"
    assert rule_mood(p(happy=0.9), None, None) == "excited"
    assert rule_mood(p(happy=0.4, neutral=0.3), None, None) == "confident"
    assert rule_mood(p(sad=0.6), None, None) == "low_energy"
    assert rule_mood(p(neutral=0.7), 1.2, 1.0) == "confident"
    assert rule_mood(p(neutral=0.7), 0.8, 1.0) == "calm"
    assert rule_mood(p(neutral=0.7), 1.0, 1.0) == "calm"     # "at or below" average


def test_hold_prevents_flicker():
    t = MoodTracker(ema_alpha=1.0, hold_s=2.0)
    t.reset(0.0)
    assert t.update(p(neutral=0.9), 0.5, 0.5)["mood"] == "calm"        # leaving listening: immediate
    assert t.update(p(fear=0.9), 0.5, 1.0)["mood"] == "calm"           # candidate only
    assert t.update(p(fear=0.9), 0.5, 2.0)["mood"] == "calm"
    assert t.update(p(fear=0.9), 0.5, 3.1)["mood"] == "nervous"        # held >= 2 s
    assert t.update_silence(4.0)["mood"] == "listening"


def test_ema_smoothing():
    t = MoodTracker(ema_alpha=0.3, hold_s=0.0)
    t.reset(0.0)
    t.update(p(neutral=0.9), None, 0.1)
    out = t.update(p(fear=0.9), None, 0.6)
    # one fearful window is not enough to beat 70 % of the running neutral estimate
    assert out["top_emotion"] == "neutral"


def test_loudness_baseline_freezes_after_calibration():
    t = MoodTracker(calib_s=30.0)
    t.reset(0.0)
    t.update(p(neutral=0.9), 1.0, 5.0)
    t.update(p(neutral=0.9), 3.0, 10.0)
    assert t.loud_baseline == 2.0
    t.update(p(neutral=0.9), 100.0, 40.0)
    assert t.loud_baseline == 2.0

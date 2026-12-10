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

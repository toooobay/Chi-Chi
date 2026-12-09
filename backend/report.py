"""Builds the summary after a session from the session log (no raw audio needed)."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

# Whisper often leaves out fillers like "um" and "uh", so the real counts can be higher.
FILLERS = {
    "en": ["um", "uh", "erm", "er", "ah", "like", "you know", "i mean", "basically", "actually", "so"],
    "id": ["eh", "em", "ehm", "anu", "apa", "gitu", "kayak", "jadi", "terus", "nah", "ya"],
}
HEDGES = {
    "en": ["i think", "maybe", "kind of", "sort of", "i guess", "probably", "perhaps"],
    "id": ["mungkin", "kayaknya", "sepertinya", "agak", "kurang lebih"],
}


def _count_phrases(text: str, phrases: list[str]) -> dict:
    text = " " + re.sub(r"[^\w' ]+", " ", text.lower()) + " "
    counts = {}
    for p in phrases:
        n = len(re.findall(r"(?<=\s)" + re.escape(p) + r"(?=\s)", text))
        if n:
            counts[p] = n
    return counts


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "mean": round(float(a.mean()), 1), "median": round(float(np.median(a)), 1),
            "p90": round(float(np.percentile(a, 90)), 1), "max": round(float(a.max()), 1)}


def build_report(session: dict) -> dict:
    lang = session.get("config", {}).get("asr_language", "en")
    start, end = session["started_at"], session.get("ended_at") or session["started_at"]
    duration = max(end - start, 1e-6)

    finals = [t for t in session.get("transcripts", []) if t.get("final")]
    text = " ".join(t.get("text", "") for t in finals).strip()
    n_words = len(text.split())
    speaking_s = sum(t.get("audio_s", 0.0) for t in finals)
    wpm = n_words / (speaking_s / 60) if speaking_s > 5 else None

    # how long each mood was shown (a mood lasts until the next update)
    moods = session.get("moods", [])
    mood_time: Counter = Counter()
    for a, b in zip(moods, moods[1:] + [{"t": end}]):
        mood_time[a["mood"]] += max(b["t"] - a["t"], 0)
    total_mood = sum(mood_time.values()) or 1
    mood_share = {m: round(100 * s / total_mood, 1) for m, s in mood_time.most_common()}
    emo_counts = Counter(m["top_emotion"] for m in moods if m.get("top_emotion"))

    emo_lat = [m["latency_ms"] for m in moods if m.get("latency_ms") is not None]
    emo_rtf = [m["rtf"] for m in moods if m.get("rtf") is not None]
    partials = [t for t in session.get("transcripts", []) if not t.get("final")]

    tips = []
    if wpm is not None and wpm > 170:
        tips.append(f"Speaking rate was about {wpm:.0f} words per minute; many speakers aim for roughly 120-160.")
    if wpm is not None and wpm < 100:
        tips.append(f"Speaking rate was about {wpm:.0f} words per minute, which may sound slow to some listeners.")
    share_tense = mood_share.get("nervous", 0) + mood_share.get("tense", 0)
    if share_tense > 30:
        tips.append("The pet estimated a tense-sounding voice for a large part of the session. "
                    "Slowing down and pausing between points may help.")

    return {
        "session_id": session["id"],
        "mode": session.get("mode"),
        "duration_s": round(duration, 1),
        "speaking_s": round(speaking_s, 1),
        "words": n_words,
        "words_per_minute": None if wpm is None else round(wpm, 1),
        "fillers": _count_phrases(text, FILLERS.get(lang, [])),
        "hedges": _count_phrases(text, HEDGES.get(lang, [])),
        "mood_time_percent": mood_share,
        "top_emotion_counts": dict(emo_counts.most_common()),
        "latency": {
            "emotion_update_ms": _stats(emo_lat),
            "emotion_rtf": _stats(emo_rtf),
            "transcript_partial_ms": _stats([t["latency_ms"] for t in partials]),
            "transcript_final_ms": _stats([t["latency_ms"] for t in finals]),
            "asr_rtf": _stats([t["rtf"] for t in session.get("transcripts", [])]),
        },
        "tips": tips,
        "disclaimer": "Moods are estimates of how the voice sounds, not facts about how you feel. "
                      "Noise, accent, language and personal speaking style affect them.",
        "transcript": text,
    }

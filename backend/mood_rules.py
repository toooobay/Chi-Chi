"""Smooths the 6 emotion probabilities and turns them into a mood for the pet.

The rules (from "Mood rules" in our System Design) are checked top to bottom and the first match wins:
    Nervous     fear is the top emotion
    Tense       anger or disgust is the top emotion
    Excited     happy is the top emotion with probability >= 0.6
    Confident   happy below 0.6, or neutral with loudness above the user's average
    Low energy  sad is the top emotion
    Calm        neutral with loudness at or below the user's average
    Listening   no speech for 3 s
The thresholds are starting values. We'll tune them after the user tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
MOODS = ["nervous", "tense", "excited", "confident", "low_energy", "calm", "listening"]

# We only describe how the voice sounds, never what the user feels.
MOOD_TEXT = {
    "nervous": "Your voice may sound a little tense or shaky",
    "tense": "Your voice may sound forceful or strained",
    "excited": "Higher vocal energy, upbeat delivery",
    "confident": "Steady, assured-sounding delivery",
    "low_energy": "Your voice may sound flat or quiet",
    "calm": "Relaxed, even-sounding delivery",
    "listening": "Listening...",
    "unknown": "Not enough speech yet",
}


def rule_mood(probs: np.ndarray, loudness: float | None, loud_baseline: float | None,
              happy_thr: float = 0.6) -> str:
    """Turns the (smoothed) emotion probabilities into one mood."""
    top = LABELS[int(np.argmax(probs))]
    p_top = float(np.max(probs))
    if top == "fear":
        return "nervous"
    if top in ("anger", "disgust"):
        return "tense"
    if top == "happy":
        return "excited" if p_top >= happy_thr else "confident"
    if top == "sad":
        return "low_energy"
    # neutral
    if loudness is not None and loud_baseline is not None and loudness > loud_baseline:
        return "confident"
    return "calm"


@dataclass
class MoodTracker:
    """Does the EMA smoothing, the user's loudness baseline and the 2 s wait before the mood changes."""
    ema_alpha: float = 0.3
    hold_s: float = 2.0
    calib_s: float = 30.0
    happy_thr: float = 0.6

    smoothed: np.ndarray | None = None
    shown: str = "listening"
    candidate: str | None = None
    candidate_since: float = 0.0
    session_start: float | None = None
    _loud_values: list = field(default_factory=list)
    loud_baseline: float | None = None

    def reset(self, now: float) -> None:
        self.smoothed = None
        self.shown = "listening"
        self.candidate = None
        self.session_start = now
        self._loud_values = []
        self.loud_baseline = None

    def _update_baseline(self, loudness: float | None, now: float) -> None:
        if loudness is None:
            return
        if self.session_start is None:
            self.session_start = now
        # collect values for the first `calib_s` seconds of the session and use the average
        # so far. After that the baseline stays fixed.
        if now - self.session_start <= self.calib_s or not self._loud_values:
            self._loud_values.append(float(loudness))
            self.loud_baseline = float(np.mean(self._loud_values))

    def _apply_hold(self, mood: str, now: float, immediate: bool = False) -> str:
        if immediate or mood == self.shown:
            self.shown = mood
            self.candidate = None
            return self.shown
        if mood != self.candidate:
            self.candidate, self.candidate_since = mood, now
        if now - self.candidate_since >= self.hold_s or self.shown == "listening":
            # leave "listening" straight away so the pet reacts when you start talking
            self.shown, self.candidate = mood, None
        return self.shown

    def update(self, probs: np.ndarray, loudness: float | None, now: float) -> dict:
        probs = np.asarray(probs, dtype=np.float64)
        if self.smoothed is None:
            self.smoothed = probs.copy()
        else:
            self.smoothed = self.ema_alpha * probs + (1 - self.ema_alpha) * self.smoothed
        self._update_baseline(loudness, now)
        raw_mood = rule_mood(self.smoothed, loudness, self.loud_baseline, self.happy_thr)
        shown = self._apply_hold(raw_mood, now)
        top = int(np.argmax(self.smoothed))
        return {
            "mood": shown,
            "candidate_mood": raw_mood,
            "mood_text": MOOD_TEXT[shown],
            "top_emotion": LABELS[top],
            "confidence": float(self.smoothed[top]),
            "probs": {l: round(float(p), 4) for l, p in zip(LABELS, self.smoothed)},
            "raw_probs": {l: round(float(p), 4) for l, p in zip(LABELS, probs)},
            "loudness": None if loudness is None else round(float(loudness), 4),
            "loudness_baseline": None if self.loud_baseline is None else round(self.loud_baseline, 4),
        }

    def update_silence(self, now: float) -> dict:
        self.smoothed = None  # start over when the user talks again
        shown = self._apply_hold("listening", now, immediate=True)
        return {"mood": shown, "candidate_mood": shown, "mood_text": MOOD_TEXT[shown],
                "top_emotion": None, "confidence": None, "probs": None}

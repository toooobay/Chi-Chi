"""Helper functions for the ASR experiments."""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.common import SR, load_audio, write_json  # noqa: E402,F401

DATA = ROOT / "data"
MANIFESTS = DATA / "manifests"
RESULTS = ROOT / "results"


def basic_normalize(text: str) -> str:
    """Lower case, remove punctuation (apostrophes stay) and squash extra spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("-", " ")
    text = re.sub(r"[^\w' ]+", " ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_normalizer(kind: str):
    """'whisper' uses Whisper's English normalizer (numbers, spellings). If that fails we use 'basic'."""
    if kind == "whisper":
        try:
            from transformers import WhisperTokenizer
            tok = WhisperTokenizer.from_pretrained("openai/whisper-small")
            tok.normalize("test 1")  # check that it actually works
            return lambda t: basic_normalize(tok.normalize(t)), "whisper"
        except Exception as exc:
            print(f"(Whisper normalizer unavailable: {exc}; using basic)")
    return basic_normalize, "basic"

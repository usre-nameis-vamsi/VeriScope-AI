"""Feature extraction utilities for VeriScope AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# Negation and contrast tokens that carry critical truthfulness signal.
NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "no",
        "nor",
        "not",
        "never",
        "neither",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "scarcely",
        "barely",
        "cannot",
        "without",
        "against",
        "but",
        "however",
        "yet",
        "don't",
        "doesn't",
        "didn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "won't",
        "wouldn't",
        "couldn't",
        "shouldn't",
        "haven't",
        "hasn't",
        "hadn't",
        "can't",
        "mustn't",
    }
)

NEGATION_SAFE_STOP_WORDS: list[str] = sorted(ENGLISH_STOP_WORDS - NEGATION_TOKENS)


@dataclass(frozen=True)
class TFIDFConfig:
    """Configuration for TF-IDF vectorization inside an sklearn Pipeline."""

    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    max_features: int | None = 25000
    sublinear_tf: bool = True
    stop_words_mode: str = "none"  # "none", "english", or "negation_safe"
    token_pattern: str = r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9'-]*\b"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ngram_range"] = list(self.ngram_range)
        return data


def resolve_stop_words(mode: str) -> str | list[str] | None:
    """Resolve stop-word configuration mode into a TfidfVectorizer argument."""
    if mode == "none":
        return None
    if mode == "english":
        return "english"
    if mode == "negation_safe":
        return NEGATION_SAFE_STOP_WORDS
    raise ValueError(f"Unsupported stop_words_mode: {mode!r}")


def build_tfidf_vectorizer(config: TFIDFConfig | None = None) -> TfidfVectorizer:
    """Create an unfitted TfidfVectorizer ready for Pipeline training."""
    cfg = config or TFIDFConfig()
    return TfidfVectorizer(
        lowercase=False,  # Handled explicitly by TextPreprocessor
        ngram_range=cfg.ngram_range,
        min_df=cfg.min_df,
        max_df=cfg.max_df,
        max_features=cfg.max_features,
        sublinear_tf=cfg.sublinear_tf,
        stop_words=resolve_stop_words(cfg.stop_words_mode),
        token_pattern=cfg.token_pattern,
    )

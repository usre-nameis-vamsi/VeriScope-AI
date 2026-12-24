"""Deterministic, negation-preserving text preprocessing for claim classification."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_UNICODE_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Serializable configuration for deterministic claim preprocessing."""

    unicode_normalization: str = "NFKC"
    lowercase: bool = True
    normalize_urls: bool = True
    remove_control_chars: bool = True
    preserve_punctuation: bool = True
    preserve_negation: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def clean_text(text: object, config: PreprocessingConfig | None = None) -> str:
    """Clean and normalize a single statement deterministically.

    Handles missing/NaN inputs safely, applies NFKC Unicode normalization,
    standardizes smart quotes and dashes, replaces URLs with a ``<url>``
    placeholder, strips control characters, and collapses whitespace while
    preserving negation words and meaningful punctuation.
    """
    cfg = config or PreprocessingConfig()

    if text is None:
        return ""
    if isinstance(text, float) and np.isnan(text):
        return ""

    value = str(text)
    if value.strip().lower() == "nan" and not isinstance(text, str):
        return ""

    if cfg.unicode_normalization:
        value = unicodedata.normalize(cfg.unicode_normalization, value)

    value = value.translate(_UNICODE_PUNCT_TRANSLATION)

    if cfg.remove_control_chars:
        value = _CONTROL_CHAR_RE.sub(" ", value)

    if cfg.normalize_urls:
        value = _URL_RE.sub(" <url> ", value)

    if cfg.lowercase:
        value = value.lower()

    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer applying ``clean_text`` to an iterable."""

    def __init__(
        self,
        unicode_normalization: str = "NFKC",
        lowercase: bool = True,
        normalize_urls: bool = True,
        remove_control_chars: bool = True,
        preserve_punctuation: bool = True,
        preserve_negation: bool = True,
    ) -> None:
        self.unicode_normalization = unicode_normalization
        self.lowercase = lowercase
        self.normalize_urls = normalize_urls
        self.remove_control_chars = remove_control_chars
        self.preserve_punctuation = preserve_punctuation
        self.preserve_negation = preserve_negation

    def get_config(self) -> PreprocessingConfig:
        return PreprocessingConfig(
            unicode_normalization=self.unicode_normalization,
            lowercase=self.lowercase,
            normalize_urls=self.normalize_urls,
            remove_control_chars=self.remove_control_chars,
            preserve_punctuation=self.preserve_punctuation,
            preserve_negation=self.preserve_negation,
        )

    def fit(self, X: Iterable[object], y: object = None) -> "TextPreprocessor":
        """Stateless transformer; no parameters are learned from data."""
        return self

    def transform(self, X: Iterable[object]) -> list[str]:
        """Clean each input text string deterministically."""
        cfg = self.get_config()
        return [clean_text(item, cfg) for item in X]

"""Shared VADER tone scoring for the MD&A / transcript ingestion jobs.

VADER (MIT) is used because Loughran-McDonald needs a commercial license. It is
NOT finance-specific: ``FieldDefinition`` descriptions must say so.
"""

from __future__ import annotations

import re
from functools import lru_cache

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from rivus.core.infra.process.state import register_process_cache

# A simple end-of-sentence boundary split -- good enough to bound each VADER
# call to sentence-scale text (see `vader_tone_score`'s docstring for why
# that matters); does not need to be a real NLP sentence tokenizer.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def _analyzer() -> SentimentIntensityAnalyzer:
    """Built once per process -- VADER's analyzer loads a ~7,500-term lexicon
    at construction, not something to redo per filing/transcript."""
    return SentimentIntensityAnalyzer()


register_process_cache("rivus.adapters.local.text_tone._analyzer", _analyzer.cache_clear)


def nltk_sentiment_analyzer():
    """NLTK's VADER analyzer for the social adapters, downloading its lexicon on first use.

    Without the ``vader_lexicon`` data file the constructor raises ``LookupError``; the
    download is idempotent (NLTK skips installed corpora).
    """
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer as NltkAnalyzer

    try:
        return NltkAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        return NltkAnalyzer()


def vader_tone_score(text: str) -> float:
    """Length-weighted VADER ``pos - neg`` tone of ``text``, scored sentence by sentence.

    Not VADER's ``compound``: it saturates to +-1.0 on document-scale text, leaving no
    cross-sectional variance. Not whole-document scoring either: VADER is quadratic in text
    length (>200 s at 1M chars), per-sentence calls keep it linear. Close to, but not bit-for-bit
    identical with, a whole-document score.

    General-purpose social-media sentiment, NOT finance-specific (Loughran-McDonald needs a paid
    commercial license); callers must say so in their ``FieldDefinition`` descriptions. On
    MD&A/transcript prose the practical range is about +-0.1 to +-0.3, not [-1, 1].

    Raises:
        ValueError: empty or whitespace-only ``text`` (the caller's extraction failed; distinct
            from neutral tone, so never returned as ``0.0``).
    """
    if not text.strip():
        raise ValueError("vader_tone_score requires non-empty text")

    sentences = [sentence for sentence in _SENTENCE_BOUNDARY_RE.split(text) if sentence.strip()]
    if not sentences:
        sentences = [text]

    analyzer = _analyzer()
    weighted_sum = 0.0
    total_weight = 0.0
    for sentence in sentences:
        scores = analyzer.polarity_scores(sentence)
        weight = len(sentence)
        weighted_sum += (scores["pos"] - scores["neg"]) * weight
        total_weight += weight
    return weighted_sum / total_weight

"""FMP ingestion constants."""

from __future__ import annotations

CLIENT_FMP_TRANSCRIPT = "fmp_transcript"

# Paid-vendor `PeriodFetchSource` clients. Same `<VENDOR>_<KEY>_ENV =
# "<VENDOR>_<KEY>"` shape as ORATS_TOKEN_ENV/POLYGON_API_KEY_ENV above. Absent
# => the real HTTP client fails loudly (no silent skip/stub).
FMP_API_KEY_ENV = "FMP_API_KEY"

FMP_TRANSCRIPT_TONE_SCORE = "fmp_transcript_tone_score"

FMP_TRANSCRIPT_LENGTH = "fmp_transcript_length"

FMP_TRANSCRIPT_FIELD_NAMES: tuple[str, ...] = (
    FMP_TRANSCRIPT_TONE_SCORE,
    FMP_TRANSCRIPT_LENGTH,
)

FMP_TRANSCRIPT_FETCH_FIELD_ID: dict[str, str] = {
    FMP_TRANSCRIPT_TONE_SCORE: "vader_tone_score(transcript_text)",
    FMP_TRANSCRIPT_LENGTH: "len(transcript_text)",
}

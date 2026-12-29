"""User-described event universe filter — scores Polymarket contracts with the owner's model.

LLM scores are cached on disk for 24 h.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from rivus.core.infra.token_usage import TokenUsage
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    contract_life_end,
)
from rivus.core.prediction_markets.data.word_match import contains_any_word
from rivus.core.prediction_markets.discovery.constant import (
    AI_EVENTS_ASSET_CLASS as AI_EVENTS_ASSET_CLASS,
)
from rivus.core.prediction_markets.discovery.constant import (
    DESCRIBED_EVENTS_ASSET_CLASS as DESCRIBED_EVENTS_ASSET_CLASS,
)
from rivus.core.prediction_markets.discovery.constant import (
    SEMANTIC_EVENT_ASSET_CLASSES as SEMANTIC_EVENT_ASSET_CLASSES,
)
from rivus.core.prediction_markets.scoring_token_budget import ScoringTokenBudget

if TYPE_CHECKING:
    from anthropic.types import TextBlockParam

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a prediction market analyst. Score each contract 0.0–1.0 for how well it matches"
    " the trading criteria. Respond with a JSON array only, no other text:"
    ' [{"instrument_id": "...", "score": 0.8, "rationale": "..."}]'
)
_CACHE_TTL_SECONDS = 86400


def _cache_dir() -> Path:
    d = Path(os.path.expanduser("~/.trading_bot/ai_events_cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(
    criteria: str,
    exclude_keywords: tuple[str, ...],
    specs: Sequence[PredictionContractSpec],
) -> str:
    raw = (
        criteria
        + "|"
        + ",".join(sorted(exclude_keywords))
        + "|"
        + ",".join(sorted(s.instrument_id for s in specs))
    )
    return hashlib.sha256(raw.encode()).hexdigest()


class AiEventsFilterError(ValueError):
    """A described-events filter field holds the wrong JSON type."""


@dataclass(frozen=True)
class AiEventsFilter:
    """Rolling universe filter that scores Polymarket contracts with the owner's model.

    ``exclude_keywords`` drop an instrument id containing one as a whole word, case-insensitive
    (list plurals explicitly); ``min_ai_score`` is 0.0 to 1.0.
    """

    asset_class: str
    criteria: str
    exclude_keywords: tuple[str, ...] = field(default_factory=tuple)
    min_ai_score: float = 0.7
    max_contracts: Optional[int] = None

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "AiEventsFilter":
        if "asset_class" not in d:
            raise ValueError("AiEventsFilter: 'asset_class' is required")
        raw_asset_class = d["asset_class"]
        asset_class = str(raw_asset_class).strip().lower()
        if asset_class not in SEMANTIC_EVENT_ASSET_CLASSES:
            raise ValueError(
                "AiEventsFilter: 'asset_class' must be 'described_events' or legacy 'ai_events'"
            )
        criteria = str(d.get("criteria", "")).strip()
        if not criteria:
            raise ValueError("AiEventsFilter: 'criteria' must be a non-empty string")
        raw_keywords = d.get("exclude_keywords", ())
        if not isinstance(raw_keywords, (list, tuple)):
            raise AiEventsFilterError("AiEventsFilter: 'exclude_keywords' must be a list")
        min_ai_score = d.get("min_ai_score", 0.7)
        if not isinstance(min_ai_score, (int, float, str)):
            raise AiEventsFilterError("AiEventsFilter: 'min_ai_score' must be a number")
        max_contracts = d.get("max_contracts")
        if max_contracts is not None and not isinstance(max_contracts, int):
            raise AiEventsFilterError("AiEventsFilter: 'max_contracts' must be an integer")
        return cls(
            asset_class=asset_class,
            criteria=criteria,
            exclude_keywords=tuple(str(k) for k in raw_keywords),
            min_ai_score=float(min_ai_score),
            max_contracts=max_contracts,
        )

    def score_contracts(
        self,
        specs: Sequence[PredictionContractSpec],
        backtest_start: datetime,
        token_budget: ScoringTokenBudget,
        user_id: Optional[str] = None,
    ) -> List[str]:
        """Return instrument IDs passing the AI score threshold.

        ``token_budget`` is checked before and charged after the call (None skips enforcement).
        Returns instrument ids at or above the threshold, highest score first.
        """
        # Step 1 — Pre-filter: expired + keyword exclusions
        pre_filtered = [s for s in specs if contract_life_end(s) >= backtest_start]
        if self.exclude_keywords:
            pre_filtered = [
                s
                for s in pre_filtered
                if not contains_any_word(s.instrument_id, *self.exclude_keywords)
            ]

        if not pre_filtered:
            return []

        # Step 2 — Cache check
        key = _cache_key(self.criteria, self.exclude_keywords, pre_filtered)
        cache_file = _cache_dir() / f"{key}.json"

        parsed: List[Dict[str, Any]]
        if cache_file.exists():
            age = (
                datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
            ).total_seconds()
            if age < _CACHE_TTL_SECONDS:
                logger.info(
                    "ai_events_filter cache hit",
                    extra={"cache_key": key, "age_s": int(age)},
                )
                parsed = json.loads(cache_file.read_text())
                return self._apply_threshold(parsed, pre_filtered)

        # Step 3 — model call
        from anthropic.types import TextBlock

        scorer = token_budget.model_client(user_id)
        logger.info(
            "ai_events_filter calling model",
            extra={"model": scorer.model, "n_specs": len(pre_filtered)},
        )
        block1: TextBlockParam = {
            "type": "text",
            "text": "Contracts to score:\n"
            + "\n".join(_format_contract_for_scoring(s) for s in pre_filtered),
            "cache_control": {"type": "ephemeral"},
        }
        block2: TextBlockParam = {
            "type": "text",
            "text": f"Criteria: {self.criteria}",
        }

        if user_id and not token_budget.admits(user_id, scorer.model, datetime.now(timezone.utc)):
            return []

        response = scorer.client.messages.create(
            model=scorer.model,
            max_tokens=4096,
            extra_body=scorer.extra_body,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": [block1, block2]}],
        )
        try:
            blocks = [b for b in response.content if isinstance(b, TextBlock)]
            if len(blocks) != 1:
                raise TypeError(f"expected one text block, got {len(blocks)}")
            text = blocks[0].text
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Described events filter: the model returned invalid JSON: {text[:200]}"
                ) from exc
            # Cached before the charge: a charge that raises (e.g. a registry
            # blip) must not throw away a response that was already paid for.
            cache_file.write_text(json.dumps(parsed))
        finally:
            # Charged even when the response is unusable: the call was paid for.
            if user_id:
                usage = response.usage
                token_budget.charge(
                    TokenUsage(
                        user_id=user_id,
                        model=scorer.model,
                        operation_id=f"ai-events-filter:{uuid.uuid4()}",
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                        timestamp=datetime.now(timezone.utc).timestamp(),
                        cache_read_tokens=usage.cache_read_input_tokens or 0,
                        cache_creation_tokens=usage.cache_creation_input_tokens or 0,
                    )
                )

        # Step 4 — Filter and cap
        return self._apply_threshold(parsed, pre_filtered)

    def _apply_threshold(
        self,
        scored: List[Dict[str, Any]],
        pre_filtered: Sequence[PredictionContractSpec],
    ) -> List[str]:
        scores: Dict[str, float] = {item["instrument_id"]: float(item["score"]) for item in scored}
        passing = [s for s in pre_filtered if scores.get(s.instrument_id, 0.0) >= self.min_ai_score]
        passing.sort(key=lambda s: (-scores.get(s.instrument_id, 0.0), s.instrument_id))
        if self.max_contracts is not None:
            passing = passing[: self.max_contracts]
        return [s.instrument_id for s in passing]


def _format_contract_for_scoring(spec: PredictionContractSpec) -> str:
    """Return one compact JSON line with enough context for semantic matching."""
    payload: Dict[str, Any] = {
        "instrument_id": spec.instrument_id,
        "question": spec.question or spec.instrument_id,
        "expiry": spec.expiry.isoformat(),
    }
    if spec.event_url is not None:
        payload["polymarket_url"] = spec.event_url
    if spec.outcome_labels:
        payload["outcomes"] = list(spec.outcome_labels)
    if spec.category is not None:
        payload["category"] = spec.category
    if spec.tags:
        payload["tags"] = list(spec.tags)
    if spec.volume_usd is not None:
        payload["volume_usd"] = str(spec.volume_usd)
    if spec.liquidity_usd is not None:
        payload["liquidity_usd"] = str(spec.liquidity_usd)
    return "- " + json.dumps(payload, sort_keys=True)

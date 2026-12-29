"""Shared constants and chart-path validation for ``rivus-judge``."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from rivus.core.backtesting.decision_judge import JudgeError, JudgeErrorCode

# The sample log ships with this model_id so its output can never pass for a real agent's.
MADE_UP_MODEL_ID: Final[str] = "made-up-sample"
MADE_UP_BANNER: Final[str] = "SAMPLE: THESE DECISIONS ARE MADE UP"
# The last words of every chart this command writes.
_CHART_MARK: Final[bytes] = b">agent-trading</text>\n</svg>"


def chart_path(requested: Path | None, log: Path) -> Path:
    """Where to write, refusing to destroy the log or any file that is not a chart."""
    chart = requested or Path(f"{log.stem}.judge.svg")
    if chart.suffix.lower() != ".svg":
        raise JudgeError(
            JudgeErrorCode.BAD_CHART_PATH,
            f"the chart is an SVG, so {chart} would be misnamed",
            "pass a --chart name ending in .svg, and convert it to PNG to post it",
        )
    try:
        if chart.exists():
            if chart.samefile(log):
                problem = "is the decision log itself"
            else:
                ours = chart.read_bytes().rstrip().endswith(_CHART_MARK)
                problem = "" if ours else "exists and is not a chart from rivus-judge"
            if problem:
                raise JudgeError(
                    JudgeErrorCode.BAD_CHART_PATH,
                    f"{chart} {problem}",
                    "pass another --chart path",
                )
    except OSError as exc:
        raise JudgeError(
            JudgeErrorCode.BAD_CHART_PATH,
            f"cannot use {chart}: {exc}",
            "pass another --chart path",
        ) from exc
    return chart

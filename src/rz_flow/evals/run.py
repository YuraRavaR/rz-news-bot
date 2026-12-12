"""The eval Run: every case of the set through the AI once, results kept per run_id.

Started by hand only (``eval.yml``, in the production publish concurrency group:
Gemini's per-minute limit is shared per project, so an eval Run must never overlap
a Run). Each case is judged as of the day it was first judged, so relative dates
resolve as they did then. A case that fails is stored with its error and the Run goes
on; the daily quota stops it. At most one eval Run a day (UTC) on the production
model, whose 500 daily requests the channel needs.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, time
from typing import Protocol

import structlog

from rz_flow.ai import GeminiQuotaExhaustedError
from rz_flow.evals.models import EvalCase, EvalInput, EvalResult
from rz_flow.evals.store import TursoEvalStore
from rz_flow.models import AIDecision, Article

logger = structlog.get_logger(__name__)

# Between two Gemini calls: 100 cases take about 12 minutes, far below 15 RPM
PAUSE_SECONDS = 7.0

_NO_BODY = "no body stored"


class EvalAI(Protocol):
    """What an eval Run needs from the AI: GeminiAIFilter in production."""

    async def evaluate(
        self, article: Article, *, body_pl: str | None = None, now: datetime | None = None
    ) -> AIDecision: ...


class EvalRunRefusedError(Exception):
    """The production model already had its eval Run today."""


@dataclass
class EvalRunOutcome:
    run_id: str
    total: int
    answered: int = 0
    # Case ID → why it has no answer
    failed: dict[str, str] = field(default_factory=dict)
    # The case the daily quota stopped the Run at; it and the ones after have no result
    stopped_at: str | None = None


def make_run_id(now: datetime, model: str, input: EvalInput) -> str:
    return f"{now.astimezone(UTC):%Y%m%d-%H%M}-{model}-{input.value}"


def _article(case: EvalCase) -> Article:
    return Article(
        id=case.id,
        url=case.url,
        category=case.category,
        title_pl=case.title_pl,
        summary_pl=case.summary_pl,
    )


async def run_eval(
    store: TursoEvalStore,
    ai: EvalAI,
    case_ids: list[str],
    *,
    model: str,
    input: EvalInput,
    min_score: float,
    production_model: str,
    now: datetime,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> EvalRunOutcome:
    """Judge every case and store each answer (or failure) under a new run_id.

    Raises:
        EvalRunRefusedError: ``model`` is the production model and it already had an
            eval Run today (UTC).
    """
    if model == production_model:
        day_start = datetime.combine(now.astimezone(UTC).date(), time(), tzinfo=UTC)
        earlier = await store.runs_since(model, day_start)
        if earlier:
            raise EvalRunRefusedError(
                f"{model} already had an eval Run today ({', '.join(earlier)}); "
                "one a day leaves the daily quota to the channel"
            )

    run_id = make_run_id(now, model, input)
    cases = await store.cases(case_ids)
    outcome = EvalRunOutcome(run_id=run_id, total=len(cases))
    log = logger.bind(run_id=run_id)
    log.info("eval_run_started", cases=len(cases), model=model, input=input.value)

    def result(case: EvalCase, **fields: object) -> EvalResult:
        return EvalResult.model_validate(
            {
                "run_id": run_id,
                "case_id": case.id,
                "model": model,
                "input": input,
                "min_score": min_score,
                "run_at": now,
                **fields,
            }
        )

    called = False
    for case in cases:
        if input is EvalInput.FULL and not case.body_pl:
            outcome.failed[case.id] = _NO_BODY
            await store.save_result(result(case, error=_NO_BODY))
            continue
        if called:
            await sleep(PAUSE_SECONDS)
        called = True
        body = case.body_pl if input is EvalInput.FULL else None
        try:
            decision = await ai.evaluate(_article(case), body_pl=body, now=case.judged_at)
        except GeminiQuotaExhaustedError:
            outcome.stopped_at = case.id
            log.error("eval_run_quota_exhausted", case_id=case.id)
            break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            outcome.failed[case.id] = error
            await store.save_result(result(case, error=error))
            log.warning("eval_case_failed", case_id=case.id, error=error)
            continue
        await store.save_result(
            result(
                case,
                **decision.model_dump(
                    include={
                        "is_interesting",
                        "score",
                        "is_event",
                        "event_start",
                        "event_end",
                        "ua_title",
                        "ua_summary",
                    }
                ),
            )
        )
        outcome.answered += 1
    log.info(
        "eval_run_finished",
        answered=outcome.answered,
        failed=len(outcome.failed),
        stopped_at=outcome.stopped_at,
    )
    return outcome


def format_outcome(outcome: EvalRunOutcome) -> str:
    """A few lines on the eval Run, for the console and the GitHub step summary."""
    lines = [
        f"Eval Run {outcome.run_id}: {outcome.answered} of {outcome.total} cases answered",
    ]
    if outcome.stopped_at is not None:
        lines.append(
            f"Stopped by the Gemini daily quota at case {outcome.stopped_at}; "
            "it and the cases after it have no result"
        )
    lines += [f"  failed {case_id}: {error}" for case_id, error in outcome.failed.items()]
    return "\n".join(lines)

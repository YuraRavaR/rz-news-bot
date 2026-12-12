"""The eval Run: every case of the set through the AI once, results kept per run_id.

Started by hand only (``eval.yml``, in the production publish concurrency group:
Gemini's per-minute limit is shared per project, so an eval Run must never overlap
a Run). Each case is judged as of the day it was first judged, so relative dates
resolve as they did then. A case that fails is stored with its error and the Run goes
on; the daily quota stops it. At most one eval Run per quota day on the production
model, whose 500 daily requests the channel needs.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Protocol
from zoneinfo import ZoneInfo

import structlog

from rz_flow.ai import GeminiQuotaExhaustedError
from rz_flow.evals.models import EvalCase, EvalInput, EvalResult, EvalRun
from rz_flow.evals.store import TursoEvalStore
from rz_flow.models import AIDecision, Article

logger = structlog.get_logger(__name__)

# Between two Gemini calls: 100 cases take about 12 minutes, far below 15 RPM
PAUSE_SECONDS = 7.0

# Gemini's requests per day reset at midnight Pacific time
_QUOTA_DAY_ZONE = ZoneInfo("America/Los_Angeles")

_NO_BODY = "no body stored"

_ANSWER_FIELDS = {
    "is_interesting",
    "score",
    "is_event",
    "event_start",
    "event_end",
    "ua_title",
    "ua_summary",
}


class EvalAI(Protocol):
    """What an eval Run needs from the AI: GeminiAIFilter in production."""

    async def evaluate(
        self, article: Article, *, body_pl: str | None = None, now: datetime | None = None
    ) -> AIDecision: ...


class EvalRunRefusedError(Exception):
    """The production model already had its eval Run this quota day."""


@dataclass
class EvalRunOutcome:
    run_id: str
    total: int
    answered: int = 0
    # Case ID → why it has no answer
    failed: dict[str, str] = field(default_factory=dict)
    # The case the daily quota stopped the Run at; the cases after it have no result
    stopped_at: str | None = None


def _quota_day_start(moment: datetime) -> datetime:
    local = moment.astimezone(_QUOTA_DAY_ZONE)
    return datetime.combine(local.date(), time(), tzinfo=_QUOTA_DAY_ZONE)


def _article(case: EvalCase) -> Article:
    return Article(
        id=case.id,
        url=case.url,
        category=case.category,
        title_pl=case.title_pl,
        summary_pl=case.summary_pl,
    )


async def _refuse_second_run_of_the_day(
    store: TursoEvalStore, run: EvalRun, production_model: str
) -> None:
    if run.model != production_model:
        return
    earlier = await store.runs_since(run.model, _quota_day_start(run.started_at))
    if earlier:
        raise EvalRunRefusedError(
            f"{run.model} already had an eval Run this quota day ({', '.join(earlier)}); "
            "one a day leaves the daily quota to the channel"
        )


async def run_eval(
    store: TursoEvalStore,
    ai: EvalAI,
    case_ids: list[str],
    run: EvalRun,
    *,
    production_model: str,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> EvalRunOutcome:
    """Judge every case and store each answer (or failure) under ``run``.

    Raises:
        EvalRunRefusedError: ``run`` is on the production model, which already had an
            eval Run this quota day (from midnight Pacific).
    """
    await _refuse_second_run_of_the_day(store, run, production_model)

    cases = await store.cases(case_ids)
    outcome = EvalRunOutcome(run_id=run.run_id, total=len(cases))
    log = logger.bind(run_id=run.run_id)
    log.info("eval_run_started", cases=len(cases), model=run.model, input=run.eval_input.value)

    async def fail(case: EvalCase, error: str) -> None:
        outcome.failed[case.id] = error
        await store.save_result(EvalResult(run=run, case_id=case.id, error=error))

    called = False
    for case in cases:
        body = None
        if run.eval_input is EvalInput.FULL:
            if not case.body_pl:
                await fail(case, _NO_BODY)
                continue
            body = case.body_pl
        if called:
            await sleep(PAUSE_SECONDS)
        called = True
        try:
            decision = await ai.evaluate(_article(case), body_pl=body, now=case.judged_at)
        except GeminiQuotaExhaustedError as exc:
            # Stored, so a Run stopped at its first case still counts for the day
            await fail(case, f"{type(exc).__name__}: {exc}")
            outcome.stopped_at = case.id
            log.error("eval_run_quota_exhausted", case_id=case.id)
            break
        except Exception as exc:
            await fail(case, f"{type(exc).__name__}: {exc}")
            log.warning("eval_case_failed", case_id=case.id, error=outcome.failed[case.id])
            continue
        answer = decision.model_dump(include=_ANSWER_FIELDS)
        await store.save_result(EvalResult(run=run, case_id=case.id, **answer))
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
            "the cases after it have no result"
        )
    lines += [
        f"  failed {case_id}: {error}"
        for case_id, error in outcome.failed.items()
        if case_id != outcome.stopped_at
    ]
    return "\n".join(lines)

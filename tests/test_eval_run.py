"""The eval Run: every case through the AI once, results stored under one run_id."""

import pathlib
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta

import pytest

from rz_flow.ai import GeminiQuotaExhaustedError, GeminiResponseIncompleteError
from rz_flow.evals.models import EvalInput, EvalRun
from rz_flow.evals.run import EvalRunOutcome, EvalRunRefusedError, format_outcome, run_eval
from rz_flow.evals.store import TursoEvalStore
from rz_flow.models import AIDecision, Article, Category, CategoryTag, Decision
from rz_flow.storage import TursoStorage

_PROD = "gemini-3.5-flash-lite"
_NOW = datetime(2026, 12, 13, 8, 30, tzinfo=UTC)
_IDS = ["rzn/a", "rz24/b", "rzn/c"]


@pytest.fixture
async def store(tmp_path: pathlib.Path) -> AsyncIterator[TursoEvalStore]:
    db = f"file:{tmp_path / 'eval.db'}"
    posts = TursoStorage(database_url=db, auth_token="")
    await posts.init()
    for article_id in _IDS:
        article = Article(
            id=article_id,
            url=f"https://example.pl/{article_id}",
            category=Category.IMPREZY,
            title_pl=f"Tytuł {article_id}",
            summary_pl=f"Lead {article_id}",
        )
        await posts.save_decision(article, Decision.SKIPPED, _decision())
    await posts.close()
    eval_store = TursoEvalStore(database_url=db, auth_token="")
    await eval_store.init()
    await eval_store.save_body("rzn/a", "Treść a.")
    await eval_store.save_body("rz24/b", "Treść b.")
    yield eval_store
    await eval_store.close()


def _decision(score: float = 8, ua_title: str = "Заголовок") -> AIDecision:
    return AIDecision(
        is_interesting=score >= 7,
        is_event=True,
        score=score,
        category_tag=CategoryTag.FESTIVAL,
        ua_title=ua_title,
        ua_summary="Опис.",
        reason="r",
        event_start=date(2026, 12, 19),
    )


class _FakeAI:
    def __init__(self, failures: dict[str, Exception] | None = None) -> None:
        self.failures = failures or {}
        self.calls: list[tuple[str, str | None, datetime | None]] = []

    async def evaluate(
        self, article: Article, *, body_pl: str | None = None, now: datetime | None = None
    ) -> AIDecision:
        self.calls.append((article.id, body_pl, now))
        if article.id in self.failures:
            raise self.failures[article.id]
        return _decision(ua_title=f"UA {article.id}")


class _Sleeps:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


async def _run(
    store: TursoEvalStore,
    ai: _FakeAI,
    *,
    ids: list[str] = _IDS,
    eval_input: EvalInput = EvalInput.LEAD,
    model: str = _PROD,
    now: datetime = _NOW,
    sleeps: _Sleeps | None = None,
) -> EvalRunOutcome:
    run = EvalRun.start(model=model, eval_input=eval_input, min_score=7.0, started_at=now)
    return await run_eval(store, ai, ids, run, production_model=_PROD, sleep=sleeps or _Sleeps())


async def test_every_case_is_judged_and_stored_under_one_run_id(store: TursoEvalStore) -> None:
    ai = _FakeAI()

    outcome = await _run(store, ai)

    assert outcome.run_id == "20261213-0830-gemini-3.5-flash-lite-lead"
    results = {r.case_id: r for r in await store.results(outcome.run_id)}
    assert set(results) == set(_IDS)
    a = results["rzn/a"]
    assert (a.ua_title, a.score, a.is_event, a.event_start) == (
        "UA rzn/a",
        8.0,
        True,
        date(2026, 12, 19),
    )
    assert a.run == EvalRun(
        run_id=outcome.run_id,
        model=_PROD,
        eval_input=EvalInput.LEAD,
        min_score=7.0,
        started_at=_NOW,
    )
    assert a.publish is True
    assert outcome.answered == 3


async def test_lead_input_sends_no_body_and_dates_each_case_as_judged(
    store: TursoEvalStore,
) -> None:
    ai = _FakeAI()

    await _run(store, ai)

    [(case_id, body, now), *_] = ai.calls
    assert case_id == "rzn/a"
    assert body is None
    [case] = await store.cases(["rzn/a"])
    assert now == case.judged_at


async def test_full_input_sends_the_body_and_a_case_without_one_is_an_error(
    store: TursoEvalStore,
) -> None:
    ai = _FakeAI()

    outcome = await _run(store, ai, eval_input=EvalInput.FULL)

    assert [(c[0], c[1]) for c in ai.calls] == [("rzn/a", "Treść a."), ("rz24/b", "Treść b.")]
    results = {r.case_id: r for r in await store.results(outcome.run_id)}
    assert results["rzn/c"].error == "no body stored"
    assert results["rzn/c"].publish is None
    assert outcome.failed == {"rzn/c": "no body stored"}
    assert outcome.run_id.endswith("-full")


async def test_calls_are_paced_7_seconds_apart(store: TursoEvalStore) -> None:
    sleeps = _Sleeps()

    await _run(store, _FakeAI(), sleeps=sleeps)

    assert sleeps.seconds == [7.0, 7.0]


async def test_a_failed_case_is_stored_with_its_error_and_the_run_goes_on(
    store: TursoEvalStore,
) -> None:
    ai = _FakeAI({"rz24/b": GeminiResponseIncompleteError("cut at 1024 tokens")})

    outcome = await _run(store, ai)

    results = {r.case_id: r for r in await store.results(outcome.run_id)}
    assert results["rz24/b"].error == "GeminiResponseIncompleteError: cut at 1024 tokens"
    assert results["rzn/c"].error is None
    assert outcome.answered == 2


async def test_daily_quota_stops_the_run_at_the_case_it_reached(store: TursoEvalStore) -> None:
    ai = _FakeAI({"rz24/b": GeminiQuotaExhaustedError("PerDay")})

    outcome = await _run(store, ai)

    assert outcome.stopped_at == "rz24/b"
    assert [c[0] for c in ai.calls] == ["rzn/a", "rz24/b"]
    results = {r.case_id: r for r in await store.results(outcome.run_id)}
    assert set(results) == {"rzn/a", "rz24/b"}
    assert results["rz24/b"].error == "GeminiQuotaExhaustedError: PerDay"


async def test_a_run_stopped_by_the_quota_at_once_still_counts_for_the_day(
    store: TursoEvalStore,
) -> None:
    await _run(store, _FakeAI({"rzn/a": GeminiQuotaExhaustedError("PerDay")}))

    with pytest.raises(EvalRunRefusedError):
        await _run(store, _FakeAI(), now=_NOW + timedelta(hours=1))


# Gemini's daily quota resets at midnight Pacific: 08:00 UTC in winter
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (datetime(2026, 12, 13, 8, 5, tzinfo=UTC), datetime(2026, 12, 13, 20, 0, tzinfo=UTC)),
        (datetime(2026, 12, 12, 9, 0, tzinfo=UTC), datetime(2026, 12, 13, 7, 55, tzinfo=UTC)),
    ],
    ids=["same-utc-day", "across-utc-midnight"],
)
async def test_one_run_a_quota_day_on_the_production_model(
    store: TursoEvalStore, first: datetime, second: datetime
) -> None:
    earlier = await _run(store, _FakeAI(), now=first)
    ai = _FakeAI()

    with pytest.raises(EvalRunRefusedError, match=earlier.run_id):
        await _run(store, ai, eval_input=EvalInput.FULL, now=second)

    assert ai.calls == []


async def test_next_quota_day_and_other_models_may_run(store: TursoEvalStore) -> None:
    # 07:50 UTC is still the previous day in Pacific time
    await _run(store, _FakeAI(), now=datetime(2026, 12, 13, 7, 50, tzinfo=UTC))

    await _run(store, _FakeAI())
    await _run(store, _FakeAI(), model="gemini-9-lite")
    await _run(store, _FakeAI(), model="gemini-9-lite", eval_input=EvalInput.FULL)


async def test_the_report_names_the_quota_stop_once(store: TursoEvalStore) -> None:
    outcome = await _run(store, _FakeAI({"rz24/b": GeminiQuotaExhaustedError("PerDay")}))

    report = format_outcome(outcome)

    assert report.count("rz24/b") == 1
    assert "Stopped by the Gemini daily quota at case rz24/b" in report


async def test_the_report_lists_each_failed_case(store: TursoEvalStore) -> None:
    outcome = await _run(store, _FakeAI({"rz24/b": GeminiResponseIncompleteError("cut")}))

    assert "failed rz24/b: GeminiResponseIncompleteError: cut" in format_outcome(outcome)

"""The eval store against a real local libsql file, so its SQL runs for real.

The eval set reads its cases from ``posts`` (written here through TursoStorage, as a
Run would) and keeps bodies and eval results in tables of its own.
"""

import pathlib
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime

import pytest

from rz_flow.evals.models import EvalCandidate, EvalInput, EvalResult, EvalRun
from rz_flow.evals.store import TursoEvalStore
from rz_flow.models import AIDecision, Article, Category, CategoryTag, Decision
from rz_flow.storage import TursoStorage


@pytest.fixture
async def posts(tmp_path: pathlib.Path) -> AsyncIterator[TursoStorage]:
    storage = TursoStorage(database_url=f"file:{tmp_path / 'eval.db'}", auth_token="")
    await storage.init()
    yield storage
    await storage.close()


@pytest.fixture
async def store(tmp_path: pathlib.Path, posts: TursoStorage) -> AsyncIterator[TursoEvalStore]:
    eval_store = TursoEvalStore(database_url=f"file:{tmp_path / 'eval.db'}", auth_token="")
    await eval_store.init()
    yield eval_store
    await eval_store.close()


def _article(article_id: str, summary: str = "Lead.") -> Article:
    return Article(
        id=article_id,
        url=f"https://example.pl/{article_id}",
        category=Category.WIADOMOSCI,
        title_pl=f"Tytuł {article_id}",
        summary_pl=summary,
    )


def _decision(score: float, is_event: bool = False) -> AIDecision:
    return AIDecision(
        is_interesting=score >= 7,
        is_event=is_event,
        score=score,
        category_tag=CategoryTag.OTHER,
        ua_title="Заголовок",
        ua_summary="Опис.",
        reason="test",
    )


def _run(
    run_id: str,
    model: str = "gemini-3.5-flash-lite",
    started_at: datetime = datetime(2026, 12, 13, 8, 0, tzinfo=UTC),
) -> EvalRun:
    return EvalRun(
        run_id=run_id,
        model=model,
        eval_input=EvalInput.LEAD,
        min_score=7.0,
        started_at=started_at,
    )


def _result(run: EvalRun | str, case_id: str, **overrides: object) -> EvalResult:
    fields: dict[str, object] = {
        "run": _run(run) if isinstance(run, str) else run,
        "case_id": case_id,
        "is_interesting": True,
        "score": 8.0,
        "is_event": True,
        "event_start": date(2026, 12, 19),
        "event_end": date(2026, 12, 20),
        "ua_title": "Ярмарок",
        "ua_summary": "Різдвяний ярмарок на Ринку.",
    }
    fields.update(overrides)
    return EvalResult.model_validate(fields)


class TestEligibleCandidates:
    async def test_judged_rows_with_a_stored_lead_are_eligible(
        self, posts: TursoStorage, store: TursoEvalStore
    ) -> None:
        await posts.save_decision(_article("rz24/posted"), Decision.POSTED, _decision(8, True))
        await posts.save_decision(
            _article("rzn/skipped", summary=""), Decision.SKIPPED, _decision(3)
        )

        candidates = {c.id: c for c in await store.eligible_candidates()}

        assert candidates == {
            "rz24/posted": EvalCandidate(
                id="rz24/posted", posted=True, score=8.0, is_event=True, has_lead=True
            ),
            "rzn/skipped": EvalCandidate(
                id="rzn/skipped", posted=False, score=3.0, is_event=False, has_lead=False
            ),
        }

    async def test_unconfirmed_counts_as_published(
        self, posts: TursoStorage, store: TursoEvalStore
    ) -> None:
        await posts.mark_publishing(_article("rzn/lost"))
        await posts.resolve_stale_publishing()

        [candidate] = await store.eligible_candidates()

        assert candidate.id == "rzn/lost"
        assert candidate.posted is True

    async def test_repeats_errors_and_rows_without_a_lead_column_are_not_eligible(
        self, posts: TursoStorage, store: TursoEvalStore
    ) -> None:
        await posts.save_decision(_article("rz24/repeat"), Decision.REPEAT, repeat_of="rz24/x")
        await posts.save_decision(_article("rz24/error"), Decision.ERROR)
        await posts.save_decision(_article("rz24/old"), Decision.POSTED, _decision(9))
        # Written before the lead was stored (2026-10-29)
        await posts._get_client().execute(
            "UPDATE posts SET summary_pl = NULL WHERE id = 'rz24/old'"
        )

        assert await store.eligible_candidates() == []

    def test_candidate_knows_its_source_prefix(self) -> None:
        candidate = EvalCandidate(
            id="rz24/abc", posted=True, score=8, is_event=False, has_lead=True
        )

        assert candidate.prefix == "rz24"


class TestCases:
    async def test_cases_come_back_in_the_order_asked_with_their_bodies(
        self, posts: TursoStorage, store: TursoEvalStore
    ) -> None:
        await posts.save_decision(_article("rz24/a", summary=""), Decision.SKIPPED, _decision(3))
        await posts.save_decision(_article("rzn/b"), Decision.POSTED, _decision(8))
        await store.save_body("rzn/b", "Akapit pierwszy.\n\nAkapit drugi.")

        cases = await store.cases(["rzn/b", "rz24/a", "rz24/missing"])

        assert [c.id for c in cases] == ["rzn/b", "rz24/a"]
        assert cases[0].body_pl == "Akapit pierwszy.\n\nAkapit drugi."
        assert cases[0].title_pl == "Tytuł rzn/b"
        assert cases[0].summary_pl == "Lead."
        assert cases[0].url == "https://example.pl/rzn/b"
        assert cases[1].body_pl is None
        assert cases[1].summary_pl == ""

    async def test_a_case_carries_no_ai_answer(
        self, posts: TursoStorage, store: TursoEvalStore
    ) -> None:
        """Labelling is blind: nothing the AI said may reach the labeller."""
        await posts.save_decision(_article("rzn/b"), Decision.POSTED, _decision(8))

        [case] = await store.cases(["rzn/b"])

        dumped = case.model_dump_json()
        assert "Заголовок" not in dumped
        assert "Опис" not in dumped
        assert "posted" not in dumped
        assert set(case.model_dump()) == {
            "id",
            "url",
            "category",
            "title_pl",
            "summary_pl",
            "body_pl",
            "judged_at",
        }

    async def test_saving_a_body_again_replaces_it(
        self, posts: TursoStorage, store: TursoEvalStore
    ) -> None:
        await posts.save_decision(_article("rzn/b"), Decision.POSTED, _decision(8))
        await store.save_body("rzn/b", "Stary tekst.")
        await store.save_body("rzn/b", "Nowy tekst.")

        [case] = await store.cases(["rzn/b"])

        assert case.body_pl == "Nowy tekst."


class TestResults:
    async def test_results_round_trip(self, store: TursoEvalStore) -> None:
        stored = _result("run-1", "rzn/b")
        failed = _result(
            "run-1",
            "rz24/a",
            is_interesting=None,
            score=None,
            is_event=None,
            event_start=None,
            event_end=None,
            ua_title=None,
            ua_summary=None,
            error="GeminiResponseIncompleteError: cut",
        )
        await store.save_result(stored)
        await store.save_result(failed)
        await store.save_result(_result("run-2", "rzn/b", score=2.0))

        results = {r.case_id: r for r in await store.results("run-1")}

        assert results == {"rzn/b": stored, "rz24/a": failed}

    async def test_runs_since_lists_runs_of_one_model_from_a_moment_on(
        self, store: TursoEvalStore
    ) -> None:
        await store.save_result(
            _result(_run("old", started_at=datetime(2026, 12, 12, 23, 0, tzinfo=UTC)), "x")
        )
        await store.save_result(_result("today", "x"))
        await store.save_result(_result("today", "y"))
        await store.save_result(_result(_run("other-model", model="gemini-9-lite"), "x"))

        runs = await store.runs_since("gemini-3.5-flash-lite", datetime(2026, 12, 13, tzinfo=UTC))

        assert runs == ["today"]

    async def test_init_is_idempotent(self, store: TursoEvalStore) -> None:
        await store.init()
        await store.save_result(_result("run-1", "x"))
        await store.init()

        assert len(await store.results("run-1")) == 1


async def test_init_db_creates_the_eval_tables(posts: TursoStorage, tmp_path: pathlib.Path) -> None:
    """--init-db (TursoStorage.init) owns the whole schema, the eval tables included."""
    eval_store = TursoEvalStore(database_url=f"file:{tmp_path / 'eval.db'}", auth_token="")
    await posts.save_decision(_article("rzn/b"), Decision.POSTED, _decision(8))

    await eval_store.save_body("rzn/b", "Tekst.")
    await eval_store.save_result(_result("run-1", "rzn/b"))

    assert [c.body_pl for c in await eval_store.cases(["rzn/b"])] == ["Tekst."]
    await eval_store.close()

"""Turso storage for the eval set: eligible rows from ``posts``, Article bodies and
eval results.

The tables are defined in ``storage.py`` with the rest of the schema; this module
only reads and writes them. Tests run it against a local libsql file, as they do
TursoStorage.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime

from rz_flow.evals.models import EvalCandidate, EvalCase, EvalInput, EvalResult, EvalRun
from rz_flow.models import Category, Decision
from rz_flow.storage import EVAL_TABLES, TursoClient, iso_or_none

# Posted (Unconfirmed counts as posted) or Skipped. Repeats were never judged,
# Errors have no answer, and rows from before 2026-10-29 have no stored lead.
_POSTED = (Decision.POSTED.value, Decision.UNCONFIRMED.value)
_ELIGIBLE = (*_POSTED, Decision.SKIPPED.value)

_RESULT_COLUMNS = (
    "run_id, case_id, model, eval_input, min_score, started_at, is_interesting, score, "
    "is_event, event_start, event_end, ua_title, ua_summary, error"
)


def _bool(value: int | None) -> bool | None:
    return None if value is None else bool(value)


def _date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _int(value: bool | None) -> int | None:
    return None if value is None else int(value)


def _result_from_row(row: Sequence[object]) -> EvalResult:
    (run_id, case_id, model, eval_input, min_score, started_at, interesting, score) = row[:8]
    is_event, event_start, event_end, ua_title, ua_summary, error = row[8:]
    return EvalResult.model_validate(
        {
            "run": EvalRun(
                run_id=str(run_id),
                model=str(model),
                eval_input=EvalInput(str(eval_input)),
                min_score=min_score,
                started_at=datetime.fromisoformat(str(started_at)),
            ),
            "case_id": case_id,
            "is_interesting": interesting,
            "score": score,
            "is_event": is_event,
            "event_start": event_start,
            "event_end": event_end,
            "ua_title": ua_title,
            "ua_summary": ua_summary,
            "error": error,
        }
    )


class TursoEvalStore:
    """The eval set's reads and writes on the same Turso database as the Runs."""

    def __init__(self, database_url: str, auth_token: str) -> None:
        self._client = TursoClient(database_url, auth_token)

    async def init(self) -> None:
        """Create the eval tables when missing; ``posts`` is the Runs' own."""
        for ddl in EVAL_TABLES:
            await self._client.execute(ddl)

    async def eligible_candidates(self) -> list[EvalCandidate]:
        """Every row the eval set may draw from, by ID."""
        placeholders = ", ".join("?" * len(_ELIGIBLE))
        result = await self._client.execute(
            f"""
            SELECT id, decision, ai_score, is_event, summary_pl != ''
            FROM posts
            WHERE decision IN ({placeholders}) AND summary_pl IS NOT NULL
            ORDER BY id
            """,
            _ELIGIBLE,
        )
        return [
            EvalCandidate(
                id=r[0],
                posted=r[1] in _POSTED,
                score=r[2],
                is_event=_bool(r[3]),
                has_lead=bool(r[4]),
            )
            for r in result.rows
        ]

    async def cases(self, ids: list[str]) -> list[EvalCase]:
        """The cases with these IDs, in the order given; an ID not in ``posts`` is
        left out.
        """
        if not ids:
            return []
        placeholders = ", ".join("?" * len(ids))
        result = await self._client.execute(
            f"""
            SELECT p.id, p.url, p.category, p.title_pl, COALESCE(p.summary_pl, ''),
                   b.body_pl, p.seen_at
            FROM posts p LEFT JOIN article_bodies b ON b.id = p.id
            WHERE p.id IN ({placeholders})
            """,
            ids,
        )
        by_id = {
            r[0]: EvalCase(
                id=r[0],
                url=r[1],
                category=Category(r[2]),
                title_pl=r[3],
                summary_pl=r[4],
                body_pl=r[5],
                judged_at=datetime.fromisoformat(r[6]),
            )
            for r in result.rows
        }
        return [by_id[i] for i in ids if i in by_id]

    async def save_body(self, article_id: str, body_pl: str) -> None:
        await self._client.execute(
            """
            INSERT INTO article_bodies (id, body_pl, fetched_at) VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                body_pl = excluded.body_pl, fetched_at = excluded.fetched_at
            """,
            [article_id, body_pl, datetime.now(UTC).isoformat()],
        )

    async def save_result(self, result: EvalResult) -> None:
        run = result.run
        await self._client.execute(
            f"INSERT OR REPLACE INTO eval_results ({_RESULT_COLUMNS}) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                run.run_id,
                result.case_id,
                run.model,
                run.eval_input.value,
                run.min_score,
                run.started_at.astimezone(UTC).isoformat(),
                _int(result.is_interesting),
                result.score,
                _int(result.is_event),
                iso_or_none(result.event_start),
                iso_or_none(result.event_end),
                result.ua_title,
                result.ua_summary,
                result.error,
            ],
        )

    async def results(self, run_id: str) -> list[EvalResult]:
        """Every case's result in the eval Run ``run_id``."""
        result = await self._client.execute(
            f"SELECT {_RESULT_COLUMNS} FROM eval_results WHERE run_id = ? ORDER BY case_id",
            [run_id],
        )
        return [_result_from_row(r) for r in result.rows]

    async def runs_since(self, model: str, since: datetime) -> list[str]:
        """IDs of the eval Runs on ``model`` that started at or after ``since``."""
        result = await self._client.execute(
            "SELECT DISTINCT run_id FROM eval_results WHERE model = ? AND started_at >= ? "
            "ORDER BY run_id",
            [model, since.astimezone(UTC).isoformat()],
        )
        return [r[0] for r in result.rows]

    async def close(self) -> None:
        await self._client.close()

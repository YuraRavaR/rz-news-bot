"""Turso storage for the eval set: eligible rows from ``posts``, Article bodies and
eval results.

``article_bodies`` holds the text the set builder fetched; #79 is meant to reuse it
for the bodies a Run reads. ``eval_results`` holds one row per case per eval Run.
Tests run this against a local libsql file, as they do TursoStorage.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from rz_flow.evals.models import EvalCandidate, EvalCase, EvalInput, EvalResult
from rz_flow.models import Category, Decision
from rz_flow.storage import TursoStorage, _TursoClient

_CREATE_BODIES_TABLE = """
CREATE TABLE IF NOT EXISTS article_bodies (
    id          TEXT PRIMARY KEY,
    body_pl     TEXT NOT NULL,
    fetched_at  TEXT NOT NULL
);
"""

_CREATE_RESULTS_TABLE = """
CREATE TABLE IF NOT EXISTS eval_results (
    run_id          TEXT NOT NULL,
    case_id         TEXT NOT NULL,
    model           TEXT NOT NULL,
    input           TEXT NOT NULL,
    min_score       REAL NOT NULL,
    run_at          TEXT NOT NULL,
    is_interesting  INTEGER,
    score           REAL,
    is_event        INTEGER,
    event_start     TEXT,
    event_end       TEXT,
    ua_title        TEXT,
    ua_summary      TEXT,
    error           TEXT,
    PRIMARY KEY (run_id, case_id)
);
"""

# Published (Unconfirmed counts as Published) or Skipped. Repeats were never judged,
# Errors have no answer, and rows from before 2026-10-29 have no stored lead.
_PUBLISHED = (Decision.POSTED.value, Decision.UNCONFIRMED.value)
_ELIGIBLE = (*_PUBLISHED, Decision.SKIPPED.value)

_RESULT_COLUMNS = (
    "run_id, case_id, model, input, min_score, run_at, is_interesting, score, is_event, "
    "event_start, event_end, ua_title, ua_summary, error"
)


def _iso(value: date | None) -> str | None:
    return value.isoformat() if value is not None else None


def _bool(value: int | None) -> bool | None:
    return None if value is None else bool(value)


def _date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


class TursoEvalStore:
    """The eval set's reads and writes on the same Turso database as the Runs."""

    def __init__(self, database_url: str, auth_token: str) -> None:
        self._client = _TursoClient(TursoStorage._normalize_url(database_url), auth_token)

    async def init(self) -> None:
        """Create the eval tables when missing; ``posts`` is the Runs' own."""
        await self._client.execute(_CREATE_BODIES_TABLE)
        await self._client.execute(_CREATE_RESULTS_TABLE)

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
                published=r[1] in _PUBLISHED,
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
        await self._client.execute(
            f"INSERT OR REPLACE INTO eval_results ({_RESULT_COLUMNS}) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                result.run_id,
                result.case_id,
                result.model,
                result.input.value,
                result.min_score,
                result.run_at.astimezone(UTC).isoformat(),
                None if result.is_interesting is None else int(result.is_interesting),
                result.score,
                None if result.is_event is None else int(result.is_event),
                _iso(result.event_start),
                _iso(result.event_end),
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
        return [
            EvalResult(
                run_id=r[0],
                case_id=r[1],
                model=r[2],
                input=EvalInput(r[3]),
                min_score=r[4],
                run_at=datetime.fromisoformat(r[5]),
                is_interesting=_bool(r[6]),
                score=r[7],
                is_event=_bool(r[8]),
                event_start=_date(r[9]),
                event_end=_date(r[10]),
                ua_title=r[11],
                ua_summary=r[12],
                error=r[13],
            )
            for r in result.rows
        ]

    async def runs_since(self, model: str, since: datetime) -> list[str]:
        """IDs of the eval Runs on ``model`` that started at or after ``since``."""
        result = await self._client.execute(
            "SELECT DISTINCT run_id FROM eval_results WHERE model = ? AND run_at >= ? "
            "ORDER BY run_id",
            [model, since.astimezone(UTC).isoformat()],
        )
        return [r[0] for r in result.rows]

    async def close(self) -> None:
        await self._client.close()

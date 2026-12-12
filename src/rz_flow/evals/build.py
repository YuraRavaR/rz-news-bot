"""Building the eval set: draw the sample, fetch every case's body, write the cases file.

The cases file (``evals/cases.txt``) lists the set's Article IDs, one per line, in
the shuffled order the labeller walks. It is written once: labels refer to it, so an
existing file is never replaced. A case whose page is gone, or holds no body text,
is left out; so is one still unreachable after a few attempts.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import structlog
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from rz_flow.evals.sampling import sample_cases
from rz_flow.evals.store import TursoEvalStore
from rz_flow.parser import ArticleBodyParseError
from rz_flow.sources import ArticleGoneError, ScraperSource, sources_by_prefix

logger = structlog.get_logger(__name__)

# A polite pause between two Article pages
_PAGE_PAUSE_SECONDS = 1.0


class SetExistsError(Exception):
    """The cases file already exists; delete it on purpose to draw a new set."""


@dataclass
class BuildReport:
    """The cases kept, in order, and every excluded case with its reason."""

    kept: list[str] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)


def read_case_ids(path: Path) -> list[str]:
    """The set's Article IDs in the cases file's order."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


@retry(
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
async def _fetch_body(source: ScraperSource, client: httpx.AsyncClient, url: str) -> str:
    return await source.fetch_body(client, url)


async def build_set(
    store: TursoEvalStore,
    client: httpx.AsyncClient,
    cases_path: Path,
    seed: int,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> BuildReport:
    """Draw the set from the eligible rows, store each case's body and write the
    cases file with the cases that have one.

    Raises:
        SetExistsError: the cases file exists already.
    """
    if cases_path.exists():
        raise SetExistsError(f"{cases_path} exists; the set is drawn only once")

    ids = sample_cases(await store.eligible_candidates(), seed)
    sources = sources_by_prefix()
    report = BuildReport()
    for number, case in enumerate(await store.cases(ids)):
        if number:
            await sleep(_PAGE_PAUSE_SECONDS)
        log = logger.bind(case_id=case.id, url=case.url)
        source = sources.get(case.id.split("/", 1)[0])
        if source is None:
            report.excluded[case.id] = "no Source has this ID prefix"
            continue
        try:
            body = await _fetch_body(source, client, case.url)
        except ArticleGoneError as exc:
            report.excluded[case.id] = f"page gone: {exc}"
        except ArticleBodyParseError as exc:
            report.excluded[case.id] = f"no body: {exc}"
        except httpx.HTTPError as exc:
            report.excluded[case.id] = f"unreachable: {type(exc).__name__}: {exc}"
        else:
            await store.save_body(case.id, body)
            report.kept.append(case.id)
            log.info("eval_case_body_stored", chars=len(body))
            continue
        log.warning("eval_case_excluded", reason=report.excluded[case.id])

    cases_path.parent.mkdir(parents=True, exist_ok=True)
    cases_path.write_text("".join(f"{case_id}\n" for case_id in report.kept), encoding="utf-8")
    return report

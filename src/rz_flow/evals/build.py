"""Building the eval set: draw the sample, fetch every case's body, write the cases file.

The cases file (``evals/cases.txt``) lists the set's Article IDs, one per line, in
the shuffled order the labeller walks. It is written once: labels refer to it, so an
existing file is never replaced. A case whose page is gone or holds no body text is
replaced by the next one of its stratum. A page still unreachable after a few attempts
(a network fault, a Cloudflare challenge) stops the build instead, so a passing fault
never changes the set: run it again, and the bodies already stored are reused.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import structlog
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from rz_flow.evals.models import EvalCase
from rz_flow.evals.sampling import sample_cases
from rz_flow.evals.store import TursoEvalStore
from rz_flow.models import id_prefix
from rz_flow.parser import ArticleBodyParseError
from rz_flow.sources import ArticleGoneError, ScraperSource, sources_by_prefix

logger = structlog.get_logger(__name__)

# A polite pause between two Article pages
_PAGE_PAUSE_SECONDS = 1.0


class SetExistsError(Exception):
    """The cases file already exists; delete it on purpose to draw a new set."""


class SetBuildInterruptedError(Exception):
    """A page could not be reached; nothing was written, so run the build again."""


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


async def _fetch_and_store(
    store: TursoEvalStore,
    client: httpx.AsyncClient,
    sources: dict[str, ScraperSource],
    case: EvalCase,
) -> str | None:
    """Fetch the case's body and store it; why it cannot be a case, or None.

    Raises:
        SetBuildInterruptedError: the page could not be reached.
    """
    source = sources.get(id_prefix(case.id))
    if source is None:
        return "no Source has this ID prefix"
    try:
        body = await _fetch_body(source, client, case.url)
    except ArticleGoneError as exc:
        return f"page gone: {exc}"
    except ArticleBodyParseError as exc:
        return f"no body: {exc}"
    except httpx.HTTPError as exc:
        raise SetBuildInterruptedError(
            f"{case.id} unreachable ({type(exc).__name__}: {exc}); nothing written, "
            "run the build again"
        ) from exc
    await store.save_body(case.id, body)
    logger.info("eval_case_body_stored", case_id=case.id, chars=len(body))
    return None


async def build_set(
    store: TursoEvalStore,
    client: httpx.AsyncClient,
    cases_path: Path,
    seed: int,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> BuildReport:
    """Draw the set from the eligible rows, store each case's body and write the
    cases file.

    A case without a body is excluded and the set is drawn again without it, which
    swaps in the next case of the same stratum; this repeats until every drawn case
    has a body or the stratum runs out. A body stored by an earlier build is reused.

    Raises:
        SetExistsError: the cases file exists already.
        SetBuildInterruptedError: a page could not be reached; nothing was written.
    """
    if cases_path.exists():
        raise SetExistsError(f"{cases_path} exists; the set is drawn only once")

    candidates = await store.eligible_candidates()
    sources = sources_by_prefix()
    report = BuildReport()
    stored: set[str] = set()
    fetched_any = False
    while True:
        drawn = sample_cases([c for c in candidates if c.id not in report.excluded], seed)
        to_check = [i for i in drawn if i not in stored]
        if not to_check:
            break
        cases = {c.id: c for c in await store.cases(to_check)}
        for case_id in to_check:
            case = cases.get(case_id)
            if case is not None and case.body_pl:
                stored.add(case_id)
                continue
            if case is None:
                reason: str | None = "not in posts"
            else:
                if fetched_any:
                    await sleep(_PAGE_PAUSE_SECONDS)
                fetched_any = True
                reason = await _fetch_and_store(store, client, sources, case)
            if reason is None:
                stored.add(case_id)
            else:
                report.excluded[case_id] = reason
                logger.warning("eval_case_excluded", case_id=case_id, reason=reason)
    report.kept = drawn

    cases_path.parent.mkdir(parents=True, exist_ok=True)
    cases_path.write_text("".join(f"{case_id}\n" for case_id in report.kept), encoding="utf-8")
    return report

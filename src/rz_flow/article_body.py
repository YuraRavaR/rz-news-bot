"""Reading the full text of new Articles during a Run (#79).

The AI judges an Article on its whole text and writes a Post that needs no click. A page
that cannot be read never holds an Article back: the AI then gets the title and lead, as
it did before, and the run report says so.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import httpx
import structlog

from rz_flow.models import Article
from rz_flow.scraper import browser_client, fetch_body
from rz_flow.sources import ScraperSource

logger = structlog.get_logger(__name__)

# After this many unreachable pages in a row a Source is not asked again in the Run: each
# one costs several timeouts, and a site that blocks us should be left alone
_MAX_UNREACHABLE_IN_A_ROW = 2

# A page that trickles in never hits the HTTP timeout, so the whole reading, retries
# included, has its own limit: above the ~50 s that three timed-out attempts take
_MAX_SECONDS_PER_PAGE = 60.0

# One unreadable page is an accident; from this many on, with none read, it is a pattern
_MIN_FAILURES_TO_ALERT = 2


@dataclass(frozen=True)
class BodyReading:
    """An Article's full text, or why there is none. Both None: reading is turned off."""

    text: str | None = None
    failure: str | None = None


class BodyReader:
    """Reads Article pages for one Run, sharing one browser-like HTTP client."""

    def __init__(self, sources: list[ScraperSource], *, timeout: float, enabled: bool) -> None:
        self._sources = {source.name: source for source in sources}
        self._timeout = timeout
        self._enabled = enabled
        self._client: httpx.AsyncClient | None = None
        self._read: Counter[str] = Counter()
        self._failed: Counter[str] = Counter()
        self._unreachable_in_a_row: Counter[str] = Counter()

    async def __aenter__(self) -> Self:
        if self._enabled:
            self._client = browser_client(self._timeout)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def read(self, article: Article) -> BodyReading:
        """The Article's full text; never raises, a failure comes back as its reason."""
        source = self._sources.get(article.source_name)
        if self._client is None or source is None:
            return BodyReading()
        name = source.name
        if self._unreachable_in_a_row[name] >= _MAX_UNREACHABLE_IN_A_ROW:
            self._failed[name] += 1
            return BodyReading(failure="site unreachable earlier in this run")
        try:
            async with asyncio.timeout(_MAX_SECONDS_PER_PAGE):
                text = await fetch_body(source, self._client, article.url)
        except Exception as exc:
            self._failed[name] += 1
            if isinstance(exc, (httpx.HTTPError, TimeoutError)):
                self._unreachable_in_a_row[name] += 1
            else:  # gone or without a body: the site itself answered
                self._unreachable_in_a_row[name] = 0
            logger.warning(
                "article_body_not_read",
                article_id=article.id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return BodyReading(failure=type(exc).__name__)
        self._read[name] += 1
        self._unreachable_in_a_row[name] = 0
        logger.info("article_body_read", article_id=article.id, chars=len(text))
        return BodyReading(text=text)

    def unreadable_sources(self) -> dict[str, int]:
        """Sources none of whose pages could be read in this Run → how many were tried."""
        return {
            name: failed
            for name, failed in self._failed.items()
            if failed >= _MIN_FAILURES_TO_ALERT and not self._read[name]
        }

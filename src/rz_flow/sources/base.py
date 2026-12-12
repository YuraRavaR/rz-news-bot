"""Base protocol for all scraper sources.

Each source is responsible for fetching and parsing articles from one URL.
The protocol is intentionally thin: a name for logging, a fetch() method, and
slug() to tell whether two of its Articles are about the same Story.

To add a new source:
  1. Create src/rz_flow/sources/<site>.py implementing ScraperSource.
  2. Register its class in ``_SCRAPER_REGISTRY`` in src/rz_flow/sources/__init__.py.
  3. Add an entry in config.yaml.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import httpx

    from rz_flow.models import Article

# Statuses that mean the Article page is gone for good, not just unreachable now
_GONE_STATUSES = frozenset({404, 410})


class ArticleGoneError(Exception):
    """The Article page no longer exists (404 or 410)."""


async def fetch_article_page(client: httpx.AsyncClient, url: str) -> str:
    """The HTML of one Article page.

    Raises:
        ArticleGoneError: the page answers 404 or 410.
        httpx.HTTPError: any other failure.
    """
    response = await client.get(url)
    if response.status_code in _GONE_STATUSES:
        raise ArticleGoneError(f"{url} answered {response.status_code}")
    response.raise_for_status()
    return response.text


@runtime_checkable
class ScraperSource(Protocol):
    """Contract every scraper source must satisfy."""

    name: str
    """Human-readable identifier used in logs, e.g. 'rzeszow24/najnowsze' or 'rzeszow-news.pl'."""

    url: str
    """Actual URL the scraper fetches."""

    ID_PREFIX: str
    """Prefix of this Source's stored Article IDs (``rz24/…``): the dedup key's namespace."""

    def slug(self, url: str) -> str | None:
        """The slug of one of this Source's Article URLs, or None for any other URL.

        Two Articles from the same Source with equal slugs are about the same Story.
        """
        ...

    async def fetch(
        self,
        client: httpx.AsyncClient,
        max_articles: int,
    ) -> list[Article]:
        """Fetch, parse and return up to *max_articles* articles.

        Args:
            client: Shared async HTTP client (headers/timeouts pre-configured).
            max_articles: Upper bound on returned items.

        Raises:
            httpx.HTTPError: on network or HTTP-status failures.
        """
        ...

    async def fetch_body(self, client: httpx.AsyncClient, url: str) -> str:
        """The plain text of one of this Source's Article pages, paragraphs split by a
        blank line.

        Raises:
            ArticleGoneError: the page no longer exists.
            ArticleBodyParseError: the page has no body text (a markup change?).
            httpx.HTTPError: any other network or HTTP-status failure.
        """
        ...

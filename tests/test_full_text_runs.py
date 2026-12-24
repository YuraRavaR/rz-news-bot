"""Runs that read the full text: page → AI input → Post, run report and storage.

The Article pages are frozen fixtures or failures served by respx; the AI is a mock that
records what it was given, and the Bot API is mocked too.
"""

import asyncio
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

from rz_flow.ai import GeminiUnavailableError
from rz_flow.config import Settings
from rz_flow.flow_config import FlowConfig, PipelineConfig, SourceConfig, load_flow_config
from rz_flow.models import AIDecision, Article, Category, CategoryTag, Decision
from rz_flow.pipeline import Pipeline, PipelineStats
from rz_flow.storage import InMemoryStorage
from rz_flow.telegram import _build_run_report
from tests.conftest import FIXTURES_DIR

_RZ24 = "rzeszow24/najnowsze"
_SUMMARY = "Вступ про подію.\n\n• Квиток 20 zł\n• Початок о 18:00"
_PAGE = (FIXTURES_DIR / "article" / "rzeszow24_article.html").read_text(encoding="utf-8")


def _article(n: int) -> Article:
    return Article(
        id=f"rz24/ARTICLE_{n}",
        url=f"https://rzeszow24.info/wiadomosci/tytul-{n}/ARTICLE_{n}",
        category=Category.WIADOMOSCI,
        title_pl=f"Tytuł {n}",
        summary_pl="Krótki lead.",
        source_name=_RZ24,
    )


def _decision() -> AIDecision:
    return AIDecision(
        is_interesting=True,
        is_event=False,
        score=8.0,
        category_tag=CategoryTag.OTHER,
        ua_title="Заголовок",
        ua_summary=_SUMMARY,
        reason="Корисно",
    )


@dataclass
class World:
    router: respx.MockRouter
    storage: InMemoryStorage = field(default_factory=InMemoryStorage)
    evaluate: AsyncMock = field(default_factory=lambda: AsyncMock(return_value=_decision()))
    repair_words: AsyncMock = field(default_factory=AsyncMock)
    posts: list[str] = field(default_factory=list)

    def page(self, article: Article) -> respx.Route:
        return self.router.get(article.url)

    async def run(
        self,
        *articles: Article,
        full_text: bool = True,
        override: bool | None = None,
        dry_run: bool = False,
    ) -> PipelineStats:
        config = FlowConfig(
            sources=[
                SourceConfig(
                    scraper="NajnowszeScraper", base_url="https://rzeszow24.info/najnowsze"
                )
            ],
            pipeline=PipelineConfig(
                gemini_model="gemini-test-model",
                inter_ai_delay_seconds=0.0,
                inter_post_delay_seconds=0.0,
                read_full_text=full_text,
            ),
        )
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            telegram_bot_token="fake:token",
            telegram_channel_id="-100111",
            gemini_api_key="fake-key",
            turso_database_url="libsql://fake.turso.io",
            turso_auth_token="fake-token",
            read_full_text=override,
        )
        with (
            patch("rz_flow.pipeline.fetch_articles", new_callable=AsyncMock) as fetch,
            patch("rz_flow.pipeline.GeminiAIFilter") as ai_cls,
        ):
            # Listings are newest first; a Run takes the oldest first
            listed = list(reversed(articles))
            fetch.return_value = (listed, dict(Counter(a.source_name for a in listed)))
            ai_cls.return_value = MagicMock(evaluate=self.evaluate, repair_words=self.repair_words)
            pipeline = Pipeline(settings=settings, storage=self.storage, flow_config=config)
            return await pipeline.run(dry_run=dry_run)

    @property
    def bodies_given(self) -> list[str | None]:
        return [call.kwargs["body_pl"] for call in self.evaluate.call_args_list]


@pytest.fixture
def world() -> Iterator[World]:
    with respx.mock(assert_all_called=False) as router:
        w = World(router)

        def send(request: httpx.Request) -> httpx.Response:
            w.posts.append(json.loads(request.content)["text"])
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

        router.post("https://api.telegram.org/botfake:token/sendMessage").mock(side_effect=send)
        yield w


async def test_ai_judges_the_page_and_the_post_carries_the_whole_summary(world: World) -> None:
    article = _article(1)
    world.page(article).respond(200, text=_PAGE)

    stats = await world.run(article)

    [body] = world.bodies_given
    assert body is not None
    assert len(body) > 200
    assert world.storage.get_body(article.id) == body
    [post] = world.posts
    assert _SUMMARY in post
    assert f'<a href="{article.url}">' in post
    assert stats.alerts == []


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(404), "ArticleGoneError"),
        (httpx.Response(403, text="Just a moment..."), "HTTPStatusError"),
        (httpx.Response(200, text="<html><body>Nowa strona</body></html>"), "BodyParseError"),
        (httpx.ConnectTimeout("slow"), "ConnectTimeout"),
    ],
)
async def test_unreadable_page_falls_back_to_the_lead(
    world: World, response: httpx.Response | Exception, reason: str
) -> None:
    article = _article(1)
    world.page(article).mock(side_effect=[response] * 3)  # up to three attempts

    stats = await world.run(article)

    assert world.bodies_given == [None]
    assert stats.posted == 1
    assert stats.errors == 0
    assert stats.alerts == []  # one page is an accident, not a pattern
    report = _build_run_report(stats, dry_run=False)
    assert "Повний текст" in report
    assert reason in report


async def test_unreachable_site_is_left_alone_after_two_pages_and_alerts(world: World) -> None:
    articles = [_article(n) for n in range(4)]
    routes = [world.page(a).mock(side_effect=httpx.ConnectTimeout("slow")) for a in articles]

    stats = await world.run(*articles)

    assert [r.call_count for r in routes] == [3, 3, 0, 0]
    assert stats.posted == 4
    [alert] = stats.alerts
    assert f"{_RZ24} (4)" in alert


async def test_a_page_that_answers_between_timeouts_keeps_the_source_in_use(world: World) -> None:
    articles = [_article(n) for n in range(4)]
    slow = httpx.ConnectTimeout("slow")
    world.page(articles[0]).mock(side_effect=slow)
    world.page(articles[1]).respond(404)  # the site itself is up
    world.page(articles[2]).mock(side_effect=slow)
    world.page(articles[3]).respond(200, text=_PAGE)

    await world.run(*articles)

    assert [body is not None for body in world.bodies_given] == [False, False, False, True]


async def test_page_that_never_finishes_does_not_hold_the_run(world: World) -> None:
    articles = [_article(n) for n in range(3)]
    requested: list[str] = []

    async def trickle(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        await asyncio.sleep(30)  # each chunk arrives in time, the page never ends
        return httpx.Response(200, text=_PAGE)

    for article in articles:
        world.page(article).mock(side_effect=trickle)

    with patch("rz_flow.article_body._MAX_SECONDS_PER_PAGE", 0.05):
        stats = await asyncio.wait_for(world.run(*articles), timeout=5)

    assert requested == [a.url for a in articles[:2]]  # unreachable, like a timeout
    assert world.bodies_given == [None, None, None]
    assert stats.posted == 3


async def test_one_readable_page_means_no_alert(world: World) -> None:
    articles = [_article(n) for n in range(3)]
    world.page(articles[0]).respond(404)
    world.page(articles[1]).respond(200, text=_PAGE)
    world.page(articles[2]).respond(404)

    stats = await world.run(*articles)

    assert stats.alerts == []


async def test_deferred_article_and_dry_run_store_no_text(world: World) -> None:
    article = _article(1)
    world.page(article).respond(200, text=_PAGE)
    await world.run(article, dry_run=True)
    assert world.storage.get_body(article.id) is None

    world.evaluate.side_effect = GeminiUnavailableError("503")
    await world.run(article)
    assert world.storage.get_body(article.id) is None


async def test_losing_the_text_does_not_lose_the_outcome(world: World) -> None:
    article = _article(1)
    world.page(article).respond(200, text=_PAGE)
    world.storage.save_body = AsyncMock(side_effect=RuntimeError("turso"))  # type: ignore[method-assign]

    stats = await world.run(article)

    record = world.storage.get_record(article.id)
    assert record is not None
    assert record.decision == Decision.POSTED
    assert stats.alerts == []


async def test_turned_off_no_page_is_requested(world: World) -> None:
    article = _article(1)
    route = world.page(article).respond(200, text=_PAGE)

    stats = await world.run(article, full_text=False)

    assert not route.called
    assert world.bodies_given == [None]
    assert "Повний текст" not in _build_run_report(stats, dry_run=False)


@pytest.mark.parametrize("override", [True, False])
async def test_the_env_switch_beats_the_config_file(world: World, override: bool) -> None:
    article = _article(1)
    route = world.page(article).respond(200, text=_PAGE)

    await world.run(article, full_text=not override, override=override)

    assert route.called is override
    assert [body is not None for body in world.bodies_given] == [override]


def _broken_decision(**changes: object) -> AIDecision:
    broken = {"ua_title": "Zапис відкрито", "ua_summary": "Вступ.\n\n• Філія на Krakowською"}
    return _decision().model_copy(update={**broken, **changes})


async def test_mixed_words_are_repaired_before_the_post(world: World) -> None:
    article = _article(1)
    world.page(article).respond(200, text=_PAGE)
    world.evaluate.return_value = _broken_decision()
    world.repair_words.return_value = {"Zапис": "Запис", "Krakowською": "Krakowską"}

    stats = await world.run(article)

    [post] = world.posts
    assert "Запис відкрито" in post
    assert "• Філія на Krakowską" in post
    record = world.storage.get_record(article.id)
    assert record is not None
    assert record.ua_title == "Запис відкрито"
    assert "Мішані літери" not in _build_run_report(stats, dry_run=False)


@pytest.mark.parametrize(
    "answer", [{"return_value": {}}, {"side_effect": GeminiUnavailableError("503")}]
)
async def test_unrepaired_words_do_not_hold_the_post_and_are_reported(
    world: World, answer: dict[str, object]
) -> None:
    article = _article(1)
    world.page(article).respond(200, text=_PAGE)
    world.evaluate.return_value = _broken_decision()
    world.repair_words.configure_mock(**answer)

    stats = await world.run(article)

    assert len(world.posts) == 1
    assert stats.posted == 1
    assert stats.deferred == 0
    assert "Мішані літери в пості</b>: Zапис, Krakowською" in _build_run_report(
        stats, dry_run=False
    )


async def test_a_greek_letter_that_stays_is_reported(world: World) -> None:
    article = _article(1)
    world.page(article).respond(200, text=_PAGE)
    world.evaluate.return_value = _broken_decision(ua_title="Нова зустріψ", ua_summary="Вступ.")
    world.repair_words.return_value = {}

    stats = await world.run(article)

    assert len(world.posts) == 1
    assert "Мішані літери в пості</b>: зустріψ" in _build_run_report(stats, dry_run=False)


async def test_no_repair_request_for_a_clean_post_or_a_skipped_article(world: World) -> None:
    clean, skipped = _article(1), _article(2)
    world.page(clean).respond(200, text=_PAGE)
    world.page(skipped).respond(200, text=_PAGE)
    world.evaluate.side_effect = [_decision(), _broken_decision(is_interesting=False, score=2.0)]

    await world.run(clean, skipped)

    world.repair_words.assert_not_awaited()


def test_committed_config_reads_the_full_text() -> None:
    assert load_flow_config().pipeline.read_full_text is True

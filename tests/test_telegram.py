"""Tests for the Telegram publisher (mocked HTTP with respx).

respx intercepts httpx calls at the transport level — no real network.
This tests our message formatting, API call structure, retry logic,
and rate-limit handling.
"""

import html
import json
import re
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from httpx import Response
from structlog.testing import capture_logs

from rz_flow.models import AIDecision, Article, Category, CategoryTag, Decision
from rz_flow.telegram import (
    TelegramDeliveryUnknownError,
    TelegramPublisher,
    TelegramRateLimitedError,
    TelegramRejectedError,
    TelegramUnreachableError,
    _build_message,
    _html_escape,
    format_run_report_clock,
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _make_article(article_id: str = "TESTID123456789") -> Article:
    return Article(
        id=article_id,
        url=f"https://rzeszow24.info/imprezy/test/{article_id}",
        category=Category.IMPREZY,
        title_pl="Festiwal w Rzeszowie",
        summary_pl="Festiwal muzyczny odbędzie się w centrum.",
    )


def _make_decision(ua_title: str = "Фестиваль у Жешові") -> AIDecision:
    return AIDecision(
        is_interesting=True,
        is_event=True,
        score=8.0,
        category_tag=CategoryTag.FESTIVAL,
        ua_title=ua_title,
        ua_summary="У центрі міста відбудеться великий музичний фестиваль з безкоштовним входом.",
        reason="Major public event",
    )


def _tg_url(method: str, token: str = "fake-token") -> str:
    return f"https://api.telegram.org/bot{token}/{method}"


# ── Unit tests for message formatting ────────────────────────────────────────
class TestHtmlEscape:
    def test_escapes_ampersand(self) -> None:
        assert _html_escape("A&B") == "A&amp;B"

    def test_escapes_less_than(self) -> None:
        assert _html_escape("<tag>") == "&lt;tag&gt;"

    def test_escapes_double_quote(self) -> None:
        assert _html_escape('say "hi"') == "say &quot;hi&quot;"

    def test_leaves_normal_text_unchanged(self) -> None:
        assert _html_escape("Normal text 2026") == "Normal text 2026"


class TestBuildMessage:
    def test_contains_ua_title(self) -> None:
        article = _make_article()
        decision = _make_decision("Фестиваль у Жешові 2026")
        msg = _build_message(article, decision)
        assert "Фестиваль у Жешові 2026" in msg

    def test_contains_article_url(self) -> None:
        article = _make_article()
        decision = _make_decision()
        msg = _build_message(article, decision)
        assert article.url in msg

    def test_contains_ua_summary(self) -> None:
        article = _make_article()
        decision = _make_decision()
        msg = _build_message(article, decision)
        assert decision.ua_summary in msg

    def test_uses_bold_for_title(self) -> None:
        article = _make_article()
        decision = _make_decision()
        msg = _build_message(article, decision)
        assert "<b>" in msg and "</b>" in msg

    def test_title_with_html_special_chars_escaped(self) -> None:
        article = _make_article()
        decision = _make_decision("Фестиваль <Rock & Roll>")
        msg = _build_message(article, decision)
        assert "<Rock" not in msg  # raw < should be escaped
        assert "&lt;Rock" in msg
        assert "&amp; Roll" in msg

    def test_message_within_telegram_limit(self) -> None:
        article = _make_article()
        decision = _make_decision("A" * 200)
        msg = _build_message(article, decision)
        assert len(msg) <= 4096

    def test_link_label_uses_domain_from_article_url(self) -> None:
        """QW-1: link label should reflect the actual source domain, not a hardcoded string."""
        article = Article(
            id="rzn/some-slug",
            url="https://rzeszow-news.pl/some-slug/",
            category=Category.IMPREZY,
            title_pl="Test",
            summary_pl="",
        )
        decision = _make_decision()
        msg = _build_message(article, decision)
        assert "rzeszow-news.pl" in msg
        assert "rzeszow24.info" not in msg

    def test_link_label_rzeszow24_domain(self) -> None:
        """Articles from rzeszow24.info should show that domain in the link label."""
        article = _make_article()  # URL is rzeszow24.info
        decision = _make_decision()
        msg = _build_message(article, decision)
        assert "rzeszow24.info" in msg

    def test_includes_hashtag_for_festival(self) -> None:
        """QW-8: festival category tag should add #фестиваль hashtag."""
        article = _make_article()
        decision = _make_decision()  # CategoryTag.FESTIVAL
        msg = _build_message(article, decision)
        assert "#фестиваль" in msg

    def test_includes_hashtag_for_concert(self) -> None:
        """QW-8: concert category tag should add #концерт hashtag."""
        article = _make_article()
        decision = AIDecision(
            is_interesting=True,
            is_event=True,
            score=8.0,
            category_tag=CategoryTag.CONCERT,
            ua_title="Концерт",
            ua_summary="Опис.",
            reason="Concert",
        )
        msg = _build_message(article, decision)
        assert "#концерт" in msg

    def test_no_hashtag_for_inne(self) -> None:
        """QW-8: 'inne' (other) category should produce no hashtag line."""
        article = _make_article()
        decision = AIDecision(
            is_interesting=True,
            is_event=False,
            score=7.5,
            category_tag=CategoryTag.OTHER,
            ua_title="Новина",
            ua_summary="Опис.",
            reason="General news",
        )
        msg = _build_message(article, decision)
        assert "#" not in msg

    def test_staging_prepends_visible_banner(self) -> None:
        article = _make_article()
        decision = _make_decision()
        msg = _build_message(article, decision, staging=True)
        assert msg.startswith("<b>🧪 STAGING</b>")
        assert "Чернетковий канал" in msg
        assert "Фестиваль" in msg  # title still present after banner

    def test_non_staging_has_no_staging_banner(self) -> None:
        article = _make_article()
        decision = _make_decision()
        msg = _build_message(article, decision, staging=False)
        assert "🧪 STAGING" not in msg

    def test_message_truncated_when_over_4096_chars(self) -> None:
        """Very long summaries must be truncated to fit Telegram's 4096-char limit."""
        article = _make_article()
        # Summary long enough to push the rendered message well over the limit
        long_decision = AIDecision(
            is_interesting=True,
            is_event=True,
            score=8.0,
            category_tag=CategoryTag.FESTIVAL,
            ua_title="Т" * 200,
            ua_summary="С" * 4000,
            reason="test",
        )
        msg = _build_message(article, long_decision)
        assert len(msg) <= 4096
        assert "trimmed" in msg or msg.endswith("…")


class TestFormatRunReportClock:
    def test_utc_when_timezone_unset(self) -> None:
        from datetime import UTC, datetime

        now = datetime(2026, 5, 3, 11, 5, tzinfo=UTC)
        assert format_run_report_clock(now, None) == "03.05 11:05 UTC"

    def test_warsaw_summer_time(self) -> None:
        from datetime import UTC, datetime

        now = datetime(2026, 5, 3, 11, 5, tzinfo=UTC)
        assert format_run_report_clock(now, "Europe/Warsaw") == "03.05 13:05 CEST"


class TestFormatRunReportElapsed:
    def test_seconds_only(self) -> None:
        from rz_flow.telegram import _format_run_report_elapsed

        assert _format_run_report_elapsed(0) == "0s"
        assert _format_run_report_elapsed(45) == "45s"

    def test_minutes(self) -> None:
        from rz_flow.telegram import _format_run_report_elapsed

        assert _format_run_report_elapsed(138) == "2m 18s"

    def test_hours(self) -> None:
        from rz_flow.telegram import _format_run_report_elapsed

        assert _format_run_report_elapsed(3725) == "1h 2m 5s"


class TestBuildRunReport:
    def test_source_lines_use_clickable_links_when_url_known(self) -> None:
        """Admin report: each source name links to its configured base_url."""
        from rz_flow.pipeline import ArticleRunEntry, PipelineStats
        from rz_flow.telegram import _build_run_report

        stats = PipelineStats(
            dry_run=True,
            total_scraped=34,
            new_articles=1,
            elapsed_s=138,
            report_gemini_model="gemini-2.0-flash",
            report_ai_min_score=7.0,
            source_scraped={"rzeszow-news.pl": 15, "rzeszow24/najnowsze": 17},
            source_new={"rzeszow-news.pl": 1, "rzeszow24/najnowsze": 0},
            source_urls={
                "rzeszow-news.pl": "https://rzeszow-news.pl",
                "rzeszow24/najnowsze": "https://rzeszow24.info/najnowsze",
            },
            article_log=[
                ArticleRunEntry(
                    article_id="rzn/x",
                    title_pl="T",
                    ua_title="Ukr",
                    score=8.0,
                    decision=Decision.POSTED,
                    source_name="rzeszow-news.pl",
                    article_url="https://rzeszow-news.pl/wiadomosci/slug/",
                    ai_reason="Local relevance high",
                    ai_ua_summary="Короткий опис для каналу.",
                )
            ],
            posted=1,
        )
        text = _build_run_report(stats, dry_run=True)
        assert "2m 18s" in text
        assert "gemini-2.0-flash" in text
        assert "min score" in text and "7.0" in text
        assert "<code>gemini" not in text  # model/score plain text, not code links
        assert "34 scraped -> 1 new -> posted 1 · skipped 0 · errors 0" in text
        assert "<blockquote>" in text
        assert "<b>Sources</b>" in text
        assert "<b>Articles</b>" in text
        assert "<b>Summary</b>" in text
        assert 'href="https://rzeszow-news.pl"' in text
        assert " UTC\n" in text
        assert 'href="https://rzeszow24.info/najnowsze"' in text
        assert "<b>rzeszow-news.pl</b>" in text
        assert 'href="https://rzeszow-news.pl/wiadomosci/slug/"' in text
        assert "Local relevance high" in text
        assert "Короткий опис для каналу." in text
        assert "<blockquote expandable>" in text

    def test_run_report_header_uses_display_timezone_when_set(self) -> None:
        from rz_flow.pipeline import PipelineStats
        from rz_flow.telegram import _build_run_report

        text = _build_run_report(
            PipelineStats(), dry_run=False, report_display_timezone="Europe/Warsaw"
        )
        first = text.split("\n", 1)[0]
        assert " UTC" not in first
        assert "Rz-Flow" in first
        assert "not_evaluated_this_run" not in text

    def test_run_report_shows_staging_in_header(self) -> None:
        from rz_flow.pipeline import PipelineStats
        from rz_flow.telegram import _build_run_report

        text = _build_run_report(PipelineStats(), dry_run=False, staging=True)
        assert "[STAGING]" in text.split("\n", 1)[0]

    def test_run_report_shows_dry_run_and_staging_together(self) -> None:
        from rz_flow.pipeline import PipelineStats
        from rz_flow.telegram import _build_run_report

        text = _build_run_report(PipelineStats(), dry_run=True, staging=True)
        first = text.split("\n", 1)[0]
        assert "[DRY RUN STAGING]" in first

    def test_truncate_telegram_html_avoids_unclosed_tags(self) -> None:
        """Long run reports used to slice mid-tag and break sendMessage HTML parse."""
        from rz_flow.telegram import _MAX_MESSAGE_LEN, _truncate_telegram_html

        filler = "w" * 6000
        text = (
            "<b>📊 Rz-Flow</b>\n"
            "<blockquote>meta</blockquote>\n"
            "<b>Articles</b>\n"
            "<b>src</b>\n"
            f'  ✅ 8.0 · <a href="https://example.com/a">Title</a>\n'
            "<blockquote expandable>\nDetails\n"
            f"<b>AI</b>: {filler}\n</blockquote>"
        )
        out = _truncate_telegram_html(text, max_len=_MAX_MESSAGE_LEN)
        assert len(out) <= _MAX_MESSAGE_LEN
        assert "… trimmed" in out
        assert out.count("<blockquote") == out.count("</blockquote>")
        assert out.count("<b>") == out.count("</b>")
        assert out.count("<a ") == out.count("</a>")

    def test_run_report_uses_report_icon_when_set(self) -> None:
        from rz_flow.pipeline import ArticleRunEntry, PipelineStats
        from rz_flow.telegram import _build_run_report

        stats = PipelineStats(
            article_log=[
                ArticleRunEntry(
                    article_id="x",
                    title_pl="T",
                    ua_title=None,
                    score=None,
                    decision=Decision.SKIPPED,
                    error_msg="quota message",
                    report_icon="⏸",
                    article_url="https://example.com/news/1",
                )
            ],
        )
        text = _build_run_report(stats, dry_run=False)
        assert "⏸" in text
        assert "quota message" in text
        assert "<b>-</b>" in text  # grouped under unknown source when source_name empty
        assert 'href="https://example.com/news/1"' in text

    def test_run_report_includes_remaining_queue(self) -> None:
        """Admin report lists articles not started (post cap / quota tail)."""
        from rz_flow.pipeline import PipelineStats, RemainingArticleBrief
        from rz_flow.telegram import _build_run_report

        stats = PipelineStats(
            total_scraped=10,
            new_articles=5,
            posted=2,
            skipped=0,
            errors=0,
            post_cap_reached=True,
            remaining_stop_reason="post_cap",
            remaining_queued=[
                RemainingArticleBrief(
                    article_id="a1",
                    title_pl="Tytuł A",
                    url="https://example.com/a1",
                    source_name="rzeszow24/najnowsze",
                ),
                RemainingArticleBrief(
                    article_id="a2",
                    title_pl="Tytuł B",
                    url="",
                    source_name="",
                ),
            ],
        )
        text = _build_run_report(stats, dry_run=False)
        assert "<b>Pending evaluation</b>" in text
        assert "not evaluated this run: 2" in text
        assert "Post limit reached for this run" in text
        assert 'href="https://example.com/a1"' in text
        assert "rzeszow24/najnowsze" in text
        assert "Tytuł B" in text
        assert "not_evaluated_this_run=2" in text

    def test_run_report_remaining_queue_quota_intro(self) -> None:
        """Admin pending-evaluation block uses quota wording when remaining_stop_reason is quota."""
        from rz_flow.pipeline import PipelineStats, RemainingArticleBrief
        from rz_flow.telegram import _build_run_report

        stats = PipelineStats(
            remaining_stop_reason="quota",
            remaining_queued=[
                RemainingArticleBrief(
                    article_id="q1",
                    title_pl="Title Q",
                    url="https://example.com/q",
                    source_name="src",
                )
            ],
        )
        text = _build_run_report(stats, dry_run=False)
        assert "<b>Pending evaluation</b>" in text
        assert "Gemini quota exhausted" in text

    def test_run_report_remaining_queue_unknown_reason_fallback(self) -> None:
        """Non-empty queue with unknown reason uses generic intro."""
        from rz_flow.pipeline import PipelineStats, RemainingArticleBrief
        from rz_flow.telegram import _build_run_report

        stats = PipelineStats(
            remaining_stop_reason="weird",
            remaining_queued=[
                RemainingArticleBrief(
                    article_id="x1",
                    title_pl="T",
                    url="https://example.com/x",
                )
            ],
        )
        text = _build_run_report(stats, dry_run=False)
        assert "Not processed in this run:" in text

    def test_run_report_remaining_queue_lists_all_rows(self) -> None:
        """All queued rows appear in the report (no artificial cap)."""
        from rz_flow.pipeline import PipelineStats, RemainingArticleBrief
        from rz_flow.telegram import _build_run_report

        queued = [
            RemainingArticleBrief(
                article_id=f"id{i}",
                title_pl=f"Title {i}",
                url=f"https://example.com/{i}",
            )
            for i in range(17)
        ]
        stats = PipelineStats(remaining_stop_reason="post_cap", remaining_queued=queued)
        text = _build_run_report(stats, dry_run=False)
        assert "not evaluated this run: 17" in text
        assert "not_evaluated_this_run=17" in text
        for i in range(17):
            assert f"Title {i}" in text
        assert "… " not in text


# ── Integration tests with mocked HTTP ───────────────────────────────────────
class TestPostLinks:
    """The "details" link opens the right Article whatever its URL contains."""

    @respx.mock
    async def test_url_with_ampersand_and_quote_is_escaped_and_resolves(self) -> None:
        url = 'https://rzeszow-news.pl/a-b/?x=1&y="2"'
        article = _make_article().model_copy(update={"url": url})
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 1}})
        )

        await TelegramPublisher(bot_token="fake-token", channel_id="-1").publish(
            article, _make_decision()
        )

        text = json.loads(route.calls[0].request.content)["text"]
        hrefs = re.findall(r'<a href="([^"]*)">', text)
        assert hrefs == ["https://rzeszow-news.pl/a-b/?x=1&amp;y=&quot;2&quot;"]
        assert html.unescape(hrefs[0]) == url

    def test_title_and_summary_quotes_are_escaped(self) -> None:
        decision = _make_decision('Фестиваль "Жешів"').model_copy(
            update={"ua_summary": 'Гурт "Океан" & друзі'}
        )

        msg = _build_message(_make_article(), decision)

        assert "Фестиваль &quot;Жешів&quot;" in msg
        assert "Гурт &quot;Океан&quot; &amp; друзі" in msg

    @respx.mock
    @pytest.mark.parametrize("single_attempt", [False, True], ids=["main", "events"])
    async def test_channel_post_requests_a_preview_of_the_article(
        self, single_attempt: bool
    ) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 1}})
        )
        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-1")
        article = _make_article()

        send = publisher.publish_once if single_attempt else publisher.publish
        await send(article, _make_decision())

        data = json.loads(route.calls[0].request.content)
        assert data["link_preview_options"] == {"is_disabled": False, "url": article.url}
        assert "disable_web_page_preview" not in data

    @respx.mock
    async def test_alerts_never_send_the_deprecated_preview_parameter(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 1}})
        )

        await TelegramPublisher(
            bot_token="fake-token", channel_id="-1", admin_chat_id="2"
        ).send_alert("x")

        assert "disable_web_page_preview" not in json.loads(route.calls[0].request.content)


class TestTelegramPublisher:
    @respx.mock
    async def test_successful_publish_returns_result(self) -> None:
        respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(
                200,
                json={"ok": True, "result": {"message_id": 123}},
            )
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        result = await publisher.publish(_make_article(), _make_decision())

        assert result.message_id == 123
        assert result.article_id == "TESTID123456789"
        assert result.chat_id == "-100123"

    @respx.mock
    async def test_publish_sends_html_parse_mode(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 1}})
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        await publisher.publish(_make_article(), _make_decision())

        sent_body = route.calls[0].request.content
        import json

        data = json.loads(sent_body)
        assert data["parse_mode"] == "HTML"
        assert data["chat_id"] == "-100123"

    @respx.mock
    async def test_publish_staging_includes_banner_in_text(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 1}})
        )
        publisher = TelegramPublisher(
            bot_token="fake-token",
            channel_id="-100123",
            mark_channel_posts_staging=True,
        )
        await publisher.publish(_make_article(), _make_decision())
        import json

        data = json.loads(route.calls[0].request.content)
        assert "🧪 STAGING" in data["text"]
        assert "Чернетковий канал" in data["text"]

    @respx.mock
    async def test_5xx_is_delivery_unknown_and_not_retried(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(500, json={"ok": False, "description": "Internal Server Error"})
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        with pytest.raises(TelegramDeliveryUnknownError):
            await publisher.publish(_make_article(), _make_decision())
        assert route.call_count == 1

    @respx.mock
    async def test_5xx_with_html_body_is_delivery_unknown(self) -> None:
        respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(502, text="<html>Bad Gateway</html>")
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        with pytest.raises(TelegramDeliveryUnknownError, match="502"):
            await publisher.publish(_make_article(), _make_decision())

    @respx.mock
    async def test_read_timeout_is_delivery_unknown_and_not_retried(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(side_effect=httpx.ReadTimeout("timed out"))

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        with pytest.raises(TelegramDeliveryUnknownError):
            await publisher.publish(_make_article(), _make_decision())
        assert route.call_count == 1

    @patch("rz_flow.telegram._sleep", new_callable=AsyncMock)
    @respx.mock
    async def test_publish_respects_retry_after_header_on_429(self, mock_sleep: AsyncMock) -> None:
        """429 response: waits once for the Retry-After value, then retries once."""
        call_count = 0

        def side_effect(request: httpx.Request) -> Response:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return Response(429, headers={"Retry-After": "3"})
            return Response(200, json={"ok": True, "result": {"message_id": 77}})

        respx.post(_tg_url("sendMessage")).mock(side_effect=side_effect)

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        result = await publisher.publish(_make_article(), _make_decision())

        assert result.message_id == 77
        mock_sleep.assert_awaited_once_with(3.0)

    @patch("rz_flow.telegram._sleep", new_callable=AsyncMock)
    @respx.mock
    async def test_429_retry_after_from_json_body_wins_over_header(
        self, mock_sleep: AsyncMock
    ) -> None:
        responses = iter(
            [
                Response(
                    429,
                    headers={"Retry-After": "30"},
                    json={"ok": False, "parameters": {"retry_after": 7}},
                ),
                Response(200, json={"ok": True, "result": {"message_id": 1}}),
            ]
        )
        respx.post(_tg_url("sendMessage")).mock(side_effect=lambda _req: next(responses))

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        await publisher.publish(_make_article(), _make_decision())

        mock_sleep.assert_awaited_once_with(7.0)

    @patch("rz_flow.telegram._sleep", new_callable=AsyncMock)
    @respx.mock
    async def test_429_without_retry_after_waits_default(self, mock_sleep: AsyncMock) -> None:
        responses = iter(
            [Response(429), Response(200, json={"ok": True, "result": {"message_id": 1}})]
        )
        respx.post(_tg_url("sendMessage")).mock(side_effect=lambda _req: next(responses))

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        await publisher.publish(_make_article(), _make_decision())

        mock_sleep.assert_awaited_once_with(5.0)

    @patch("rz_flow.telegram._sleep", new_callable=AsyncMock)
    @respx.mock
    async def test_429_over_60s_raises_rate_limited_without_waiting(
        self, mock_sleep: AsyncMock
    ) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(429, json={"ok": False, "parameters": {"retry_after": 61}})
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        with pytest.raises(TelegramRateLimitedError):
            await publisher.publish(_make_article(), _make_decision())

        mock_sleep.assert_not_awaited()
        assert route.call_count == 1

    @patch("rz_flow.telegram._sleep", new_callable=AsyncMock)
    @respx.mock
    async def test_second_429_raises_rate_limited_after_one_wait(
        self, mock_sleep: AsyncMock
    ) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(429, json={"ok": False, "parameters": {"retry_after": 2}})
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        with pytest.raises(TelegramRateLimitedError):
            await publisher.publish(_make_article(), _make_decision())

        mock_sleep.assert_awaited_once_with(2.0)
        assert route.call_count == 2

    @respx.mock
    async def test_connect_error_is_retried_then_unreachable(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            side_effect=httpx.ConnectError("Connection refused")
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        with pytest.raises(TelegramUnreachableError):
            await publisher.publish(_make_article(), _make_decision())

        assert route.call_count == 4

    @respx.mock
    async def test_publish_once_does_not_retry_connect_error(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            side_effect=httpx.ConnectError("Connection refused")
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        with pytest.raises(TelegramUnreachableError):
            await publisher.publish_once(_make_article(), _make_decision())

        assert route.call_count == 1

    @respx.mock
    async def test_4xx_is_rejected_at_once_with_telegram_description(self) -> None:
        """A 4xx other than 429 cannot succeed on retry: one request, then raise."""
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(
                400,
                json={"ok": False, "description": "Bad Request: can't parse entities"},
            )
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        with pytest.raises(TelegramRejectedError, match="can't parse entities"):
            await publisher.publish(_make_article(), _make_decision())
        assert route.call_count == 1

    @respx.mock
    async def test_send_alert_swallows_network_exception(self) -> None:
        """A network-level error in send_alert must never propagate."""
        respx.post(_tg_url("sendMessage")).mock(
            side_effect=httpx.ConnectError("Connection refused")
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        # Must not raise
        await publisher.send_alert("Test alert")

    @respx.mock
    async def test_send_alert_does_not_raise_on_failure(self) -> None:
        """Alert failures must never crash the pipeline."""
        respx.post(_tg_url("sendMessage")).mock(return_value=Response(500, text="Error"))

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        # Should not raise
        await publisher.send_alert("Test alert message")

    @respx.mock
    async def test_send_alert_prefixes_with_warning_emoji(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 1}})
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")
        await publisher.send_alert("Something went wrong")

        import json

        data = json.loads(route.calls[0].request.content)
        assert "⚠️" in data["text"]
        assert "Something went wrong" in data["text"]

    @respx.mock
    async def test_send_alert_uses_admin_chat_id_when_set(self) -> None:
        """QW-6: alerts go to admin_chat_id, not the public channel."""
        import json

        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 1}})
        )

        publisher = TelegramPublisher(
            bot_token="fake-token",
            channel_id="-100channel",
            admin_chat_id="99999admin",
        )
        await publisher.send_alert("Crash!")

        data = json.loads(route.calls[0].request.content)
        assert data["chat_id"] == "99999admin"

    @respx.mock
    async def test_send_alert_falls_back_to_channel_when_no_admin_chat(self) -> None:
        """QW-6: when admin_chat_id is unset, alert falls back to the public channel."""
        import json

        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 1}})
        )

        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100channel")
        await publisher.send_alert("Crash!")

        data = json.loads(route.calls[0].request.content)
        assert data["chat_id"] == "-100channel"


class TestSendRunReportRespx:
    """TelegramPublisher.send_run_report — HTTP handling (no real Telegram)."""

    @respx.mock
    async def test_send_run_report_posts_to_admin_chat(self) -> None:
        import json

        from rz_flow.pipeline import PipelineStats

        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 99}})
        )
        publisher = TelegramPublisher(
            bot_token="fake-token",
            channel_id="-100channel",
            admin_chat_id="777admin",
        )
        await publisher.send_run_report(PipelineStats(posted=1, skipped=0), dry_run=False)

        assert route.called
        data = json.loads(route.calls[0].request.content)
        assert data["chat_id"] == "777admin"
        assert data["parse_mode"] == "HTML"
        assert data["link_preview_options"] == {"is_disabled": True}
        assert "disable_web_page_preview" not in data

    @respx.mock
    async def test_send_run_report_splits_long_html_into_multiple_messages(self) -> None:
        """Telegram 4096 limit: long admin reports are sent as several sendMessage calls."""
        import json

        from rz_flow.models import Decision
        from rz_flow.pipeline import ArticleRunEntry, PipelineStats

        long_reason = "R" * 500
        long_summary = "S" * 500
        entries = [
            ArticleRunEntry(
                article_id=f"id{i}",
                title_pl="T" * 80,
                ua_title="U" * 80,
                score=5.0,
                decision=Decision.SKIPPED,
                source_name="src",
                article_url="https://example.com/" + "p" * 120,
                ai_reason=long_reason,
                ai_ua_summary=long_summary,
            )
            for i in range(20)
        ]
        stats = PipelineStats(article_log=entries, posted=0, skipped=4, new_articles=4)
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": True, "result": {"message_id": 42}})
        )
        publisher = TelegramPublisher(
            bot_token="fake-token",
            channel_id="-100channel",
            admin_chat_id="777admin",
        )
        await publisher.send_run_report(stats, dry_run=False)

        assert len(route.calls) >= 2
        for call in route.calls:
            payload = json.loads(call.request.content)
            assert len(payload["text"]) <= 4096
        from rz_flow.pipeline import PipelineStats

        respx.post(_tg_url("sendMessage")).mock(return_value=Response(500, text="Error"))
        publisher = TelegramPublisher(
            bot_token="fake-token",
            channel_id="-100channel",
            admin_chat_id="777admin",
        )
        await publisher.send_run_report(PipelineStats())

    @respx.mock
    async def test_send_run_report_swallows_ok_false_with_200(self) -> None:
        from rz_flow.pipeline import PipelineStats

        respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(
                200, json={"ok": False, "description": "Forbidden: bot was blocked"}
            )
        )
        publisher = TelegramPublisher(
            bot_token="fake-token",
            channel_id="-100channel",
            admin_chat_id="777admin",
        )
        await publisher.send_run_report(PipelineStats())

    @respx.mock
    async def test_send_alert_swallows_ok_false_with_200(self) -> None:
        """Telegram can return HTTP 200 with ok:false — alert must not raise."""
        respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": False, "description": "chat not found"})
        )
        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100channel")
        await publisher.send_alert("oops")


_ADMIN_SEND_FAILURES = [
    pytest.param(Response(500, text="Error"), id="non-2xx"),
    pytest.param(Response(200, json={"ok": False, "description": "chat not found"}), id="ok-false"),
    pytest.param(httpx.ConnectError("Connection refused"), id="connect-error"),
    pytest.param(httpx.ReadTimeout("timed out"), id="read-timeout"),
]


def _mock_send_failure(failure: Response | Exception) -> None:
    if isinstance(failure, Response):
        respx.post(_tg_url("sendMessage")).mock(return_value=failure)
    else:
        respx.post(_tg_url("sendMessage")).mock(side_effect=failure)


class TestAdminSendFailuresAreLogged:
    """Alerts and run reports never raise, but every failed send leaves a log line."""

    @respx.mock
    @pytest.mark.parametrize("failure", _ADMIN_SEND_FAILURES)
    async def test_alert_logs_failure(self, failure: Response | Exception) -> None:
        _mock_send_failure(failure)
        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100channel")

        with capture_logs() as logs:
            await publisher.send_alert("oops")

        events = [entry["event"] for entry in logs]
        assert "alert_send_failed" in events
        assert "admin_alert_sent" not in events

    @respx.mock
    @pytest.mark.parametrize("failure", _ADMIN_SEND_FAILURES)
    async def test_run_report_logs_failure(self, failure: Response | Exception) -> None:
        from rz_flow.pipeline import PipelineStats

        _mock_send_failure(failure)
        publisher = TelegramPublisher(
            bot_token="fake-token", channel_id="-100channel", admin_chat_id="777admin"
        )

        with capture_logs() as logs:
            await publisher.send_run_report(PipelineStats())

        events = [entry["event"] for entry in logs]
        assert "run_report_send_failed" in events
        assert "run_report_sent" not in events

    @respx.mock
    async def test_alert_logs_telegram_description(self) -> None:
        respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(
                403, json={"ok": False, "description": "Forbidden: bot was blocked"}
            )
        )
        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100channel")

        with capture_logs() as logs:
            await publisher.send_alert("oops")

        descriptions = [entry.get("tg_description") for entry in logs]
        assert "Forbidden: bot was blocked" in descriptions


def _ok() -> Response:
    return Response(200, json={"ok": True, "result": {"message_id": 99}})


class TestAdminSendRetries:
    """A lost alert or run report chunk hides what happened; a duplicate harms nobody."""

    @respx.mock
    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(httpx.ReadTimeout("timed out"), id="read-timeout"),
            pytest.param(httpx.ConnectError("Connection refused"), id="connect-error"),
            pytest.param(Response(502, text="Bad Gateway"), id="5xx"),
        ],
    )
    async def test_run_report_chunk_is_resent_after_a_failure_it_may_survive(
        self, failure: Response | Exception
    ) -> None:
        from rz_flow.pipeline import PipelineStats

        route = respx.post(_tg_url("sendMessage"))
        route.side_effect = [failure, _ok()]
        publisher = TelegramPublisher(
            bot_token="fake-token", channel_id="-100channel", admin_chat_id="777admin"
        )

        with capture_logs() as logs:
            await publisher.send_run_report(PipelineStats())

        assert route.call_count == 2
        events = [entry["event"] for entry in logs]
        assert "run_report_sent" in events
        assert "run_report_send_failed" not in events

    @respx.mock
    async def test_alert_is_resent_after_a_read_timeout(self) -> None:
        route = respx.post(_tg_url("sendMessage"))
        route.side_effect = [httpx.ReadTimeout("timed out"), _ok()]
        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100channel")

        with capture_logs() as logs:
            await publisher.send_alert("oops")

        assert route.call_count == 2
        assert "admin_alert_sent" in [entry["event"] for entry in logs]

    @respx.mock
    async def test_gives_up_after_three_attempts(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(side_effect=httpx.ReadTimeout("timed out"))
        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100channel")

        with capture_logs() as logs:
            await publisher.send_alert("oops")

        assert route.call_count == 3
        assert "alert_send_failed" in [entry["event"] for entry in logs]

    @respx.mock
    async def test_rejected_message_is_not_resent(self) -> None:
        route = respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(400, json={"ok": False, "description": "can't parse entities"})
        )
        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100channel")

        await publisher.send_alert("oops")

        assert route.call_count == 1


class TestPostOkFalse:
    """Telegram can answer 2xx with ``ok: false``: the Post was not sent."""

    @respx.mock
    async def test_2xx_with_ok_false_is_rejected_with_telegram_description(self) -> None:
        respx.post(_tg_url("sendMessage")).mock(
            return_value=Response(200, json={"ok": False, "description": "chat not found"})
        )
        publisher = TelegramPublisher(bot_token="fake-token", channel_id="-100123")

        with pytest.raises(TelegramRejectedError, match="chat not found"):
            await publisher.publish_once(_make_article(), _make_decision())

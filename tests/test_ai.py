"""Tests for the Gemini AI filter.

We NEVER call the real Gemini API in tests — instead we use unittest.mock
to patch the client. This ensures:
  - Tests run offline (zero cost, zero rate limits)
  - We test our code (prompt building, response parsing, retry logic)
    rather than testing Google's API
  - Tests are fast and deterministic
"""

import json
from concurrent.futures import Future
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from google.genai import errors as genai_errors
from google.genai import types
from tenacity import RetryCallState

from rz_flow.ai import (
    _FULL_TEXT_SUMMARY_PROMPT,
    MAX_SUMMARY_CHARS,
    GeminiAIFilter,
    GeminiQuotaExhaustedError,
    GeminiRateLimitError,
    GeminiResponseIncompleteError,
    GeminiUnavailableError,
    _build_response_schema,
    _build_system_prompt,
    _classify_gemini_error,
    _gemini_retry_wait,
    _is_daily_quota_exhausted,
    _is_truncated,
    _parse_retry_after,
    _tidy_summary,
)
from rz_flow.errors import DeferralError
from rz_flow.models import (
    Article,
    CalendarEntry,
    CalendarVerdict,
    Category,
    CategoryTag,
    DatedEvent,
    StopSignal,
)


def _make_article(
    article_id: str = "TEST_ID_12345678",
    category: Category = Category.IMPREZY,
) -> Article:
    return Article(
        id=article_id,
        url=f"https://rzeszow24.info/imprezy/test/{article_id}",
        category=category,
        title_pl="Festiwal Muzyczny w Rzeszowie 2026",
        summary_pl="W centrum Rzeszowa odbędzie się festiwal muzyczny.",
    )


def _make_gemini_response(payload: dict[str, object]) -> MagicMock:
    """Build a mock Gemini response with .text set to JSON string."""
    mock_response = MagicMock()
    mock_response.text = json.dumps(payload)
    return mock_response


VALID_AI_RESPONSE = {
    "is_interesting": True,
    "is_event": True,
    "score": 8.5,
    "category_tag": "festyn",
    "ua_title": "Музичний Фестиваль у Жешові 2026",
    "ua_summary": "У центрі міста відбудеться великий музичний фестиваль.",
    "reason": "Popular public event relevant to all Rzeszów residents",
}

SKIP_AI_RESPONSE = {
    "is_interesting": False,
    "is_event": False,
    "score": 2.0,
    "category_tag": "inne",
    "ua_title": "Злочинець затриманий поліцією",
    "ua_summary": "Поліція затримала підозрюваного.",
    "reason": "Criminal news, not relevant for the channel",
}


class TestGeminiAIFilterEvaluate:
    @patch("rz_flow.ai.genai.Client")
    async def test_returns_ai_decision_for_interesting_article(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )

        ai = GeminiAIFilter(api_key="fake-key")
        decision = await ai.evaluate(_make_article())

        assert decision.is_interesting is True
        assert decision.score == 8.5
        assert decision.category_tag == CategoryTag.FESTIVAL
        assert "Музичний" in decision.ua_title
        assert decision.ua_summary != ""
        assert decision.reason != ""

    @patch("rz_flow.ai.genai.Client")
    async def test_returns_skip_decision_for_crime_news(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(SKIP_AI_RESPONSE)
        )

        ai = GeminiAIFilter(api_key="fake-key")
        article = _make_article()
        article = article.model_copy(update={"title_pl": "Napad na bank w Rzeszowie"})
        decision = await ai.evaluate(article)

        assert decision.is_interesting is False
        assert decision.score < 7

    @patch("rz_flow.ai.genai.Client")
    async def test_raises_on_empty_gemini_response(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        empty_response = MagicMock()
        empty_response.text = None
        mock_client.aio.models.generate_content = AsyncMock(return_value=empty_response)

        ai = GeminiAIFilter(api_key="fake-key")

        with pytest.raises(ValueError, match="Empty Gemini response"):
            await ai.evaluate(_make_article())

    @patch("rz_flow.ai.genai.Client")
    async def test_raises_on_invalid_json(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        bad_response = MagicMock()
        bad_response.text = "not json at all"
        mock_client.aio.models.generate_content = AsyncMock(return_value=bad_response)

        ai = GeminiAIFilter(api_key="fake-key")
        with pytest.raises(json.JSONDecodeError):
            await ai.evaluate(_make_article())

    @patch("rz_flow.ai.genai.Client")
    async def test_passes_article_content_to_gemini(self, mock_client_cls: MagicMock) -> None:
        """Verify that article title and summary are included in the prompt."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )

        ai = GeminiAIFilter(api_key="fake-key")
        article = _make_article()
        await ai.evaluate(article)

        call_kwargs = mock_client.aio.models.generate_content.call_args
        # The contents argument should include the article title
        contents_arg = call_kwargs.kwargs.get("contents") or call_kwargs.args[1]
        assert article.title_pl in contents_arg

    @patch("rz_flow.ai.genai.Client")
    async def test_retries_on_per_minute_rate_limit(self, mock_client_cls: MagicMock) -> None:
        """GeminiRateLimitError (per-minute 429) is retried automatically."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        # Build a fake 429 ClientError that looks like a per-minute limit (no PerDay)
        fake_429 = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "details": [{"retryDelay": "10s"}]}},
        )
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=[fake_429, _make_gemini_response(VALID_AI_RESPONSE)]
        )

        ai = GeminiAIFilter(api_key="fake-key")
        decision = await ai.evaluate(_make_article())

        assert decision.is_interesting is True
        # Should have been called twice (first fail → retry → success)
        assert mock_client.aio.models.generate_content.call_count == 2

    @patch("rz_flow.ai.genai.Client")
    async def test_raises_quota_exhausted_for_daily_limit(self, mock_client_cls: MagicMock) -> None:
        """Daily quota exhaustion raises GeminiQuotaExhaustedError — NOT retried."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        fake_daily_429 = genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "details": [
                        {
                            "violations": [
                                {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                            ]
                        }
                    ],
                }
            },
        )
        mock_client.aio.models.generate_content = AsyncMock(side_effect=fake_daily_429)

        ai = GeminiAIFilter(api_key="fake-key")
        with pytest.raises(GeminiQuotaExhaustedError):
            await ai.evaluate(_make_article())

        # Must NOT retry — only one API call attempt
        assert mock_client.aio.models.generate_content.call_count == 1

    @patch("rz_flow.ai.genai.Client")
    async def test_server_error_retried_then_raises_unavailable(
        self, mock_client_cls: MagicMock
    ) -> None:
        """A 5xx that outlives the retries becomes GeminiUnavailableError (Deferred)."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        server_err = genai_errors.ServerError(
            503, {"error": {"code": 503, "message": "Service Unavailable"}}
        )
        mock_client.aio.models.generate_content = AsyncMock(side_effect=server_err)

        ai = GeminiAIFilter(api_key="fake-key")
        with pytest.raises(GeminiUnavailableError) as exc_info:
            await ai.evaluate(_make_article())

        assert isinstance(exc_info.value, DeferralError)
        assert exc_info.value.stop_signal is StopSignal.CONTINUE
        assert mock_client.aio.models.generate_content.call_count == 3

    @patch("rz_flow.ai.genai.Client")
    async def test_raises_after_max_retries_on_rate_limit(self, mock_client_cls: MagicMock) -> None:
        """After 3 per-minute rate limit attempts, GeminiRateLimitError is re-raised."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        fake_429 = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "details": [{"retryDelay": "5s"}]}},
        )
        mock_client.aio.models.generate_content = AsyncMock(side_effect=fake_429)

        ai = GeminiAIFilter(api_key="fake-key")
        with pytest.raises(GeminiRateLimitError):
            await ai.evaluate(_make_article())

        assert mock_client.aio.models.generate_content.call_count == 3

    @patch("rz_flow.ai.genai.Client")
    async def test_reraises_non_rate_limit_client_error(self, mock_client_cls: MagicMock) -> None:
        """4xx errors other than 429 (e.g. 400 invalid request) are re-raised as-is."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        fake_400 = genai_errors.ClientError(
            400, {"error": {"code": 400, "message": "INVALID_ARGUMENT"}}
        )
        mock_client.aio.models.generate_content = AsyncMock(side_effect=fake_400)

        ai = GeminiAIFilter(api_key="fake-key")
        with pytest.raises(genai_errors.ClientError):
            await ai.evaluate(_make_article())

        assert mock_client.aio.models.generate_content.call_count == 1


class TestGeminiHelpers:
    """Unit tests for module-level helper functions (no AI calls needed)."""

    # ── _parse_retry_after ────────────────────────────────────────────────────

    def test_parse_retry_after_extracts_integer_seconds(self) -> None:
        err = genai_errors.ClientError(
            429, {"error": {"code": 429, "details": [{"retryDelay": "27s"}]}}
        )
        assert _parse_retry_after(err) == 27.0

    def test_parse_retry_after_handles_decimal_seconds(self) -> None:
        err = genai_errors.ClientError(
            429, {"error": {"code": 429, "details": [{"retryDelay": "10.5s"}]}}
        )
        assert _parse_retry_after(err) == 10.5

    def test_parse_retry_after_returns_default_when_no_retry_delay(self) -> None:
        """When retryDelay is absent in the details, default 30s is used."""
        err = genai_errors.ClientError(
            429, {"error": {"code": 429, "details": [{"quotaId": "some-quota"}]}}
        )
        assert _parse_retry_after(err) == 30.0

    def test_parse_retry_after_returns_default_on_empty_details(self) -> None:
        err = genai_errors.ClientError(429, {"error": {"code": 429, "details": []}})
        assert _parse_retry_after(err) == 30.0

    # ── _is_daily_quota_exhausted ─────────────────────────────────────────────

    def test_is_daily_quota_exhausted_true_for_per_day_violation(self) -> None:
        err = genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "details": [
                        {
                            "violations": [
                                {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                            ]
                        }
                    ],
                }
            },
        )
        assert _is_daily_quota_exhausted(err) is True

    def test_is_daily_quota_exhausted_false_for_per_minute_limit(self) -> None:
        err = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "details": [{"retryDelay": "10s"}]}},
        )
        assert _is_daily_quota_exhausted(err) is False

    def test_is_daily_quota_exhausted_false_for_empty_violations(self) -> None:
        err = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "details": [{"violations": []}]}},
        )
        assert _is_daily_quota_exhausted(err) is False

    # ── _classify_gemini_error ────────────────────────────────────────────────

    def test_classify_non_client_error_returned_unchanged(self) -> None:
        """Non-ClientError exceptions are returned as-is without classification."""
        original = RuntimeError("network timeout")
        result = _classify_gemini_error(original)
        assert result is original

    def test_classify_429_with_per_day_quota_returns_quota_exhausted(self) -> None:
        err = genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "details": [
                        {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}]}
                    ],
                }
            },
        )
        result = _classify_gemini_error(err)
        assert isinstance(result, GeminiQuotaExhaustedError)

    def test_classify_429_with_retry_delay_returns_rate_limit(self) -> None:
        err = genai_errors.ClientError(
            429, {"error": {"code": 429, "details": [{"retryDelay": "15s"}]}}
        )
        result = _classify_gemini_error(err)
        assert isinstance(result, GeminiRateLimitError)
        assert result.retry_after == 15.0

    def test_classify_non_429_client_error_returned_unchanged(self) -> None:
        err = genai_errors.ClientError(400, {"error": {"code": 400, "message": "bad request"}})
        result = _classify_gemini_error(err)
        assert result is err


class TestGeminiRetryWait:
    """Waiting is tenacity's job now — evaluate() no longer sleeps on its own."""

    @staticmethod
    def _state(exc: Exception | None, attempt: int = 1) -> RetryCallState:
        state = RetryCallState(retry_object=None, fn=None, args=(), kwargs={})
        state.attempt_number = attempt
        outcome: Future = Future()
        if exc is not None:
            outcome.set_exception(exc)
        else:
            outcome.set_result(None)
        state.outcome = outcome
        return state

    def test_honours_gemini_retry_delay(self) -> None:
        wait = _gemini_retry_wait(self._state(GeminiRateLimitError("429", retry_after=45.0)))
        assert wait == 45.0

    def test_caps_absurd_retry_delay(self) -> None:
        wait = _gemini_retry_wait(self._state(GeminiRateLimitError("429", retry_after=9999.0)))
        assert wait <= 60.0

    def test_never_waits_less_than_exponential_floor(self) -> None:
        """A tiny retryDelay must not defeat backoff on repeated failures."""
        wait = _gemini_retry_wait(self._state(GeminiRateLimitError("429", retry_after=0.1)))
        assert wait >= 5.0

    def test_falls_back_to_exponential_for_other_errors(self) -> None:
        wait = _gemini_retry_wait(self._state(RuntimeError("503")))
        assert 0 < wait <= 60.0


class TestTruncationDetection:
    """A response cut off at the token ceiling yields unparseable JSON."""

    def _response(self, finish_reason: object) -> MagicMock:
        candidate = MagicMock()
        candidate.finish_reason = finish_reason
        response = MagicMock()
        response.candidates = [candidate]
        return response

    def test_detects_max_tokens_enum(self) -> None:
        assert _is_truncated(self._response(types.FinishReason.MAX_TOKENS)) is True

    def test_detects_max_tokens_string(self) -> None:
        assert _is_truncated(self._response("MAX_TOKENS")) is True

    def test_normal_stop_is_not_truncated(self) -> None:
        assert _is_truncated(self._response(types.FinishReason.STOP)) is False

    def test_missing_candidates_is_not_truncated(self) -> None:
        response = MagicMock()
        response.candidates = None
        assert _is_truncated(response) is False

    @patch("rz_flow.ai.genai.Client")
    async def test_evaluate_raises_incomplete_on_truncation(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        truncated = self._response(types.FinishReason.MAX_TOKENS)
        truncated.text = '{"is_interesting": true, "ua_ti'
        mock_client.aio.models.generate_content = AsyncMock(return_value=truncated)

        ai = GeminiAIFilter(api_key="fake-key")
        with pytest.raises(GeminiResponseIncompleteError):
            await ai.evaluate(_make_article())

    @patch("rz_flow.ai.genai.Client")
    async def test_truncation_is_not_retried(self, mock_client_cls: MagicMock) -> None:
        """Retrying the same prompt would truncate again — the next run is the fix."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        truncated = self._response("MAX_TOKENS")
        truncated.text = "{"
        mock_client.aio.models.generate_content = AsyncMock(return_value=truncated)

        ai = GeminiAIFilter(api_key="fake-key")
        with pytest.raises(GeminiResponseIncompleteError):
            await ai.evaluate(_make_article())

        assert mock_client.aio.models.generate_content.call_count == 1


class TestPromptThreshold:
    """The publish threshold lives in Settings — the prompt must not hardcode its own."""

    def test_prompt_uses_configured_threshold(self) -> None:
        assert "score 8–10" in _build_system_prompt(8.0)
        assert "score 7–10" not in _build_system_prompt(8.0)

    def test_prompt_renders_whole_numbers_without_decimal(self) -> None:
        assert "score 7–10" in _build_system_prompt(7.0)

    def test_prompt_keeps_fractional_thresholds(self) -> None:
        assert "score 7.5–10" in _build_system_prompt(7.5)

    def test_schema_description_matches_threshold(self) -> None:
        schema = _build_response_schema(8.0)
        properties = schema["properties"]
        assert isinstance(properties, dict)
        assert "score >= 8" in properties["is_interesting"]["description"]

    @patch("rz_flow.ai.genai.Client")
    async def test_filter_sends_configured_threshold_to_gemini(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )

        ai = GeminiAIFilter(api_key="fake-key", min_score=9.0)
        await ai.evaluate(_make_article())

        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert "score 9–10" in config.system_instruction


class TestEventDates:
    """Event dates come from the same answer that scores the Article (ADR 0002)."""

    def test_schema_has_nullable_event_dates_that_are_not_required(self) -> None:
        schema = _build_response_schema(7.0)
        properties = schema["properties"]
        assert isinstance(properties, dict)
        for name in ("event_start", "event_end"):
            assert properties[name]["type"] == "string"
            assert properties[name]["nullable"] is True
            assert "YYYY-MM-DD" in properties[name]["description"]
        required = schema["required"]
        assert isinstance(required, list)
        assert "event_start" not in required
        assert "event_end" not in required

    @patch("rz_flow.ai.genai.Client")
    async def test_prompt_carries_the_run_date_in_warsaw_with_its_weekday(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )
        # 23:30 UTC on Thursday is already Friday in Warsaw (CET, UTC+1)
        ai = GeminiAIFilter(
            api_key="fake-key", now=lambda: datetime(2026, 10, 29, 23, 30, tzinfo=UTC)
        )

        await ai.evaluate(_make_article())

        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        assert "2026-10-30 (пʼятниця)" in contents
        assert mock_client.aio.models.generate_content.call_count == 1

    @patch("rz_flow.ai.genai.Client")
    async def test_given_run_date_replaces_the_clock(self, mock_client_cls: MagicMock) -> None:
        """An eval case is judged as of the day it was first judged, not today."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )
        ai = GeminiAIFilter(
            api_key="fake-key", now=lambda: datetime(2026, 12, 13, 10, 0, tzinfo=UTC)
        )

        await ai.evaluate(_make_article(), now=datetime(2026, 11, 4, 9, 0, tzinfo=UTC))

        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        assert "2026-11-04 (середа)" in contents
        assert "2026-12-13" not in contents

    @patch("rz_flow.ai.genai.Client")
    async def test_full_text_that_opens_with_the_lead_takes_its_place(
        self, mock_client_cls: MagicMock
    ) -> None:
        """The listed lead is usually the start of the full text: it is sent once."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )
        article = _make_article()
        body = f"{article.summary_pl} Dalszy ciąg.\n\nDrugi akapit."

        await GeminiAIFilter(api_key="fake-key").evaluate(article, body_pl=body)

        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        assert f"Повний текст (польською):\n{body}" in contents
        assert contents.count(article.summary_pl) == 1
        assert "Лід-абзац" not in contents

    @patch("rz_flow.ai.genai.Client")
    async def test_a_lead_the_full_text_lacks_is_kept_before_it(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )
        article = _make_article()

        await GeminiAIFilter(api_key="fake-key").evaluate(article, body_pl="Pierwszy akapit.")

        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        lead_line = f"Лід-абзац (польською): {article.summary_pl}"
        assert contents.index(lead_line) < contents.index("Повний текст (польською):")

    @patch("rz_flow.ai.genai.Client")
    async def test_long_body_is_cut_to_8000_characters(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )

        await GeminiAIFilter(api_key="fake-key").evaluate(
            _make_article(), body_pl="a" * 8000 + "KONIEC"
        )

        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        assert "a" * 8000 in contents
        assert "KONIEC" not in contents

    @patch("rz_flow.ai.genai.Client")
    async def test_full_text_asks_for_a_summary_that_replaces_the_article(
        self, mock_client_cls: MagicMock
    ) -> None:
        generate = AsyncMock(
            return_value=_make_gemini_response(
                {**VALID_AI_RESPONSE, "ua_summary": "Вступ.\n- Квиток 20 zł\n* Початок о 18:00"}
            )
        )
        mock_client_cls.return_value.aio.models.generate_content = generate
        ai = GeminiAIFilter(api_key="fake-key")

        decision = await ai.evaluate(_make_article(), body_pl="Pełny tekst.")
        await ai.evaluate(_make_article())

        assert decision.ua_summary == "Вступ.\n\n• Квиток 20 zł\n• Початок о 18:00"
        full, lead = (call.kwargs["config"] for call in generate.call_args_list)
        assert _FULL_TEXT_SUMMARY_PROMPT in full.system_instruction
        assert _FULL_TEXT_SUMMARY_PROMPT not in lead.system_instruction
        assert full.max_output_tokens > lead.max_output_tokens

    @patch("rz_flow.ai.genai.Client")
    async def test_without_body_the_prompt_has_no_body_section(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )

        await GeminiAIFilter(api_key="fake-key").evaluate(_make_article())

        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        assert "Повний текст" not in contents

    @patch("rz_flow.ai.genai.Client")
    @pytest.mark.parametrize(
        ("start", "end", "expected"),
        [
            ("2026-10-31", None, (date(2026, 10, 31), None)),
            ("2026-10-24", "2026-10-26", (date(2026, 10, 24), date(2026, 10, 26))),
            # A single day sent as a range is still a single day
            ("2026-10-31", "2026-10-31", (date(2026, 10, 31), None)),
            (None, None, (None, None)),
            ("sobota", None, (None, None)),
            ("2026-02-30", None, (None, None)),
            ("2026-10-31", "wkrótce", (None, None)),
            ("2026-10-26", "2026-10-24", (None, None)),
            # An end without a start is no date rather than a guessed one
            (None, "2026-10-26", (None, None)),
        ],
        ids=[
            "single-day",
            "range",
            "start-equals-end",
            "no-date",
            "unparseable-start",
            "impossible-start",
            "unparseable-end",
            "end-before-start",
            "end-without-start",
        ],
    )
    async def test_event_dates_parse_or_become_no_date(
        self,
        mock_client_cls: MagicMock,
        start: str | None,
        end: str | None,
        expected: tuple[date | None, date | None],
    ) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        payload = {**VALID_AI_RESPONSE, "event_start": start, "event_end": end}
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(payload)
        )

        decision = await GeminiAIFilter(api_key="fake-key").evaluate(_make_article())

        assert (decision.event_start, decision.event_end) == expected
        assert decision.is_interesting is True

    @patch("rz_flow.ai.genai.Client")
    async def test_dates_on_a_non_event_are_dropped(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        payload = {
            **VALID_AI_RESPONSE,
            "is_event": False,
            "event_start": "2026-10-31",
            "event_end": "2026-11-02",
        }
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(payload)
        )

        decision = await GeminiAIFilter(api_key="fake-key").evaluate(_make_article())

        assert (decision.event_start, decision.event_end) == (None, None)

    @patch("rz_flow.ai.genai.Client")
    async def test_answer_without_the_date_fields_still_parses(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(VALID_AI_RESPONSE)
        )

        decision = await GeminiAIFilter(api_key="fake-key").evaluate(_make_article())

        assert (decision.event_start, decision.event_end) == (None, None)


def _calendar_entry(
    entry_id: int, title: str, start: date, end: date | None = None
) -> CalendarEntry:
    return CalendarEntry(
        id=entry_id,
        url=f"https://erzeszow.pl/41-miasto-rzeszow/6241-kalendarz-imprez/{entry_id}-e.html",
        title_pl=title,
        start=start,
        end=end,
    )


def _news_event(event_id: str, ua_title: str, start: date, end: date | None = None) -> DatedEvent:
    return DatedEvent(
        id=event_id,
        url=f"https://rzeszow24.info/imprezy/{event_id}",
        title_pl="Wydarzenie",
        ua_title=ua_title,
        event_start=start,
        event_end=end,
        tg_events_message_id=10,
    )


_ENTRIES = [
    _calendar_entry(101, "Koncert jesienny w Filharmonii", date(2026, 10, 31)),
    _calendar_entry(102, "Spotkanie klubu seniora", date(2026, 10, 30)),
    _calendar_entry(103, "Festiwal Światła", date(2026, 10, 30), date(2026, 11, 1)),
]
_NEWS = [_news_event("rz24/abc", "Фестиваль світла", date(2026, 10, 30), date(2026, 11, 1))]


class TestJudgeCalendar:
    """The Digest's one request: every Calendar entry translated, filtered, matched."""

    def _client(self, mock_client_cls: MagicMock, payload: dict[str, object]) -> MagicMock:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=_make_gemini_response(payload)
        )
        return mock_client

    @patch("rz_flow.ai.genai.Client")
    async def test_one_request_with_every_entry_and_news_event_returns_a_verdict_each(
        self, mock_client_cls: MagicMock
    ) -> None:
        mock_client = self._client(
            mock_client_cls,
            {
                "entries": [
                    {"id": 1, "ua_title": "Осінній концерт", "is_interesting": True},
                    {"id": 2, "ua_title": "Зустріч клубу", "is_interesting": False},
                    {"id": 3, "ua_title": "Фестиваль", "is_interesting": True, "same_as": "n1"},
                ]
            },
        )

        verdicts = await GeminiAIFilter(api_key="fake-key").judge_calendar(_ENTRIES, _NEWS)

        assert verdicts == [
            CalendarVerdict(id=101, ua_title="Осінній концерт", is_interesting=True),
            CalendarVerdict(id=102, ua_title="Зустріч клубу", is_interesting=False),
            CalendarVerdict(id=103, ua_title="Фестиваль", is_interesting=True, same_as="rz24/abc"),
        ]
        assert mock_client.aio.models.generate_content.call_count == 1
        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        for text in (
            "Koncert jesienny w Filharmonii",
            "2026-10-31",
            "2026-11-01",
            "Фестиваль світла",
        ):
            assert text in contents

    @patch("rz_flow.ai.genai.Client")
    async def test_request_names_entries_by_short_keys_not_by_their_ids(
        self, mock_client_cls: MagicMock
    ) -> None:
        """Gemini once answered 1255 for the entry 151255; short keys leave less to mangle."""
        mock_client = self._client(mock_client_cls, {"entries": []})

        await GeminiAIFilter(api_key="fake-key").judge_calendar(_ENTRIES, _NEWS)

        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        entries_json, news_json = (line for line in contents.splitlines() if line.startswith("["))
        assert [e["id"] for e in json.loads(entries_json)] == [1, 2, 3]
        assert [e["id"] for e in json.loads(news_json)] == ["n1"]
        for real_id in ("101", "102", "103", "rz24/abc"):
            assert real_id not in contents

    @patch("rz_flow.ai.genai.Client")
    async def test_same_as_naming_no_given_news_event_is_none_and_unasked_keys_ignored(
        self, mock_client_cls: MagicMock
    ) -> None:
        self._client(
            mock_client_cls,
            {
                "entries": [
                    {"id": 1, "ua_title": "Концерт", "is_interesting": True, "same_as": "n7"},
                    {"id": 101, "ua_title": "Справжній ID", "is_interesting": True},
                    {"id": 4, "ua_title": "Вигадка", "is_interesting": True, "same_as": None},
                    {"id": 1, "ua_title": "Ще раз", "is_interesting": False, "same_as": None},
                ]
            },
        )

        verdicts = await GeminiAIFilter(api_key="fake-key").judge_calendar(_ENTRIES, _NEWS)

        assert verdicts == [CalendarVerdict(id=101, ua_title="Концерт", is_interesting=True)]

    @patch("rz_flow.ai.genai.Client")
    async def test_per_minute_rate_limit_is_retried(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        fake_429 = genai_errors.ClientError(
            429, {"error": {"code": 429, "details": [{"retryDelay": "10s"}]}}
        )
        answer = {"entries": [{"id": 1, "ua_title": "Концерт", "is_interesting": True}]}
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=[fake_429, _make_gemini_response(answer)]
        )

        verdicts = await GeminiAIFilter(api_key="fake-key").judge_calendar(_ENTRIES, [])

        assert [v.id for v in verdicts] == [101]
        assert mock_client.aio.models.generate_content.call_count == 2

    @patch("rz_flow.ai.genai.Client")
    async def test_daily_quota_raises_without_a_retry(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=genai_errors.ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "details": [{"violations": [{"quotaId": "GenerateRequestsPerDay"}]}],
                    }
                },
            )
        )

        with pytest.raises(GeminiQuotaExhaustedError):
            await GeminiAIFilter(api_key="fake-key").judge_calendar(_ENTRIES, _NEWS)

        assert mock_client.aio.models.generate_content.call_count == 1

    @patch("rz_flow.ai.genai.Client")
    async def test_request_uses_the_calendar_schema(self, mock_client_cls: MagicMock) -> None:
        mock_client = self._client(mock_client_cls, {"entries": []})

        await GeminiAIFilter(api_key="fake-key").judge_calendar(_ENTRIES, _NEWS)

        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.response_mime_type == "application/json"
        item = config.response_schema["properties"]["entries"]["items"]
        assert item["properties"]["id"]["type"] == "integer"
        same_as = item["properties"]["same_as"]
        assert (same_as["type"], same_as["nullable"]) == ("string", True)
        assert set(item["required"]) == {"id", "ua_title", "is_interesting"}


class TestSdkRetries:
    """Every Gemini request costs daily quota (ADR 0002), so only our own tenacity
    retries may repeat one; the SDK must never re-send on its own."""

    async def test_connection_drop_is_not_resent_by_the_sdk(self) -> None:
        # A real client (no network): the aiohttp transport drops the connection,
        # which may happen after Gemini has already counted the request.
        ai = GeminiAIFilter(api_key="fake-key")
        sent = AsyncMock(side_effect=aiohttp.ServerDisconnectedError())

        with (
            patch.object(aiohttp.ClientSession, "request", sent),
            patch("google.genai._api_client.asyncio.sleep", AsyncMock()),
            pytest.raises(aiohttp.ServerDisconnectedError),
        ):
            await ai.evaluate(_make_article())

        assert sent.await_count == 1


class TestTidySummary:
    def test_list_is_set_off_and_bullets_are_uniform(self) -> None:
        raw = "Вступ.\n\n\n•  Один\n\n– Два\n* **Три**"

        assert _tidy_summary(raw) == "Вступ.\n\n• Один\n• Два\n• Три"

    def test_bullet_without_a_space_is_a_bullet_and_an_empty_one_is_dropped(self) -> None:
        assert _tidy_summary("Вступ.\n•Один\n• \n• Два\n•") == "Вступ.\n\n• Один\n• Два"

    def test_minus_at_line_start_is_not_a_bullet(self) -> None:
        assert _tidy_summary("Вночі:\n-5°C") == "Вночі:\n-5°C"

    def test_double_escaped_line_breaks_are_real_ones(self) -> None:
        assert _tidy_summary("Вступ.\\n• Один") == "Вступ.\n\n• Один"

    def test_plain_text_and_ranges_are_left_alone(self) -> None:
        assert _tidy_summary("Рух закрито 5–7 січня.") == "Рух закрито 5–7 січня."

    def test_lines_past_the_limit_are_dropped_whole(self) -> None:
        summary = _tidy_summary("Вступ.\n" + "\n".join("• " + "а" * 400 for _ in range(6)))

        assert len(summary) <= MAX_SUMMARY_CHARS
        assert summary.count("•") == 3
        assert summary.endswith("а" * 400)

    def test_one_endless_line_is_cut(self) -> None:
        summary = _tidy_summary("а" * 5000)

        assert len(summary) == MAX_SUMMARY_CHARS
        assert summary.endswith("…")


class TestMixedScript:
    @patch("rz_flow.ai.genai.Client")
    async def test_twin_letters_are_repaired_without_another_request(
        self, mock_client_cls: MagicMock
    ) -> None:
        generate = AsyncMock(
            return_value=_make_gemini_response(
                {**VALID_AI_RESPONSE, "ua_title": "Театр Мaska", "ua_summary": "Концерт зi сцени."}
            )
        )
        mock_client_cls.return_value.aio.models.generate_content = generate

        decision = await GeminiAIFilter(api_key="fake-key").evaluate(_make_article())

        assert decision.ua_title == "Театр Maska"
        assert decision.ua_summary == "Концерт зі сцени."
        assert generate.await_count == 1

    @patch("rz_flow.ai.genai.Client")
    async def test_repair_takes_the_form_of_the_right_alphabet(
        self, mock_client_cls: MagicMock
    ) -> None:
        def fix(word: str, polish: str, ukrainian: str, name: bool) -> dict[str, object]:
            return {
                "word": word,
                "polish": polish,
                "ukrainian": ukrainian,
                "in_polish_name": name,
            }

        generate = AsyncMock(
            return_value=_make_gemini_response(
                {
                    "fixes": [
                        fix("осiedlu", "osiedlu", "районі", True),
                        fix("przeзначено", "przeznaczono", "призначено", False),
                        fix("Zапис", "Zapis", "Zапис", False),  # still mixed
                        fix("zаписано", "zapisano", "записано 15 млн", False),  # not one word
                        fix("Вступ", "Wstęp", "Кінець", False),  # not asked for
                    ]
                }
            )
        )
        mock_client_cls.return_value.aio.models.generate_content = generate

        fixes = await GeminiAIFilter(api_key="fake-key").repair_words(
            "Текст", ["осiedlu", "przeзначено", "Zапис", "zаписано", "Krakowською"]
        )

        assert fixes == {"осiedlu": "osiedlu", "przeзначено": "призначено"}

    @patch("rz_flow.ai.genai.Client")
    async def test_repair_makes_one_attempt(self, mock_client_cls: MagicMock) -> None:
        generate = AsyncMock(
            side_effect=genai_errors.ServerError(503, {"error": {"message": "busy"}})
        )
        mock_client_cls.return_value.aio.models.generate_content = generate

        with pytest.raises(GeminiUnavailableError):
            await GeminiAIFilter(api_key="fake-key").repair_words("Текст", ["осiedlu"])

        assert generate.await_count == 1

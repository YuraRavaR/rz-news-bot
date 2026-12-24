"""Telegram Bot API publisher.

Uses httpx directly (no python-telegram-bot library) because:
  - The bot only sends messages — no receiving, no polling
  - Fewer dependencies = simpler setup, smaller Docker image
  - Great for learning how Bot API actually works

Handles:
  - HTML parse mode (bold titles, links)
  - one send path (``TelegramPublisher._send_message``) for channel Posts, admin
    alerts and run reports; alerts and run reports log its failures and never raise
  - Channel Post failures, sorted by one question: could the Post already be in
    the channel? Only failures where it could not are retried:
      - 429: wait once for Telegram's retry_after (≤ 60 s), retry once
      - connection could not be set up: a few retries with exponential backoff
      - timeout after sending, or 5xx: delivery unknown, never retried
      - any other 4xx, or a 2xx without ``ok: true``: rejected, never retried
        (the Article becomes an Error)
"""

import asyncio
import re
from collections import defaultdict
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx
import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from rz_flow.errors import DeferralError
from rz_flow.models import AIDecision, Article, PublishResult, StopSignal

if TYPE_CHECKING:
    from rz_flow.pipeline import ArticleRunEntry, PipelineStats

logger = structlog.get_logger(__name__)

# Telegram Bot API base URL
_TG_API_BASE = "https://api.telegram.org/bot{token}"

# Maximum message length Telegram allows (HTML entities count toward it)
_MAX_MESSAGE_LEN = 4096

# Per-field cap for AI snippets in the admin HTML report (many articles × long text)
_MAX_ADMIN_AI_SNIPPET = 420

# Failures after the request may have reached Telegram: the Post may be in the channel.
_DELIVERY_UNKNOWN_ERRORS = (
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.ProtocolError,
)


# Failures before the request was sent: the Post definitely did not go out.
_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

# A 429 asking for a longer wait than this Defers the Article instead of waiting.
_MAX_RATE_LIMIT_WAIT_S = 60.0
_DEFAULT_RATE_LIMIT_WAIT_S = 5.0

# The 429 wait, as a module attribute so tests can patch it without patching every
# asyncio.sleep in the process.
_sleep = asyncio.sleep


class TelegramRateLimitedError(DeferralError):
    """429 that asks for more than ``_MAX_RATE_LIMIT_WAIT_S``, or a second 429 in a row."""

    report_icon = "⏸"
    stop_signal = StopSignal.TELEGRAM_RATE_LIMITED

    def __init__(self, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after

    @property
    def report_message(self) -> str:
        return f"Telegram rate limit (retry_after={self.retry_after:g}s) — will retry next run"


class TelegramUnreachableError(DeferralError):
    """The connection to Telegram could not be set up, so nothing was sent."""

    report_icon = "📡"
    stop_signal = StopSignal.PUBLISHING_BLOCKED

    @property
    def report_message(self) -> str:
        return f"Telegram unreachable ({self}) — will retry next run"


def _retry_after_seconds(response: httpx.Response) -> float:
    """Telegram's requested wait: JSON ``parameters.retry_after``, then the header."""
    try:
        value = response.json().get("parameters", {}).get("retry_after")
        if value is not None:
            return float(value)
    except (ValueError, AttributeError):
        pass
    try:
        return float(response.headers["Retry-After"])
    except (KeyError, ValueError):
        return _DEFAULT_RATE_LIMIT_WAIT_S


class TelegramRejectedError(Exception):
    """Telegram refused the Post as invalid (a 4xx other than 429).

    Retrying cannot help, so it is raised at once and the Article becomes an Error.
    Also raised for a 2xx without ``ok: true``, which does not prove that nothing
    was sent; ``status_code`` tells the two apart.
    """

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class TelegramDeliveryUnknownError(Exception):
    """The Post may or may not be in the channel (timeout after sending, or a 5xx).

    Never retried: a second send could produce a Duplicate. The Article stays
    Publishing and a later Run turns it Unconfirmed.
    """


def _admin_snippet(text: str, max_len: int = _MAX_ADMIN_AI_SNIPPET) -> str:
    """Single-line-ish snippet for Telegram HTML (avoids huge admin messages)."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1] + "…"


# Template for a channel post — {hashtag} is empty string when category is "inne"
_POST_TEMPLATE = """\
<b>{title}</b>{event_date}

{summary}

<a href="{url}">Деталі на {domain}</a>{hashtag}"""

# Maps CategoryTag values → Ukrainian hashtags shown at the end of a post.
# "inne" maps to empty string so no hashtag line is appended for uncategorised content.
_CATEGORY_HASHTAGS: dict[str, str] = {
    "koncert": "#концерт",
    "festyn": "#фестиваль",
    "sport": "#спорт",
    "komunikacja": "#транспорт",
    "inne": "",
}


# Prepended to every channel post when running with --staging (HTML, Telegram-safe)
_STAGING_POST_BANNER = (
    "<b>🧪 STAGING</b>\n<i>Чернетковий канал — це не продакшен-публікація.</i>\n\n"
)


def format_event_date(start: date, end: date | None) -> str:
    """Event date as readers see it: 31.10, 24–26.10, 30.10–2.11."""
    if end is None or end == start:
        return f"{start.day}.{start.month:02d}"
    if (start.year, start.month) == (end.year, end.month):
        return f"{start.day}–{end.day}.{end.month:02d}"
    return f"{start.day}.{start.month:02d}–{end.day}.{end.month:02d}"


def _build_message(
    article: Article,
    decision: AIDecision,
    *,
    staging: bool = False,
    show_event_date: bool = False,
) -> str:
    """Render the Telegram HTML message from article + AI decision.

    ``show_event_date`` adds the Event date line under the title when the date is
    known; only Events channel Posts carry it.
    """
    # HTML-escape any stray < > & " in user content (titles from the site)
    title = _html_escape(decision.ua_title)
    summary = _html_escape(decision.ua_summary)
    # Escaped too: a raw & or " in the URL breaks the href attribute
    url = _html_escape(article.url)
    domain = _html_escape(urlparse(article.url).netloc)  # e.g. "rzeszow24.info"

    raw_hashtag = _CATEGORY_HASHTAGS.get(decision.category_tag.value, "")
    hashtag = f"\n\n{raw_hashtag}" if raw_hashtag else ""

    event_date = ""
    if show_event_date and decision.event_start is not None:
        event_date = f"\n📅 {format_event_date(decision.event_start, decision.event_end)}"

    text = _POST_TEMPLATE.format(
        title=title,
        event_date=event_date,
        summary=summary,
        url=url,
        domain=domain,
        hashtag=hashtag,
    )

    if staging:
        text = _STAGING_POST_BANNER + text

    # Fit Telegram limit without breaking HTML (body can be long)
    if len(text) > _MAX_MESSAGE_LEN:
        text = _truncate_telegram_html(text)

    return text


def _html_escape(text: str) -> str:
    """Minimal HTML escaping for Telegram HTML parse mode, safe inside attributes."""
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _truncate_telegram_html(text: str, max_len: int = _MAX_MESSAGE_LEN - 8) -> str:
    """Fit HTML into Telegram's length limit without splitting tags mid-string.

    A naive slice after ``join()`` can break inside ``<blockquote>``, ``<a>``,
    etc., which yields ``400 Bad Request: can't parse entities: Unclosed end tag``.
    """
    if len(text) <= max_len:
        return text

    notice = "\n\n<i>… trimmed (Telegram length limit).</i>"

    def _build(cut: int) -> str:
        chunk = text[: max(0, min(cut, len(text)))]
        chunk = re.sub(r"<[^>\n]*$", "", chunk)

        def _missing_closes(open_re: str, close_lit: str) -> int:
            o = len(re.findall(open_re, chunk, flags=re.I))
            cl = len(re.findall(re.escape(close_lit), chunk, flags=re.I))
            return max(0, o - cl)

        tail = ""
        for _ in range(_missing_closes(r"<blockquote\b", "</blockquote>")):
            tail += "</blockquote>"
        for _ in range(_missing_closes(r"<b\b", "</b>")):
            tail += "</b>"
        for _ in range(_missing_closes(r"<i\b", "</i>")):
            tail += "</i>"
        for _ in range(_missing_closes(r"<a\s", "</a>")):
            tail += "</a>"
        return chunk + tail + notice

    lo, hi = 1, len(text)
    best = _build(1)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _build(mid)
        if len(candidate) <= max_len:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def format_run_report_clock(now_utc: datetime, display_timezone: str | None) -> str:
    """Wall clock for the admin run-report header (UTC or a configured IANA zone)."""
    if not display_timezone:
        return f"{now_utc.strftime('%d.%m %H:%M')} UTC"
    local = now_utc.astimezone(ZoneInfo(display_timezone))
    abbr = local.tzname()
    if not abbr:
        abbr = local.strftime("%z")
    return f"{local.strftime('%d.%m %H:%M')} {abbr}"


def _format_run_report_elapsed(seconds: int) -> str:
    """Human-readable duration for the admin run report (e.g. 2m 18s, 45s)."""
    s = max(0, int(seconds))
    if s < 60:
        return f"{s}s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m}m {sec}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m {sec}s"


def _article_run_report_lines(entry: "ArticleRunEntry") -> list[str]:
    """HTML lines for one article row in the admin run report (Telegram HTML)."""
    if entry.report_icon:
        icon = entry.report_icon
    else:
        decision_icons = {
            "posted": "✅",
            "skipped": "⏭",
            "error": "❌",
            "deferred": "🔄",
            "publishing": "❔",
            "repeat": "🔁",
        }
        icon = decision_icons.get(entry.decision.value, "❓")
        if entry.decision.value == "posted" and entry.posted_to_events:
            icon = "✅📅"
        elif entry.decision.value == "posted" and entry.events_error:
            icon = "✅⚠️"
    score_str = f"{entry.score:.1f}" if entry.score is not None else "-"
    title_plain = entry.ua_title or entry.title_pl
    title_esc = _html_escape(title_plain)
    url = (entry.article_url or "").strip()
    if url:
        href = _html_escape(url)
        head = f'  {icon} {score_str} · <a href="{href}">{title_esc}</a>'
    else:
        head = f"  {icon} {score_str} · {title_esc}"
    if entry.error_msg:
        err = _html_escape(entry.error_msg)
        head += f" (<i>{err}</i>)"
    if entry.original is not None:
        # Always next to its original, so the admin can spot a wrong match
        original_href = _html_escape(entry.original.url)
        original_title = _html_escape(entry.original.title_pl)
        head += f' (повтор: <a href="{original_href}">{original_title}</a>)'
    if entry.near_match is not None:
        near_href = _html_escape(entry.near_match.original.url)
        near_title = _html_escape(entry.near_match.original.title_pl)
        head += (
            f' (схожа: <a href="{near_href}">{near_title}</a>, {entry.near_match.similarity:.2f})'
        )
    out: list[str] = [head]
    detail_lines: list[str] = []
    if entry.decision.value == "posted":
        channel_label = "новини + події" if entry.posted_to_events else "новини"
        detail_lines.append(f"<b>Канал</b>: {channel_label}")
        if entry.events_error:
            events_err = _html_escape(_admin_snippet(entry.events_error))
            detail_lines.append(f"<b>Канал подій</b>: не вдалося ({events_err})")
    if entry.body_failure:
        detail_lines.append(
            f"<b>Повний текст</b>: не прочитано ({_html_escape(entry.body_failure)}), "
            "оцінено за заголовком і лідом"
        )
    if entry.broken_words:
        detail_lines.append(
            f"<b>Мішані літери в пості</b>: {_html_escape(', '.join(entry.broken_words))}"
        )
    if entry.ai_reason:
        detail_lines.append(f"<b>AI</b>: {_html_escape(_admin_snippet(entry.ai_reason))}")
    if entry.ai_ua_summary:
        detail_lines.append(
            f"<b>UA summary</b>: {_html_escape(_admin_snippet(entry.ai_ua_summary))}"
        )
    if detail_lines:
        inner = "Details\n" + "\n".join(detail_lines)
        out.append(f"<blockquote expandable>\n{inner}\n</blockquote>")
    return out


def _collect_run_report_segments(
    stats: "PipelineStats",
    dry_run: bool,
    report_display_timezone: str | None,
    staging: bool,
) -> list[str]:
    """Return report body as segments.

    Joining them with ``\\n`` yields the full report; packing them for Telegram's
    length limit is a separate step.
    """
    from rz_flow.pipeline import ArticleRunEntry

    now_line = format_run_report_clock(datetime.now(UTC), report_display_timezone)
    mode_parts: list[str] = []
    if dry_run:
        mode_parts.append("DRY RUN")
    if staging:
        mode_parts.append("STAGING")
    mode = f" [{' '.join(mode_parts)}]" if mode_parts else ""
    flags = ""
    if stats.quota_exhausted:
        flags += " ⚠️ QUOTA"
    if stats.post_cap_reached:
        flags += " 🔒 CAP"
    if stats.stop_signal.value == "publishing_blocked":
        flags += " ⛔ PUBLISHING BLOCKED"
    if stats.stop_signal.value == "telegram_rate_limited":
        flags += " ⏸ TELEGRAM 429"

    head_lines: list[str] = [f"<b>📊 Rz-Flow{mode}{flags}</b> - {now_line}"]

    elapsed_fmt = _format_run_report_elapsed(stats.elapsed_s)
    model_raw = (stats.report_gemini_model or "").strip()
    meta_inner: list[str] = [f"⏱\ufe0f {elapsed_fmt}"]
    if model_raw:
        model_esc = _html_escape(model_raw)
        min_esc = _html_escape(f"{stats.report_ai_min_score:.1f}")
        meta_inner.append(model_esc)
        meta_inner.append(f"min score {min_esc}")
    meta_inner.append(
        f"{stats.total_scraped} scraped -> {stats.new_articles} new -> "
        f"posted {stats.posted} · skipped {stats.skipped} · "
        + (f"repeats {stats.repeats} · " if stats.repeats else "")
        + f"errors {stats.errors}"
        + (f" · deferred {stats.deferred}" if stats.deferred else "")
    )
    if stats.events_posted:
        meta_inner.append(
            f"📅 events {stats.events_posted} · without date {stats.events_without_date}"
        )
    rq_n = len(stats.remaining_queued)
    if rq_n:
        meta_inner.append(f"not evaluated this run: {rq_n}")
    head_lines.append("<blockquote>" + "\n".join(meta_inner) + "</blockquote>")

    all_source_names = sorted(set(stats.source_scraped) | set(stats.source_new))
    if all_source_names:
        head_lines.append("<b>Sources</b>")
        for name in all_source_names:
            scraped = stats.source_scraped.get(name, 0)
            new = stats.source_new.get(name, 0)
            tail = f": {new} new of {scraped}"
            window = stats.source_window_full.get(name)
            if window is not None and scraped >= window:
                tail += (
                    f" ⚠️ вікно max_articles={window} заповнене лише новими статтями: "
                    "старіші могли не потрапити, варто його збільшити"
                )
            elif window is not None:
                tail += (
                    " ⚠️ уся сторінка-список нова, жодної вже баченої статті: "
                    "старіші могли не потрапити, потрібна друга сторінка"
                )
            url = stats.source_urls.get(name, "").strip()
            if url:
                safe_href = _html_escape(url)
                safe_label = _html_escape(name)
                head_lines.append(f'  <a href="{safe_href}">{safe_label}</a>{tail}')
            else:
                head_lines.append(f"  {_html_escape(name)}{tail}")

    segments: list[str] = ["\n".join(head_lines)]

    log = stats.article_log
    if not log:
        segments.append(f"<i>No new articles</i> (scraped={stats.total_scraped})")
    else:
        by_source: dict[str, list[ArticleRunEntry]] = defaultdict(list)
        for entry in log:
            src_key = entry.source_name.strip() if entry.source_name.strip() else "-"
            by_source[src_key].append(entry)

        ordered_sources: list[str] = []
        for n in all_source_names:
            if n in by_source and n not in ordered_sources:
                ordered_sources.append(n)
        for n in sorted(by_source.keys()):
            if n not in ordered_sources:
                ordered_sources.append(n)

        segments.append("<b>Articles</b>")
        for src in ordered_sources:
            entries = by_source.get(src, [])
            if not entries:
                continue
            # One Telegram segment per article so packing never splits mid-<blockquote>.
            for entry in entries:
                body = "\n".join(_article_run_report_lines(entry))
                segments.append(f"<b>{_html_escape(src)}</b>\n{body}")

    if stats.remaining_queued:
        reason = (stats.remaining_stop_reason or "").strip()
        if reason == "post_cap":
            intro = (
                "Post limit reached for this run; below are articles Gemini has not "
                "evaluated in this run."
            )
        elif reason == "quota":
            intro = (
                "Gemini quota exhausted; below are the next articles in the list that did not "
                "start in this run (they will be retried on the next run)."
            )
        elif reason == "telegram_rate_limited":
            intro = (
                "Telegram rate limit; below are articles not reached in this run (they will "
                "be retried on the next run)."
            )
        elif reason == "publishing_blocked":
            intro = (
                "Publishing stopped (Telegram unreachable or delivery uncertain, or storage "
                "unavailable); below are articles not reached in this run (they will be "
                "retried on the next run)."
            )
        else:
            intro = "Not processed in this run:"
        segments.append("<b>Pending evaluation</b>")
        segments.append(f"<i>{_html_escape(intro)}</i>")
        for b in stats.remaining_queued:
            title_esc = _html_escape(b.title_pl)
            url = (b.url or "").strip()
            src_bit = f"{_html_escape(b.source_name.strip())} · " if b.source_name.strip() else ""
            if url:
                href = _html_escape(url)
                segments.append(f'  ⏳ {src_bit}<a href="{href}">{title_esc}</a>')
            else:
                segments.append(f"  ⏳ {src_bit}{title_esc}")

    summary_bits = [
        f"posted={stats.posted}",
        f"skipped={stats.skipped}",
        *([f"repeats={stats.repeats}"] if stats.repeats else []),
        f"errors={stats.errors}",
    ]
    if stats.deferred:
        summary_bits.append(f"deferred={stats.deferred}")
    n_queued = len(stats.remaining_queued)
    if n_queued:
        summary_bits.append(f"not_evaluated_this_run={n_queued}")
    segments.append("<b>Summary</b> · " + " · ".join(summary_bits))
    return segments


def _pack_run_report_segments_for_telegram(
    segments: list[str],
    max_len: int = 4000,
) -> list[str]:
    """Split segments into 1+ HTML messages under Telegram's length limit (atomic segments)."""
    safe = [
        s if len(s) <= max_len else _truncate_telegram_html(s, max_len=max_len) for s in segments
    ]
    chunks: list[str] = []
    buf: list[str] = []
    bl = 0
    part = 1

    def _emit_buf() -> None:
        nonlocal buf, bl
        if not buf:
            return
        raw = "\n".join(buf)
        if len(raw) > max_len:
            raw = _truncate_telegram_html(raw, max_len=max_len)
        chunks.append(raw)
        buf = []
        bl = 0

    for seg in safe:
        sep = 1 if buf else 0
        if buf and bl + sep + len(seg) > max_len:
            _emit_buf()
            part += 1
            hdr = f"<b>Rz-Flow</b> <i>(Part {part})</i>\n"
            room = max(120, max_len - len(hdr))
            body = seg if len(seg) <= room else _truncate_telegram_html(seg, max_len=room)
            buf = [hdr + body]
            bl = len(buf[0])
        else:
            if buf:
                bl += sep
            buf.append(seg)
            bl += len(seg)
    _emit_buf()
    return chunks


def _build_run_report(
    stats: "PipelineStats",
    dry_run: bool,
    report_display_timezone: str | None = None,
    staging: bool = False,
) -> str:
    """Format the full admin run report (single string; tests / previews)."""
    segments = _collect_run_report_segments(stats, dry_run, report_display_timezone, staging)
    return "\n".join(segments)


def _tg_description(response: httpx.Response) -> str:
    """Telegram's error description; gateways in front of it may answer with HTML."""
    try:
        description = response.json().get("description")
    except (ValueError, AttributeError):
        description = None
    return str(description) if description else response.text[:200]


class TelegramPublisher:
    """Publishes messages to a Telegram channel via Bot API."""

    def __init__(
        self,
        bot_token: str,
        channel_id: str,
        admin_chat_id: str | None = None,
        report_display_timezone: str | None = None,
        mark_channel_posts_staging: bool = False,
        show_event_date: bool = False,
    ) -> None:
        self._base_url = _TG_API_BASE.format(token=bot_token)
        # Set for the Events channel: its Posts carry the Event date line
        self._show_event_date = show_event_date
        self._channel_id = channel_id
        # Alerts go to admin_chat_id when set, otherwise fall back to the public channel.
        self._admin_chat_configured = bool((admin_chat_id or "").strip())
        self._alert_chat_id = admin_chat_id or channel_id
        self._report_display_timezone = report_display_timezone
        self._mark_channel_posts_staging = mark_channel_posts_staging

    async def publish(self, article: Article, decision: AIDecision) -> PublishResult:
        """Send a message to the Telegram channel, retrying only what cannot duplicate.

        Returns PublishResult with the message_id assigned by Telegram.

        Raises:
            TelegramRateLimitedError: a 429 asking for more than 60 s, or a second 429
                after waiting once (Deferred).
            TelegramUnreachableError: no connection after a few attempts (Deferred).
            TelegramDeliveryUnknownError: the Post may have gone out; never retried.
            TelegramRejectedError: any other 4xx, or a 2xx without ``ok: true``;
                never retried.
        """
        try:
            return await self._publish_reaching_telegram(article, decision)
        except TelegramRateLimitedError as exc:
            if exc.retry_after > _MAX_RATE_LIMIT_WAIT_S:
                raise
            # Wait exactly once, as Telegram asked, with no backoff stacked on top.
            logger.warning("rate_limited", retry_after=exc.retry_after)
            await _sleep(exc.retry_after)
            return await self._publish_reaching_telegram(article, decision)

    @retry(
        retry=retry_if_exception_type(TelegramUnreachableError),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _publish_reaching_telegram(
        self, article: Article, decision: AIDecision
    ) -> PublishResult:
        """``publish_once``, retried while the connection cannot be set up."""
        return await self.publish_once(article, decision)

    async def publish_once(self, article: Article, decision: AIDecision) -> PublishResult:
        """Send a message to the Telegram channel with a single attempt.

        Used directly for the events channel, whose Post is never retried.
        Raises TelegramRateLimitedError on a 429, TelegramUnreachableError when no
        request was sent, TelegramDeliveryUnknownError when the Post may have gone
        out, and TelegramRejectedError on any other 4xx or a 2xx without ``ok: true``.
        """
        text = _build_message(
            article,
            decision,
            staging=self._mark_channel_posts_staging,
            show_event_date=self._show_event_date,
        )

        async with httpx.AsyncClient(timeout=20.0) as client:
            message_id = await self._send_message(
                client,
                {
                    "chat_id": self._channel_id,
                    "text": text,
                    "parse_mode": "HTML",
                    # The Post shows the Article's card, even if the text ever
                    # gains another link
                    "link_preview_options": {"is_disabled": False, "url": article.url},
                },
                chat_id=self._channel_id,
            )

        return PublishResult(
            article_id=article.id,
            message_id=message_id,
            chat_id=self._channel_id,
        )

    async def send_digest(self, text: str) -> int:
        """Send a ready Digest (HTML) to the channel with a single attempt.

        Returns the message ID. Raises what ``_send_message`` raises; the caller
        decides from it whether the Digest may have gone out.
        """
        async with httpx.AsyncClient(timeout=20.0) as client:
            return await self._send_message(
                client,
                {
                    "chat_id": self._channel_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "link_preview_options": {"is_disabled": True},
                },
                chat_id=self._channel_id,
            )

    async def _send_message(
        self, client: httpx.AsyncClient, payload: dict[str, Any], **log_context: str
    ) -> int:
        """Post ``payload`` to ``sendMessage`` and return the new message's ID.

        The only place a message reaches Telegram: channel Posts, alerts and run
        reports all go through it. ``log_context`` is added to every failure log line.

        Raises:
            TelegramUnreachableError: the connection could not be set up; nothing was sent.
            TelegramDeliveryUnknownError: the message may have gone out (timeout after
                sending, or a 5xx).
            TelegramRateLimitedError: a 429; nothing was sent.
            TelegramRejectedError: any other 4xx, or a 2xx without ``ok: true``.
        """
        try:
            response = await client.post(f"{self._base_url}/sendMessage", json=payload)
        except _CONNECT_ERRORS as exc:
            logger.warning(
                "telegram_unreachable",
                error_type=type(exc).__name__,
                error=str(exc),
                **log_context,
            )
            raise TelegramUnreachableError(f"{type(exc).__name__}: {exc}") from exc
        except _DELIVERY_UNKNOWN_ERRORS as exc:
            logger.error(
                "telegram_delivery_unknown",
                error_type=type(exc).__name__,
                error=str(exc),
                **log_context,
            )
            raise TelegramDeliveryUnknownError(f"{type(exc).__name__}: {exc}") from exc

        # Rate limited: nothing was sent; the caller decides whether to wait
        if response.status_code == 429:
            retry_after = _retry_after_seconds(response)
            logger.warning(
                "telegram_rate_limited",
                retry_after=retry_after,
                tg_description=_tg_description(response),
                **log_context,
            )
            raise TelegramRateLimitedError(
                f"Telegram 429, retry_after={retry_after:g}s", retry_after=retry_after
            )

        try:
            data = response.json()
        except ValueError:
            data = None
        # A 2xx whose body is not ``ok: true`` (or not JSON) stays an Error, as it
        # always was; only a timeout or a 5xx makes delivery unknown.
        if not response.is_success or not isinstance(data, dict) or not data.get("ok"):
            # Log Telegram's actual error description before raising
            tg_error = _tg_description(response)
            logger.error(
                "telegram_api_error",
                status_code=response.status_code,
                tg_description=tg_error,
                **log_context,
            )
            status = f"HTTP {response.status_code}" + (" ok=false" if response.is_success else "")
            if response.is_server_error:
                raise TelegramDeliveryUnknownError(f"{status}: {tg_error}")
            raise TelegramRejectedError(f"{status}: {tg_error}", status_code=response.status_code)

        message_id: int = data["result"]["message_id"]
        return message_id

    @retry(
        retry=retry_if_exception_type((TelegramUnreachableError, TelegramDeliveryUnknownError)),
        wait=wait_exponential(multiplier=2, min=2, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _send_admin_message(
        self, client: httpx.AsyncClient, payload: dict[str, Any], *, target: str
    ) -> int:
        """``_send_message`` for the admin chat, retried when it may not have arrived.

        Unlike a channel Post, a message the admin sees twice harms nobody, while a lost
        alert or run report chunk hides what happened, so a timeout or 5xx is retried.
        """
        return await self._send_message(client, payload, target=target)

    def _admin_send_target(self) -> str:
        """Log label for where alerts/reports go (no chat IDs)."""
        return "admin_chat" if self._admin_chat_configured else "channel"

    async def send_alert(self, message: str) -> None:
        """Send a plain-text alert to the admin chat (or channel if no admin chat configured)."""
        target = self._admin_send_target()
        try:
            logger.info("admin_alert_sending", target=target)
            async with httpx.AsyncClient(timeout=10.0) as client:
                message_id = await self._send_admin_message(
                    client,
                    {
                        "chat_id": self._alert_chat_id,
                        "text": f"⚠️ Rz-Flow alert:\n{message}",
                        "parse_mode": "HTML",
                    },
                    target=target,
                )
            logger.info("admin_alert_sent", target=target, message_id=message_id)
        except Exception as exc:
            # Alert failures should never crash the pipeline
            logger.error(
                "alert_send_failed", target=target, error_type=type(exc).__name__, error=str(exc)
            )

    async def send_run_report(
        self,
        stats: "PipelineStats",
        dry_run: bool = False,
        staging: bool = False,
    ) -> None:
        """Send a structured run summary to the admin chat.

        Sent after every pipeline run (success, quota, or partial failure).
        Silently swallows errors so a reporting failure never affects the main run.
        """
        target = self._admin_send_target()
        try:
            segments = _collect_run_report_segments(
                stats,
                dry_run,
                self._report_display_timezone,
                staging=staging,
            )
            chunks = _pack_run_report_segments_for_telegram(segments)
            logger.info(
                "run_report_sending",
                dry_run=dry_run,
                staging=staging,
                target=target,
                report_chunks=len(chunks),
            )
            last_msg_id = await self._send_admin_chunks(
                chunks, failed_event="run_report_send_failed", dry_run=dry_run
            )
            if last_msg_id is None:
                return
            logger.info(
                "run_report_sent",
                dry_run=dry_run,
                target=target,
                message_id=last_msg_id,
                report_chunks=len(chunks),
            )
        except Exception as exc:
            logger.error(
                "run_report_send_failed",
                target=target,
                dry_run=dry_run,
                error_type=type(exc).__name__,
                error=str(exc),
            )

    async def send_weekly_report(self, segments: list[str]) -> bool:
        """Send the Weekly report to the admin chat, split like the run report when long.

        Returns whether every part went out. Failures are logged, never raised.
        """
        target = self._admin_send_target()
        chunks = _pack_run_report_segments_for_telegram(segments)
        logger.info("weekly_report_sending", target=target, report_chunks=len(chunks))
        last_msg_id = await self._send_admin_chunks(
            chunks, failed_event="weekly_report_send_failed"
        )
        if last_msg_id is None:
            return False
        logger.info(
            "weekly_report_sent", target=target, message_id=last_msg_id, report_chunks=len(chunks)
        )
        return True

    async def _send_admin_chunks(
        self, chunks: list[str], *, failed_event: str, **log_context: object
    ) -> int | None:
        """Send packed HTML chunks to the admin chat in order, pausing between them.

        Returns the last message ID, or None after logging ``failed_event``
        for the first chunk that failed; the chunks after it are not sent.
        """
        target = self._admin_send_target()
        last_msg_id: int | None = None
        async with httpx.AsyncClient(timeout=10.0) as client:
            for i, text in enumerate(chunks):
                if i:
                    await asyncio.sleep(0.35)
                try:
                    last_msg_id = await self._send_admin_message(
                        client,
                        {
                            "chat_id": self._alert_chat_id,
                            "text": text,
                            "parse_mode": "HTML",
                            "link_preview_options": {"is_disabled": True},
                        },
                        target=target,
                    )
                except Exception as exc:
                    logger.error(
                        failed_event,
                        target=target,
                        chunk_index=i,
                        error_type=type(exc).__name__,
                        error=str(exc),
                        **log_context,
                    )
                    return None
        return last_msg_id

"""Gemini AI wrapper: article relevance scoring + Ukrainian translation.

Uses Gemini's structured output (response_schema) to get a guaranteed
JSON response that maps directly to the AIDecision Pydantic model.
This avoids brittle regex parsing of LLM text output.

Error handling strategy — four distinct cases:
  1. Transient (network timeout, 5xx)   → retry with exponential backoff
  2. Per-minute rate limit (429 RPM)    → retry, honouring Gemini's own retryDelay
  3. Daily quota exhausted (429 + PerDay limit=0) → raise GeminiQuotaExhaustedError
     The pipeline catches this and stops immediately — no point retrying
     until tomorrow when the quota resets.
  4. Response truncated at max_output_tokens → raise GeminiResponseIncompleteError.
     The JSON is unparseable but the article itself is fine, so the pipeline
     retries it on the next run instead of burning it as a permanent error.

Cases 3 and 4, and a 5xx that outlives the retries (GeminiUnavailableError), are
DeferralErrors: the Article is Deferred rather than recorded as an Error.
"""

import json
import re
from collections.abc import Callable
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import structlog
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from google.genai.errors import ServerError as GeminiServerError
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from rz_flow.errors import DeferralError
from rz_flow.mixed_script import fix_letters
from rz_flow.models import (
    AIDecision,
    Article,
    CalendarEntry,
    CalendarVerdict,
    CategoryTag,
    DatedEvent,
    StopSignal,
    full_text_holds_lead,
)

logger = structlog.get_logger(__name__)


# ── Custom exceptions ─────────────────────────────────────────────────────────
class GeminiQuotaExhaustedError(DeferralError):
    """Daily/project quota for Gemini API is fully exhausted.

    This is NOT retryable during the current run — quota resets at midnight UTC.
    The pipeline should stop processing remaining articles to avoid noise in logs.
    """

    report_icon = "⏸"
    stop_signal = StopSignal.QUOTA_EXHAUSTED

    @property
    def report_message(self) -> str:
        return "Gemini daily quota exhausted — not saved, will retry on next run"


class GeminiUnavailableError(DeferralError):
    """Gemini kept answering 5xx (e.g. 503 high demand) after the in-process retries."""

    report_icon = "🔄"

    @property
    def report_message(self) -> str:
        return f"Gemini temporarily unavailable (503): {self}"


class GeminiRateLimitError(Exception):
    """Per-minute (RPM) rate limit hit — retrying after a delay will work."""

    def __init__(self, message: str, retry_after: float = 30.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class GeminiResponseIncompleteError(DeferralError):
    """Gemini stopped before finishing the JSON (usually max_output_tokens).

    Not the article's fault, so it must NOT be persisted as a permanent error —
    the pipeline leaves it unsaved and picks it up again on the next run.
    """

    report_icon = "✂️"

    @property
    def report_message(self) -> str:
        return f"Gemini response truncated: {self}"


def _parse_retry_after(error: genai_errors.ClientError) -> float:
    """Extract retryDelay seconds from a Gemini 429 error response."""
    try:
        details = error.details or {}
        error_body = details.get("error", {})
        for detail in error_body.get("details", []):
            if "retryDelay" in detail:
                delay_str = detail["retryDelay"]  # e.g. "27s" or "27.5s"
                match = re.search(r"(\d+(?:\.\d+)?)", delay_str)
                if match:
                    return float(match.group(1))
    except Exception:
        pass
    return 30.0  # safe default


def _is_daily_quota_exhausted(error: genai_errors.ClientError) -> bool:
    """Return True if the daily project quota is at 0 (not just per-minute)."""
    try:
        details = error.details or {}
        error_body = details.get("error", {})
        for detail in error_body.get("details", []):
            violations = detail.get("violations", [])
            for v in violations:
                if "PerDay" in v.get("quotaId", ""):
                    return True
    except Exception:
        pass
    return False


def _classify_gemini_error(exc: Exception) -> Exception:
    """Convert a raw Gemini ClientError into a domain-specific exception."""
    if not isinstance(exc, genai_errors.ClientError):
        return exc
    if exc.code != 429:
        return exc

    if _is_daily_quota_exhausted(exc):
        return GeminiQuotaExhaustedError(
            "Gemini daily quota exhausted — will reset at midnight UTC. "
            "Stopping pipeline to avoid unnecessary retries."
        )

    retry_after = _parse_retry_after(exc)
    return GeminiRateLimitError(str(exc), retry_after=retry_after)


# Upper bound on a single backoff wait, so one hostile Retry-After cannot stall the run.
_MAX_RETRY_WAIT_S = 60.0

# google-genai 3.x caps tenacity below 9.2; 9.2 renamed initial to multiplier (same
# meaning, initial deprecated from 9.2). Switch to multiplier once that cap is lifted.
_base_wait = wait_exponential_jitter(initial=5, max=_MAX_RETRY_WAIT_S, jitter=2)


def _gemini_retry_wait(retry_state: RetryCallState) -> float:
    """Back off using Gemini's own retryDelay when it sent one, else exponential.

    Waiting is left entirely to tenacity: sleeping inside ``evaluate`` as well
    would apply both delays to every single 429.
    """
    fallback = _base_wait(retry_state)
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, GeminiRateLimitError):
        return min(max(exc.retry_after, fallback), _MAX_RETRY_WAIT_S)
    return fallback


# The response carries three free-text Ukrainian fields; Cyrillic costs roughly twice
# as many tokens as Latin, so 512 sat close enough to the ceiling that long summaries
# came back as truncated (unparseable) JSON.
_MAX_OUTPUT_TOKENS = 1024


# The full-text summary alone may take 1200 characters
_MAX_FULL_TEXT_OUTPUT_TOKENS = 2048

# Above the 1200 characters asked for, and far enough below Telegram's limit that a
# Post is never cut in the middle, which would lose its link
MAX_SUMMARY_CHARS = 1500

# "•" is always a bullet; a dash or asterisk only before a space ("-5°C" is a number)
_BULLET = re.compile(r"^\s*(?:•\s*|[*\-–—·]\s+)")


def _tidy_summary(text: str) -> str:
    """The AI's multi-line summary as a Post shows it: every list line starts with "• ",
    the list is set off by one blank line, and lines past ``MAX_SUMMARY_CHARS`` are
    dropped whole.
    """
    # Now and then the model escapes a line break twice or bolds a word in Markdown
    lines = text.replace("\\n", "\n").replace("**", "").splitlines()
    tidy: list[str] = []
    for raw in lines:
        line = _BULLET.sub("• ", raw).strip()
        if line in ("", "•"):
            continue
        starts_list = line.startswith("• ") and tidy and not tidy[-1].lstrip().startswith("• ")
        if starts_list:
            line = f"\n{line}"
        if tidy and len("\n".join([*tidy, line])) > MAX_SUMMARY_CHARS:
            break
        tidy.append(line)
    summary = "\n".join(tidy)
    if len(summary) > MAX_SUMMARY_CHARS:  # one endless line
        summary = summary[: MAX_SUMMARY_CHARS - 1].rstrip() + "…"
    return summary


def _is_truncated(response: object) -> bool:
    """True when Gemini stopped at the token ceiling, leaving the JSON unfinished."""
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        finish_reason = getattr(candidate, "finish_reason", None)
        if finish_reason is None:
            continue
        # FinishReason is a str enum, so this also matches a plain "MAX_TOKENS".
        if str(getattr(finish_reason, "value", finish_reason)) == "MAX_TOKENS":
            return True
    return False


# ── Prompt ────────────────────────────────────────────────────────────────────
_SYSTEM_PROMPT_TEMPLATE = """\
Ти — редактор двох Telegram-каналів для україномовних мешканців міста Жешув (Польща):
  • "Rzeszów для своїх" — головний новинний канал
  • "Rzeszów — події" — виключно анонси майбутніх публічних подій

Твоє завдання: переглянути новину з польського міського порталу
та вирішити: чи публікувати її та до якого каналу вона відноситься.

ПОЛЕ is_event — тільки True для КОНКРЕТНОЇ МАЙБУТНЬОЇ ПУБЛІЧНОЇ ПОДІЇ:
✅ Концерт, фестиваль, ярмарок, виставка, театральна вистава
✅ Спортивний матч / турнір / змагання
✅ Громадський захід, вуличний ринок, святкування
✅ Культурна або освітня подія з конкретною датою

is_event = False для:
❌ Репортажів про минулі події
❌ Будівництва, ремонтів, інфраструктури (навіть якщо це новина)
❌ Загальних новин про місто без конкретного заходу
❌ Транспорту, розкладів, послуг

КРИТЕРІЇ ПУБЛІКАЦІЇ (score {min_score}–10, is_interesting = True):
✅ Публічні події (концерти, фестивалі, ярмарки, виставки, культурні заходи)
✅ Важлива міська інфраструктура: нові об'єкти, ремонти доріг/комунікацій
✅ Корисна інформація для мешканців: транспорт, школи, лікарні, послуги
✅ Екстремальні погодні попередження IMGW (шторм, сильний вітер 70+ км/год,
   повінь, ожеледиця) — якщо стосується Жешова або Підкарпаття
✅ Спорт ЛИШЕ: дербі, кубкові матчі, матчі проти гучних/відомих клубів
   (Wieczysta, Legia, Wisła тощо), вихід до екстраклясу / фіналу

НЕ ПУБЛІКУВАТИ (score 0–4, is_interesting = False):
❌ Кримінальні новини, ДТП, вбивства
❌ Некрологи та трагічні події
❌ Рекламні матеріали та спонсорський контент. Позначка в тексті, часто в самому кінці
   ("Materiał powstał we współpracy z", "Artykuł sponsorowany", "Materiał partnera",
   "Materiał promocyjny"), означає рекламу: score 0–2, is_interesting = False, хоч би
   яким корисним був текст. Це НЕ стосується звичайної новини про бізнес і події, у якої
   просто є спонсори чи партнери
❌ Скандали та чутки
❌ Загальнопольська або міжнародна політика (без зв'язку з Жешовом)
❌ Звичайні спортивні результати матчів, навіть якщо це місцева команда
❌ Зміна тренерів, трансфери, перегляди гравців, травми
❌ Підвищення/вибуття з ліги (якщо не є сенсацією загальноміського масштабу)
❌ Анонси звичайних матчів (лише дербі або міжнародні матчі у місті — виняток)
❌ Новини про окремих спортсменів / людей
❌ Щоденні / щотижневі зведення: затори, аварії, дорожня ситуація, погода, "ранок у місті"
❌ Рутинні повідомлення про дорожні роботи (якщо не закривається ключова артерія надовго)
❌ Ветеринарні та санітарні заходи (вакцинація тварин, дезінфекція, боротьба зі шкідниками)
❌ Природа, екологія, сільське господарство — якщо не стосується безпеки мешканців міста
❌ Будівельні та ремонтні роботи на стадіонах, аренах, спортивних об'єктах
   (трибуни, освітлення, газон)

НЕЙТРАЛЬНИЙ КОНТЕНТ (score 5–6): якщо сумніваєшся.

ПОЛЯ event_start / event_end — лише коли is_event = True, інакше null:
  • event_start — перший день події, event_end — останній, формат YYYY-MM-DD
  • одноденна подія: event_end = null
  • відносні дати ("w sobotę", "w najbliższy weekend", "jutro") рахуй від дати запуску
  • якщо в тексті немає дати, обидва поля null. Не вгадуй дату.

Відповідай ЛИШЕ валідним JSON згідно із заданою схемою. Без пояснень поза JSON."""

# Added to the system prompt when the AI gets the full text: the Post then has to stand
# on its own, so that a reader opens the link only in rare cases (#79)
_FULL_TEXT_SUMMARY_PROMPT = """

ПОЛЕ ua_summary — ти отримуєш повний текст статті. Читач має дізнатися з поста все
головне, НЕ відкриваючи посилання:
  • спочатку 1–2 речення: що сталося або що буде і що це означає для мешканця
  • далі порожній рядок і 3–8 пунктів, кожен з нового рядка, на початку "• "
  • у пунктах лише найцікавіша й найкорисніша конкретика: дати й години, адреси, ціни
    й суми, умови, хто може скористатися, як записатися, телефони, що і з якого дня
    змінюється. Найважливіше першим, один факт на пункт
  • графік, перелік дат, вулиць, зупинок або цін до 10 рядків передай ПОВНІСТЮ: саме
    по нього читач і прийшов. Об'єднуй рядки в один пункт, лише коли значення в них
    однакове: кожна дата й ціна має лишитися при своєму рядку. Лише коли перелік
    довший, дай найважливіше для Жешова і напиши, що решта у статті
  • не повторюй у пунктах вступ і не пиши порожніх порад ("варто перевірити заздалегідь")
  • усе разом до 900 символів, з повним переліком до 1200. Якщо в статті мало фактів,
    вистачить вступу або менше пунктів. Не розтягуй
  • лише факти з тексту: нічого не додумуй, числа й дати передавай точно, без округлення
  • число давай лише разом з тим, чого воно стосується в тексті: та сама величина, а для
    відсотка те саме ціле ("30% усіх місць", а не "30% дитячих місць"). Якщо з тексту
    неясно, чого стосується число, пропусти його
  • назви вулиць, зупинок, закладів і організацій пиши польською, як у тексті
    (ul. Langiewicza); назви міст українською
  • усе інше перекладай, навіть у програмі заходів: "warsztaty ceramiczne" — це
    "майстер-клас із кераміки", "biuro zawodów" — "офіс змагань"
  • переказуй своїми словами, не перекладай статтю речення за реченням
  • без HTML і Markdown, без закликів перейти за посиланням
  • якщо is_interesting = False, вистачить одного короткого речення без пунктів"""

_USER_PROMPT_TEMPLATE = """Дата запуску: {run_date}
Категорія: {category}
Заголовок (польською): {title}
{text}

Оціни та переклади українською."""

_LEAD_TEMPLATE = "Лід-абзац (польською): {summary}"

# In a Run with read_full_text and in an input=full eval Run the full text takes the
# lead's place when it starts with the lead, as it does on both Sources; otherwise both
# are sent. The cap keeps a long feature within the input the free tier comfortably
# allows (see #79)
_FULL_TEXT_TEMPLATE = "Повний текст (польською):\n{body}"
MAX_BODY_CHARS = 8000


def _article_text(article: Article, body_pl: str | None) -> str:
    """The prompt's lead line, or the full text in its place (with the lead before it
    when the full text does not start with it).
    """
    lead = _LEAD_TEMPLATE.format(summary=article.summary_pl or "(немає)")
    if not body_pl:
        return lead
    full_text = _FULL_TEXT_TEMPLATE.format(body=body_pl[:MAX_BODY_CHARS])
    if full_text_holds_lead(article.summary_pl, body_pl):
        return full_text
    return f"{lead}\n{full_text}"


# Relative dates in Polish Articles ("w sobotę") are meant from the city's point of view
_RUN_DATE_TIMEZONE = ZoneInfo("Europe/Warsaw")

_UA_WEEKDAYS = ("понеділок", "вівторок", "середа", "четвер", "пʼятниця", "субота", "неділя")


def _format_run_date(now: datetime) -> str:
    """The Run's day in Warsaw with its Ukrainian weekday: '2026-10-30 (пʼятниця)'."""
    local = now.astimezone(_RUN_DATE_TIMEZONE)
    return f"{local.date().isoformat()} ({_UA_WEEKDAYS[local.weekday()]})"


def _build_system_prompt(min_score: float) -> str:
    """Render the system prompt with the publish threshold the pipeline actually enforces.

    The threshold lives in Settings.ai_min_score; interpolating it here keeps the
    model's notion of "interesting" from drifting away from the code's.
    """
    return _SYSTEM_PROMPT_TEMPLATE.format(min_score=_format_score(min_score))


def _format_score(score: float) -> str:
    """Render a threshold for prompt text: 7.0 → '7', 7.5 → '7.5'."""
    return str(int(score)) if score == int(score) else str(score)


def _build_response_schema(min_score: float, *, full_text: bool = False) -> dict[str, object]:
    """Build the JSON Schema that Gemini will enforce for its response.

    ``full_text`` asks for the longer summary of ``_FULL_TEXT_SUMMARY_PROMPT``.
    """
    threshold = _format_score(min_score)
    return {
        "type": "object",
        "properties": {
            "is_interesting": {
                "type": "boolean",
                "description": (f"True if score >= {threshold} and article should be published"),
            },
            "is_event": {
                "type": "boolean",
                "description": (
                    "True ONLY for a specific upcoming public event (concert, festival, "
                    "exhibition, sports match, fair, cultural/community gathering). "
                    "False for general news, infrastructure, transport, "
                    "or any non-event content."
                ),
            },
            "score": {
                "type": "number",
                "description": "Relevance score 0–10 for Rzeszów Ukrainian community",
            },
            "category_tag": {
                "type": "string",
                "enum": [tag.value for tag in CategoryTag],
                "description": "Content category tag",
            },
            "ua_title": {
                "type": "string",
                "description": "Ukrainian translation of the title (concise, engaging)",
            },
            "ua_summary": {
                "type": "string",
                "description": (
                    "Ukrainian summary that replaces reading the article: 1–2 sentences, "
                    "a blank line, then 3–8 lines starting with '• ', one fact each"
                    if full_text
                    else "2–3 sentence Ukrainian summary for Telegram post"
                ),
            },
            "reason": {
                "type": "string",
                "description": "One-sentence explanation of the decision (for logs)",
            },
            "event_start": {
                "type": "string",
                "nullable": True,
                "description": (
                    "First day of the event as YYYY-MM-DD; null if not an event "
                    "or the text gives no date"
                ),
            },
            "event_end": {
                "type": "string",
                "nullable": True,
                "description": (
                    "Last day of a multi-day event as YYYY-MM-DD; null for a single-day event"
                ),
            },
        },
        "required": [
            "is_interesting",
            "is_event",
            "score",
            "category_tag",
            "ua_title",
            "ua_summary",
            "reason",
        ],
    }


# ── The Digest's Calendar request ─────────────────────────────────────────────
_CALENDAR_SYSTEM_PROMPT = """\
Ти — редактор Telegram-каналу "Rzeszów — події" для україномовних мешканців міста
Жешув (Польща). Готуєш Дайджест подій на вихідні.

Отримуєш два списки:
  • calendar_entries — записи міського календаря подій (польською): id (номер 1, 2, 3…),
    title_pl, дати
  • news_events — події з новин, які вже є в Дайджесті (українською): id (n1, n2…),
    ua_title, дати

Для КОЖНОГО запису calendar_entries поверни:
  • id — той самий id запису
  • ua_title — стислий переклад назви українською
  • is_interesting — True, якщо це публічна подія, цікава широкій громаді:
    ✅ концерт, фестиваль, ярмарок, вистава, кіно, відкриття виставки, свято,
       сімейний або спортивний захід, відкритий для всіх
    ❌ засідання, наради, закриті зустрічі, гуртки й заняття для вузького кола,
       курси, конкурси для шкіл, богослужіння, події без публічної частини
  • same_as — id події з news_events про ту саму подію (та сама подія, дати
    збігаються або перетинаються), інакше null. Схожа тема — це ще не та сама подія.

Відповідай ЛИШЕ валідним JSON згідно із заданою схемою. Без пояснень поза JSON."""

_CALENDAR_USER_PROMPT_TEMPLATE = """calendar_entries:
{entries}

news_events:
{news_events}

Поверни вердикт для кожного запису calendar_entries."""

_CALENDAR_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "integer",
                        "description": "The Calendar entry's id, copied exactly",
                    },
                    "ua_title": {
                        "type": "string",
                        "description": "Ukrainian translation of the entry's title (concise)",
                    },
                    "is_interesting": {
                        "type": "boolean",
                        "description": "True for a public event the community would care about",
                    },
                    "same_as": {
                        "type": "string",
                        "nullable": True,
                        "description": (
                            "id of the news event about the same event (n1, n2…); null when none is"
                        ),
                    },
                },
                "required": ["id", "ua_title", "is_interesting"],
            },
        },
    },
    "required": ["entries"],
}

# ── Repairing words that mix alphabets ────────────────────────────────────────
_REPAIR_SYSTEM_PROMPT = """\
Ти — коректор українського Telegram-каналу міста Жешув (Польща). У тексті поста є
зіпсовані слова: у них змішано літери різних абеток (кирилиця, латиниця, грецька).
Для КОЖНОГО слова зі списку поверни:
  • word — зіпсоване слово, скопійоване точно
  • polish — це слово польською, латиницею, у відмінку сусідніх польських слів
  • ukrainian — його український переклад, кирилицею, у роді й відмінку, яких вимагає
    речення: "wykonано" → "виконано", "bibliotekі" → "бібліотеки"
  • in_polish_name — True, лише якщо в тексті це частина назви, яку написано польською:
    вулиці, району, закладу, організації, твору ("ul. Lwowськa", "Teatr Мaska").
    False для звичайних слів речення: дієслів, іменників, прикметників
Кожна форма — одне слово, без пояснень.

Відповідай ЛИШЕ валідним JSON згідно із заданою схемою. Без пояснень поза JSON."""

_REPAIR_USER_PROMPT_TEMPLATE = """Текст поста:
{text}

Зіпсовані слова: {words}"""

_REPAIR_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "fixes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "word": {"type": "string", "description": "The broken word, copied exactly"},
                    "polish": {"type": "string", "description": "The word in Polish, Latin only"},
                    "ukrainian": {
                        "type": "string",
                        "description": "The word in Ukrainian, Cyrillic only",
                    },
                    "in_polish_name": {
                        "type": "boolean",
                        "description": "True only when it is part of a name written in Polish",
                    },
                },
                "required": ["word", "polish", "ukrainian", "in_polish_name"],
            },
        },
    },
    "required": ["fixes"],
}

_MAX_REPAIR_OUTPUT_TOKENS = 1024

# One word of one alphabet, a hyphen or an apostrophe inside allowed: a "fix" can never
# bring a number or a sentence into the Post
_POLISH_WORD = re.compile(r"[A-Za-zĄąĆćĘęŁłŃńÓóŚśŹźŻż]+(?:[-'’][A-Za-zĄąĆćĘęŁłŃńÓóŚśŹźŻż]+)*")
_UKRAINIAN_WORD = re.compile(r"[А-ЩЬЮЯҐЄІЇа-щьюяґєії]+(?:[-'ʼ’][А-ЩЬЮЯҐЄІЇа-щьюяґєії]+)*")


# One short Ukrainian title per entry; a weekend lists a few dozen at most
_MAX_CALENDAR_OUTPUT_TOKENS = 4096


def _date_fields(start: date, end: date | None) -> dict[str, str | None]:
    return {"start": start.isoformat(), "end": end.isoformat() if end else None}


# Transient failures and per-minute rate limits are retried; the daily quota and a
# truncated answer are not, since asking again cannot help
_gemini_retry = retry(
    retry=retry_if_exception_type((GeminiRateLimitError, GeminiUnavailableError)),
    wait=_gemini_retry_wait,
    stop=stop_after_attempt(3),
    reraise=True,
)


class GeminiAIFilter:
    """Wraps the Gemini API client with retry and structured output."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        min_score: float = 7.0,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        # Any retry_options turns off the SDK's own re-send after a dropped aiohttp
        # connection (google-genai 3.x), and attempts=1 makes a single attempt: every
        # request costs daily quota, so only _gemini_retry may repeat one.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        )
        self._now = now
        self._model = model
        self._system_prompt = _build_system_prompt(min_score)
        self._schema = _build_response_schema(min_score)
        self._full_text_system_prompt = self._system_prompt + _FULL_TEXT_SUMMARY_PROMPT
        self._full_text_schema = _build_response_schema(min_score, full_text=True)

    @_gemini_retry
    async def evaluate(
        self,
        article: Article,
        *,
        body_pl: str | None = None,
        now: datetime | None = None,
    ) -> AIDecision:
        """Send article to Gemini for evaluation and translation.

        ``body_pl``, the Article's full text, goes into the prompt in place of the lead
        when it starts with it (after it otherwise), cut to ``MAX_BODY_CHARS``. The
        summary is then a longer one that stands in for the Article.
        ``now`` replaces the clock as the Run date that relative dates resolve against.

        Raises:
            GeminiQuotaExhaustedError: daily quota is 0 — stop the pipeline.
            GeminiRateLimitError: per-minute limit hit — retried automatically.
            GeminiUnavailableError: 5xx — retried automatically, then Deferred.
            GeminiResponseIncompleteError: output truncated — retry on the next run.
            ValueError: empty or unparseable Gemini response.
        """
        user_content = _USER_PROMPT_TEMPLATE.format(
            run_date=_format_run_date(now or self._now()),
            category=article.category.value,
            title=article.title_pl,
            text=_article_text(article, body_pl),
        )
        raw_text = await self._generate(
            user_content,
            system_prompt=self._full_text_system_prompt if body_pl else self._system_prompt,
            schema=self._full_text_schema if body_pl else self._schema,
            max_output_tokens=_MAX_FULL_TEXT_OUTPUT_TOKENS if body_pl else _MAX_OUTPUT_TOKENS,
            subject=f"article {article.id}",
            article_id=article.id,
        )
        data = json.loads(raw_text)
        if body_pl and isinstance(data.get("ua_summary"), str):
            data["ua_summary"] = _tidy_summary(data["ua_summary"])
        for field in ("ua_title", "ua_summary"):
            if isinstance(data.get(field), str):
                data[field] = fix_letters(data[field])
        # So a dropped Event date is logged against its Article
        with structlog.contextvars.bound_contextvars(article_id=article.id):
            return AIDecision(**data)

    @_gemini_retry
    async def judge_calendar(
        self, entries: list[CalendarEntry], news_events: list[DatedEvent]
    ) -> list[CalendarVerdict]:
        """The Digest's one request: a verdict for every Calendar entry.

        Each verdict carries the entry's Ukrainian title, whether it interests the
        community, and ``same_as``, the ID of a news event about the same event. An
        answer for an entry that was not asked about is ignored, and a ``same_as`` that
        names no given news event becomes None.

        Raises the same errors as ``evaluate``, with the same retries.
        """
        # The request names entries and news events by short per-request keys, not
        # by their real IDs: Gemini once answered 1255 for the entry 151255
        by_key = {key: entry for key, entry in enumerate(entries, start=1)}
        news_by_key = {f"n{key}": event.id for key, event in enumerate(news_events, start=1)}
        user_content = _CALENDAR_USER_PROMPT_TEMPLATE.format(
            entries=json.dumps(
                [
                    {"id": key, "title_pl": e.title_pl, **_date_fields(e.start, e.end)}
                    for key, e in by_key.items()
                ],
                ensure_ascii=False,
            ),
            news_events=json.dumps(
                [
                    {
                        "id": key,
                        "ua_title": e.ua_title or e.title_pl,
                        **_date_fields(e.event_start, e.event_end),
                    }
                    for key, e in zip(news_by_key, news_events, strict=True)
                ],
                ensure_ascii=False,
            ),
        )
        raw_text = await self._generate(
            user_content,
            system_prompt=_CALENDAR_SYSTEM_PROMPT,
            schema=_CALENDAR_RESPONSE_SCHEMA,
            max_output_tokens=_MAX_CALENDAR_OUTPUT_TOKENS,
            subject=f"the Digest's {len(entries)} Calendar entries",
            calendar_entries=len(entries),
        )
        verdicts: list[CalendarVerdict] = []
        judged: set[int] = set()
        for item in json.loads(raw_text)["entries"]:
            answer = CalendarVerdict(**item)
            entry = by_key.get(answer.id)
            if entry is None or answer.id in judged:
                logger.warning("calendar_verdict_ignored", entry_key=answer.id)
                continue
            judged.add(answer.id)
            same_as = None
            if answer.same_as is not None:
                same_as = news_by_key.get(answer.same_as)
                if same_as is None:
                    logger.warning(
                        "calendar_same_as_dropped", entry_id=entry.id, same_as=answer.same_as
                    )
            verdicts.append(answer.model_copy(update={"id": entry.id, "same_as": same_as}))
        return verdicts

    async def repair_words(self, text: str, words: list[str]) -> dict[str, str]:
        """The correct form of each of ``words``, which mix two alphabets in ``text``.

        One request and no retry: a Post with a broken word is better than a held one. A
        word without a usable answer is left out. Only the words change, so the facts in
        the text cannot. Raises the same errors as ``evaluate``.
        """
        raw_text = await self._generate(
            _REPAIR_USER_PROMPT_TEMPLATE.format(
                text=text, words=json.dumps(words, ensure_ascii=False)
            ),
            system_prompt=_REPAIR_SYSTEM_PROMPT,
            schema=_REPAIR_RESPONSE_SCHEMA,
            max_output_tokens=_MAX_REPAIR_OUTPUT_TOKENS,
            subject=f"{len(words)} words to repair",
        )
        fixes: dict[str, str] = {}
        for item in json.loads(raw_text)["fixes"]:
            word = item["word"]
            # The model names the kind of word more reliably than it picks the alphabet
            if item["in_polish_name"]:
                fixed, alphabet = item["polish"], _POLISH_WORD
            else:
                fixed, alphabet = item["ukrainian"], _UKRAINIAN_WORD
            if word in words and alphabet.fullmatch(fixed):
                fixes[word] = fixed
        return fixes

    async def _generate(
        self,
        contents: str,
        *,
        system_prompt: str,
        schema: dict[str, object],
        max_output_tokens: int,
        subject: str,
        **log_fields: object,
    ) -> str:
        """One structured-output request; the answer's JSON text.

        Raises:
            GeminiQuotaExhaustedError: daily quota is 0.
            GeminiRateLimitError: per-minute limit hit.
            GeminiUnavailableError: 5xx.
            GeminiResponseIncompleteError: output truncated.
            ValueError: empty Gemini response.
        """
        log = logger.bind(**log_fields)
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.3,
                    max_output_tokens=max_output_tokens,
                ),
            )
        except genai_errors.ClientError as exc:
            classified = _classify_gemini_error(exc)
            if isinstance(classified, GeminiRateLimitError):
                log.warning("gemini_rate_limited", retry_after=classified.retry_after)
                raise classified from exc
            if isinstance(classified, GeminiQuotaExhaustedError):
                log.error("gemini_quota_exhausted")
                raise classified from exc
            raise  # other 4xx — re-raise original
        except GeminiServerError as exc:
            raise GeminiUnavailableError(str(exc)) from exc

        if _is_truncated(response):
            log.warning("gemini_response_truncated")
            raise GeminiResponseIncompleteError(
                f"Gemini hit max_output_tokens ({max_output_tokens}) on {subject} — "
                "response JSON is incomplete"
            )

        raw_text = response.text
        if not raw_text:
            raise ValueError(f"Empty Gemini response for {subject}")
        return raw_text

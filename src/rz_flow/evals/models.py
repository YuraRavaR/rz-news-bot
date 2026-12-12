"""Data passed between the eval set's steps."""

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel

from rz_flow.models import Category, id_prefix


class EvalInput(StrEnum):
    """What the AI sees in an eval Run."""

    # Title and lead, as in production today
    LEAD = "lead"
    # Title, lead and the Article's body (#79)
    FULL = "full"


class EvalCandidate(BaseModel):
    """A stored AI-judged Article that may be drawn into the eval set: only what the
    sampling needs.
    """

    id: str
    # Posted, or Unconfirmed (counted as posted: its Post may be in the Channel);
    # otherwise Skipped
    posted: bool
    # None for an Unconfirmed row written before the AI's answer was stored
    score: float | None
    is_event: bool | None
    # False when the Source gave no lead
    has_lead: bool

    @property
    def prefix(self) -> str:
        """The Source's ID prefix (``rz24``)."""
        return id_prefix(self.id)


class EvalCase(BaseModel):
    """One case as the labeller and an eval Run see it. It holds nothing the AI said,
    so labelling stays blind.
    """

    id: str
    url: str
    category: Category
    title_pl: str
    summary_pl: str
    # None until the set builder has fetched it
    body_pl: str | None
    # The last write of the Article's row: the Run date its relative dates resolve against
    judged_at: datetime


class EvalResult(BaseModel):
    """The AI's answer for one case in one eval Run."""

    run_id: str
    case_id: str
    model: str
    input: EvalInput
    # AI_MIN_SCORE when the eval Run was made
    min_score: float
    # When the eval Run started
    run_at: datetime
    # The answer; all None when the request failed (see error)
    is_interesting: bool | None = None
    score: float | None = None
    is_event: bool | None = None
    event_start: date | None = None
    event_end: date | None = None
    ua_title: str | None = None
    ua_summary: str | None = None
    # Why the case has no answer
    error: str | None = None

    @property
    def publish(self) -> bool | None:
        """Whether the bot would post the Article; None without an answer."""
        if self.is_interesting is None or self.score is None:
            return None
        return self.is_interesting and self.score >= self.min_score

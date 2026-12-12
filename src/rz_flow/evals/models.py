"""Data passed between the eval set's steps."""

from datetime import UTC, date, datetime
from enum import StrEnum

from pydantic import BaseModel

from rz_flow.models import Category, id_prefix


class EvalInput(StrEnum):
    """What the AI sees in an eval Run."""

    # Title and lead, as in production today
    LEAD = "lead"
    # Title and the Article's full text (#79), with the lead before it only when the
    # full text does not start with it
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


class EvalRun(BaseModel):
    """What every result of one eval Run shares."""

    run_id: str
    model: str
    eval_input: EvalInput
    # AI_MIN_SCORE when the eval Run was made
    min_score: float
    started_at: datetime

    @classmethod
    def start(
        cls, *, model: str, eval_input: EvalInput, min_score: float, started_at: datetime
    ) -> "EvalRun":
        """A new eval Run, its ID readable: ``20261213-0830-<model>-lead``."""
        run_id = f"{started_at.astimezone(UTC):%Y%m%d-%H%M}-{model}-{eval_input.value}"
        return cls(
            run_id=run_id,
            model=model,
            eval_input=eval_input,
            min_score=min_score,
            started_at=started_at,
        )


class EvalResult(BaseModel):
    """The AI's answer for one case in one eval Run."""

    run: EvalRun
    case_id: str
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
        return self.is_interesting and self.score >= self.run.min_score

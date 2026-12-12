"""The eval set's stratified sample, as decided in #55.

Stored scores are bimodal: Skipped rows never score above 4 and posted rows never
below 7, so the borderline cases are the 4s and the 7s and the sample leans on them.
It over-represents posted rows on purpose: its metrics compare configurations with
each other and do not estimate the channel's true precision.

- **Posted (Unconfirmed included), 40:** rz24 17, rzn 23. Every posted row without a
  lead and every one scored 7 is in (up to its Source's quota), and at least 15 are
  events.
- **Skipped, 60:** score 4: 23, score 3: 20, score 0–2: 17, each split evenly between
  the Sources. Every Skipped event is in (up to its cell's share); then rows without a
  lead fill their natural share of the cell (rounded half up), unless the events
  already took more.

Each Article gets a draw key from the seed and its ID, and a stratum takes the
lowest keys. So the draw does not depend on the candidates' order, and dropping one
drawn case (its page is gone) swaps in the next one of the same stratum instead of
redrawing the set. The swap keeps the quotas above, not finer traits: a dropped
posted case without a lead may come back as one with a lead. The result is ordered
by another key, so the labeller never sees which stratum a case came from.
"""

import hashlib
import math
from collections.abc import Callable, Iterable
from enum import StrEnum

import structlog

from rz_flow.evals.models import EvalCandidate
from rz_flow.sources.rzeszow24 import NajnowszeScraper
from rz_flow.sources.rzeszow_news import RzeszowNewsScraper

logger = structlog.get_logger(__name__)


class ScoreBucket(StrEnum):
    """The stored score of a Skipped row, as the sample groups it."""

    HIGH = "4"
    MIDDLE = "3"
    LOW = "0-2"


# The Sources the set draws from; Articles of any other Source are left out
KNOWN_SOURCES = (NajnowszeScraper.ID_PREFIX, RzeszowNewsScraper.ID_PREFIX)
POSTED_PER_SOURCE = {NajnowszeScraper.ID_PREFIX: 17, RzeszowNewsScraper.ID_PREFIX: 23}
MIN_POSTED_EVENTS = 15
SKIPPED_PER_BUCKET = {ScoreBucket.HIGH: 23, ScoreBucket.MIDDLE: 20, ScoreBucket.LOW: 17}


def score_bucket(candidate: EvalCandidate) -> ScoreBucket | None:
    """None without a score; Skipped rows never score above 4, so 4 and up is HIGH."""
    score = candidate.score
    if score is None:
        return None
    if score >= 4:
        return ScoreBucket.HIGH
    return ScoreBucket.MIDDLE if score >= 3 else ScoreBucket.LOW


def _must_take_posted(candidate: EvalCandidate) -> bool:
    """No lead (judged on the title alone) or scored 7, the lowest posted score."""
    return not candidate.has_lead or (candidate.score is not None and 7 <= candidate.score < 8)


def _key(seed: int, purpose: str, article_id: str) -> str:
    return hashlib.sha256(f"{seed}:{purpose}:{article_id}".encode()).hexdigest()


class _Draw:
    """The candidates drawn so far; each pick takes the lowest draw keys still free."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.chosen: dict[str, EvalCandidate] = {}

    def ranked(self, pool: Iterable[EvalCandidate]) -> list[EvalCandidate]:
        free = (c for c in pool if c.id not in self.chosen)
        return sorted(free, key=lambda c: _key(self.seed, "draw", c.id))

    def take(self, pool: Iterable[EvalCandidate], count: int) -> None:
        for candidate in self.ranked(pool)[: max(count, 0)]:
            self.chosen[candidate.id] = candidate

    def count(self, where: Callable[[EvalCandidate], bool]) -> int:
        return sum(1 for c in self.chosen.values() if where(c))

    def count_in(self, pool: Iterable[EvalCandidate]) -> int:
        return sum(1 for c in pool if c.id in self.chosen)


def _draw_posted(draw: _Draw, posted: list[EvalCandidate]) -> None:
    def from_source(prefix: str) -> list[EvalCandidate]:
        return [c for c in posted if c.prefix == prefix]

    def room_left(prefix: str) -> int:
        taken = draw.count(lambda c: c.posted and c.prefix == prefix)
        return POSTED_PER_SOURCE[prefix] - taken

    for prefix in POSTED_PER_SOURCE:
        must = [c for c in from_source(prefix) if _must_take_posted(c)]
        if len(must) > room_left(prefix):
            logger.warning("eval_sample_must_capped", source=prefix, must=len(must))
        draw.take(must, room_left(prefix))

    # Events next, wherever a Source still has room, until there are enough
    for event in draw.ranked(c for c in posted if c.is_event):
        if draw.count(lambda c: c.posted and bool(c.is_event)) >= MIN_POSTED_EVENTS:
            break
        if room_left(event.prefix) > 0:
            draw.take([event], 1)

    for prefix in POSTED_PER_SOURCE:
        draw.take(from_source(prefix), room_left(prefix))
    # A Source short of rows leaves its share to the other one
    draw.take(posted, sum(POSTED_PER_SOURCE.values()) - draw.count(lambda c: c.posted))


def _draw_skipped_bucket(
    draw: _Draw, bucket: ScoreBucket, quota: int, skipped: list[EvalCandidate]
) -> None:
    in_bucket = [c for c in skipped if score_bucket(c) == bucket]
    sources = sorted(KNOWN_SOURCES)
    # An odd quota's extra case goes to a Source chosen by the seed
    extra_to = min(sources, key=lambda s: _key(draw.seed, f"extra:{bucket}", s))
    for source in sources:
        share = quota // 2 + (quota % 2 if source == extra_to else 0)
        cell = [c for c in in_bucket if c.prefix == source]
        if not cell:
            continue
        draw.take([c for c in cell if c.is_event], share)
        without_lead = [c for c in cell if not c.has_lead]
        natural = math.floor(share * len(without_lead) / len(cell) + 0.5)
        draw.take(without_lead, natural - draw.count_in(without_lead))
        draw.take([c for c in cell if c.has_lead], share - draw.count_in(cell))
        draw.take(cell, share - draw.count_in(cell))
    # A short cell is filled from the other Source in the same bucket
    draw.take(in_bucket, quota - draw.count_in(in_bucket))


def sample_cases(candidates: list[EvalCandidate], seed: int) -> list[str]:
    """The IDs of the eval set's cases, in labelling order. The same candidates and
    seed give the same list, whatever their order. With too few candidates a stratum
    takes what there is.
    """
    known = [c for c in candidates if c.prefix in KNOWN_SOURCES]
    draw = _Draw(seed)
    _draw_posted(draw, [c for c in known if c.posted])
    skipped = [c for c in known if not c.posted]
    for bucket, quota in SKIPPED_PER_BUCKET.items():
        _draw_skipped_bucket(draw, bucket, quota, skipped)
    return sorted(draw.chosen, key=lambda article_id: _key(seed, "order", article_id))

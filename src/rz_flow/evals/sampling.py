"""The eval set's stratified sample, as decided in #55.

Stored scores are bimodal: Skipped rows never score above 4 and Published rows never
below 7, so the borderline cases are the 4s and the 7s and the sample leans on them.
It over-represents Published rows on purpose: its metrics compare configurations
with each other and do not estimate the channel's true precision.

- **Published, 40:** rz24 17, rzn 23. Every Published row without a lead and every
  one scored 7 is in, and at least 15 are events.
- **Skipped, 60:** score 4: 23, score 3: 20, score 0–2: 17, each split evenly between
  the Sources (rows without a lead in their natural share). Every Skipped event is in.

The result is shuffled, so the labeller never sees which stratum a case came from.
"""

import random
from collections.abc import Callable, Iterable

from rz_flow.evals.models import EvalCandidate

PUBLISHED_PER_SOURCE = {"rz24": 17, "rzn": 23}
MIN_PUBLISHED_EVENTS = 15
# Skipped rows per score bucket, from the highest bucket down
SKIPPED_PER_BUCKET = {"4": 23, "3": 20, "0-2": 17}


def _skipped_bucket(candidate: EvalCandidate) -> str | None:
    score = candidate.score
    if score is None:
        return None
    if score >= 4:
        return "4"
    return "3" if score >= 3 else "0-2"


def _is_must_published(candidate: EvalCandidate) -> bool:
    """No lead (judged on the title alone) or scored 7, the lowest Published score."""
    return not candidate.has_lead or (candidate.score is not None and 7 <= candidate.score < 8)


class _Picker:
    """Draws distinct candidates, at random but reproducibly for one seed."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.chosen: dict[str, EvalCandidate] = {}

    def take(self, pool: Iterable[EvalCandidate], count: int) -> int:
        """Take up to ``count`` not yet chosen from ``pool``; how many it took."""
        free = sorted((c for c in pool if c.id not in self.chosen), key=lambda c: c.id)
        taken = self.rng.sample(free, min(count, len(free))) if count > 0 else []
        self.chosen.update((c.id, c) for c in taken)
        return len(taken)

    def count(self, where: Callable[[EvalCandidate], bool]) -> int:
        return sum(1 for c in self.chosen.values() if where(c))


def _pick_published(picker: _Picker, published: list[EvalCandidate]) -> None:
    def of(prefix: str) -> list[EvalCandidate]:
        return [c for c in published if c.prefix == prefix]

    picker.take([c for c in published if _is_must_published(c)], len(published))

    def room(prefix: str) -> int:
        return PUBLISHED_PER_SOURCE[prefix] - picker.count(
            lambda c: c.published and c.prefix == prefix
        )

    # Events next, wherever a Source still has room, until there are enough
    events = sorted(
        (c for c in published if c.is_event and c.prefix in PUBLISHED_PER_SOURCE),
        key=lambda c: c.id,
    )
    picker.rng.shuffle(events)
    for event in events:
        if picker.count(lambda c: c.published and bool(c.is_event)) >= MIN_PUBLISHED_EVENTS:
            break
        if event.id not in picker.chosen and room(event.prefix) > 0:
            picker.take([event], 1)

    for prefix in PUBLISHED_PER_SOURCE:
        picker.take(of(prefix), room(prefix))
    # A Source short of rows leaves its share to the other one
    total = sum(PUBLISHED_PER_SOURCE.values())
    picker.take(published, total - picker.count(lambda c: c.published))


def _pick_skipped(picker: _Picker, skipped: list[EvalCandidate]) -> None:
    def taken(bucket: str, source: str | None = None) -> int:
        return picker.count(
            lambda c: (
                not c.published
                and _skipped_bucket(c) == bucket
                and (source is None or c.prefix == source)
            )
        )

    picker.take([c for c in skipped if c.is_event], len(skipped))
    sources = list(PUBLISHED_PER_SOURCE)
    for bucket, quota in SKIPPED_PER_BUCKET.items():
        in_bucket = [c for c in skipped if _skipped_bucket(c) == bucket]
        # An odd quota's extra case goes to a Source drawn at random
        first = picker.rng.choice(sources)
        for source in sources:
            share = quota // 2 + (quota % 2 if source == first else 0)
            picker.take([c for c in in_bucket if c.prefix == source], share - taken(bucket, source))
        # A short cell is filled from the other Source in the same bucket
        picker.take(in_bucket, quota - taken(bucket))


def sample_cases(candidates: list[EvalCandidate], seed: int) -> list[str]:
    """The IDs of the eval set's cases, shuffled. The same candidates and seed give the
    same list, whatever their order. With too few candidates a stratum takes what
    there is.
    """
    picker = _Picker(seed)
    _pick_published(picker, [c for c in candidates if c.published])
    _pick_skipped(picker, [c for c in candidates if not c.published])
    ids = sorted(picker.chosen)
    picker.rng.shuffle(ids)
    return ids

"""The eval set's stratified sample (#55): 40 Published and 60 Skipped cases."""

from collections import Counter

import pytest

from rz_flow.evals.models import EvalCandidate
from rz_flow.evals.sampling import sample_cases


def _candidate(
    n: int,
    prefix: str,
    *,
    published: bool,
    score: float,
    is_event: bool = False,
    has_lead: bool = True,
) -> EvalCandidate:
    return EvalCandidate(
        id=f"{prefix}/{'p' if published else 's'}{score:g}-{'e' if is_event else 'n'}-{n:03d}",
        published=published,
        score=score,
        is_event=is_event,
        has_lead=has_lead,
    )


def _population() -> list[EvalCandidate]:
    """Shaped like production on 2026-12-12: few Published, many Skipped, bimodal scores."""
    rows: list[EvalCandidate] = []
    # Published rz24: 12 without a lead, 1 scored 7, events among the rest
    rows += [_candidate(i, "rz24", published=True, score=8, has_lead=False) for i in range(12)]
    rows += [_candidate(0, "rz24", published=True, score=7)]
    rows += [_candidate(i, "rz24", published=True, score=8, is_event=True) for i in range(20)]
    rows += [_candidate(i, "rz24", published=True, score=9) for i in range(15)]
    # Published rzn: 2 scored 7, events and others
    rows += [_candidate(i, "rzn", published=True, score=7) for i in range(2)]
    rows += [_candidate(i, "rzn", published=True, score=8, is_event=True) for i in range(25)]
    rows += [_candidate(i, "rzn", published=True, score=9) for i in range(30)]
    # Skipped: 5 events, then plenty per score and Source
    rows += [_candidate(i, "rz24", published=False, score=4, is_event=True) for i in range(3)]
    rows += [_candidate(i, "rzn", published=False, score=2, is_event=True) for i in range(2)]
    for prefix in ("rz24", "rzn"):
        for score in (4, 3, 2, 1, 0):
            rows += [_candidate(i, prefix, published=False, score=score) for i in range(80)]
    return rows


def _by_id(rows: list[EvalCandidate]) -> dict[str, EvalCandidate]:
    return {r.id: r for r in rows}


def _bucket(c: EvalCandidate) -> str:
    assert c.score is not None
    return "4" if c.score >= 4 else "3" if c.score >= 3 else "0-2"


class TestSampleCases:
    def test_set_is_40_published_and_60_skipped_without_repeats(self) -> None:
        sample = sample_cases(_population(), seed=1)

        assert len(sample) == len(set(sample)) == 100
        published = sum(_by_id(_population())[i].published for i in sample)
        assert published == 40

    def test_published_split_between_sources(self) -> None:
        rows = _by_id(_population())
        sample = sample_cases(list(rows.values()), seed=1)

        published = Counter(rows[i].prefix for i in sample if rows[i].published)

        assert published == {"rz24": 17, "rzn": 23}

    def test_every_published_case_without_a_lead_or_scored_7_is_in(self) -> None:
        rows = _by_id(_population())
        sample = set(sample_cases(list(rows.values()), seed=1))

        must = {r.id for r in rows.values() if r.published and (not r.has_lead or r.score == 7)}
        assert len(must) == 15
        assert must <= sample

    def test_at_least_15_published_events(self) -> None:
        rows = _by_id(_population())
        sample = sample_cases(list(rows.values()), seed=1)

        assert sum(1 for i in sample if rows[i].published and rows[i].is_event) >= 15

    def test_skipped_by_score_split_evenly_between_sources(self) -> None:
        rows = _by_id(_population())
        sample = sample_cases(list(rows.values()), seed=1)
        skipped = [rows[i] for i in sample if not rows[i].published]

        assert Counter(_bucket(c) for c in skipped) == {"4": 23, "3": 20, "0-2": 17}
        for bucket in ("4", "3", "0-2"):
            per_source = Counter(c.prefix for c in skipped if _bucket(c) == bucket)
            assert abs(per_source["rz24"] - per_source["rzn"]) <= 1

    def test_every_skipped_event_is_in(self) -> None:
        rows = _by_id(_population())
        sample = set(sample_cases(list(rows.values()), seed=1))

        skipped_events = {r.id for r in rows.values() if not r.published and r.is_event}
        assert len(skipped_events) == 5
        assert skipped_events <= sample

    def test_order_is_shuffled_so_the_stratum_does_not_show(self) -> None:
        rows = _by_id(_population())
        sample = sample_cases(list(rows.values()), seed=1)

        first_half = [rows[i].published for i in sample[:50]]
        assert 0 < sum(first_half) < 40

    def test_same_seed_gives_the_same_set_in_the_same_order(self) -> None:
        population = _population()

        assert sample_cases(population, seed=7) == sample_cases(list(reversed(population)), seed=7)
        assert sample_cases(population, seed=7) != sample_cases(population, seed=8)

    def test_a_short_cell_is_filled_from_the_other_source(self) -> None:
        rows = [r for r in _population() if not (r.prefix == "rzn" and r.score == 3)]
        by_id = _by_id(rows)

        sample = sample_cases(rows, seed=1)

        skipped = [by_id[i] for i in sample if not by_id[i].published]
        skipped_3 = [c for c in skipped if _bucket(c) == "3"]
        assert len(skipped_3) == 20
        assert {c.prefix for c in skipped_3} == {"rz24"}

    @pytest.mark.parametrize("published", [True, False])
    def test_a_small_population_is_taken_whole(self, published: bool) -> None:
        rows = [_candidate(i, "rzn", published=published, score=3) for i in range(5)]

        assert sorted(sample_cases(rows, seed=1)) == sorted(r.id for r in rows)

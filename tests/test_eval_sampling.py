"""The eval set's stratified sample (#55): 40 Published and 60 Skipped cases."""

from collections import Counter

import pytest

from rz_flow.evals.models import EvalCandidate
from rz_flow.evals.sampling import sample_cases


def _candidate(
    n: int,
    prefix: str,
    *,
    posted: bool,
    score: float,
    is_event: bool = False,
    has_lead: bool = True,
) -> EvalCandidate:
    return EvalCandidate(
        id=f"{prefix}/{'p' if posted else 's'}{score:g}-{'e' if is_event else 'n'}-{n:03d}",
        posted=posted,
        score=score,
        is_event=is_event,
        has_lead=has_lead,
    )


def _population() -> list[EvalCandidate]:
    """Shaped like production on 2026-12-12: few Published, many Skipped, bimodal scores."""
    rows: list[EvalCandidate] = []
    # Published rz24: 12 without a lead, 1 scored 7, events among the rest
    rows += [_candidate(i, "rz24", posted=True, score=8, has_lead=False) for i in range(12)]
    rows += [_candidate(0, "rz24", posted=True, score=7)]
    rows += [_candidate(i, "rz24", posted=True, score=8, is_event=True) for i in range(20)]
    rows += [_candidate(i, "rz24", posted=True, score=9) for i in range(15)]
    # Published rzn: 2 scored 7, events and others
    rows += [_candidate(i, "rzn", posted=True, score=7) for i in range(2)]
    rows += [_candidate(i, "rzn", posted=True, score=8, is_event=True) for i in range(25)]
    rows += [_candidate(i, "rzn", posted=True, score=9) for i in range(30)]
    # Skipped: 5 events, then plenty per score and Source
    rows += [_candidate(i, "rz24", posted=False, score=4, is_event=True) for i in range(3)]
    rows += [_candidate(i, "rzn", posted=False, score=2, is_event=True) for i in range(2)]
    for prefix in ("rz24", "rzn"):
        for score in (4, 3, 2, 1, 0):
            rows += [_candidate(i, prefix, posted=False, score=score) for i in range(80)]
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
        published = sum(_by_id(_population())[i].posted for i in sample)
        assert published == 40

    def test_published_split_between_sources(self) -> None:
        rows = _by_id(_population())
        sample = sample_cases(list(rows.values()), seed=1)

        published = Counter(rows[i].prefix for i in sample if rows[i].posted)

        assert published == {"rz24": 17, "rzn": 23}

    def test_every_published_case_without_a_lead_or_scored_7_is_in(self) -> None:
        rows = _by_id(_population())
        sample = set(sample_cases(list(rows.values()), seed=1))

        must = {r.id for r in rows.values() if r.posted and (not r.has_lead or r.score == 7)}
        assert len(must) == 15
        assert must <= sample

    def test_at_least_15_published_events(self) -> None:
        rows = _by_id(_population())
        sample = sample_cases(list(rows.values()), seed=1)

        assert sum(1 for i in sample if rows[i].posted and rows[i].is_event) >= 15

    def test_skipped_by_score_split_evenly_between_sources(self) -> None:
        rows = _by_id(_population())
        sample = sample_cases(list(rows.values()), seed=1)
        skipped = [rows[i] for i in sample if not rows[i].posted]

        assert Counter(_bucket(c) for c in skipped) == {"4": 23, "3": 20, "0-2": 17}
        for bucket in ("4", "3", "0-2"):
            per_source = Counter(c.prefix for c in skipped if _bucket(c) == bucket)
            assert abs(per_source["rz24"] - per_source["rzn"]) <= 1

    def test_every_skipped_event_is_in(self) -> None:
        rows = _by_id(_population())
        sample = set(sample_cases(list(rows.values()), seed=1))

        skipped_events = {r.id for r in rows.values() if not r.posted and r.is_event}
        assert len(skipped_events) == 5
        assert skipped_events <= sample

    def test_order_is_shuffled_so_the_stratum_does_not_show(self) -> None:
        rows = _by_id(_population())
        sample = sample_cases(list(rows.values()), seed=1)

        first_half = [rows[i].posted for i in sample[:50]]
        assert 0 < sum(first_half) < 40

    def test_same_seed_gives_the_same_set_in_the_same_order(self) -> None:
        population = _population()

        assert sample_cases(population, seed=7) == sample_cases(list(reversed(population)), seed=7)
        assert sample_cases(population, seed=7) != sample_cases(population, seed=8)

    def test_a_short_cell_is_filled_from_the_other_source(self) -> None:
        rows = [r for r in _population() if not (r.prefix == "rzn" and r.score == 3)]
        by_id = _by_id(rows)

        sample = sample_cases(rows, seed=1)

        skipped = [by_id[i] for i in sample if not by_id[i].posted]
        skipped_3 = [c for c in skipped if _bucket(c) == "3"]
        assert len(skipped_3) == 20
        assert {c.prefix for c in skipped_3} == {"rz24"}

    @pytest.mark.parametrize("posted", [True, False])
    def test_a_small_population_is_taken_whole(self, posted: bool) -> None:
        rows = [_candidate(i, "rzn", posted=posted, score=3) for i in range(5)]

        assert sorted(sample_cases(rows, seed=1)) == sorted(r.id for r in rows)


class TestReplacementAndCaps:
    def test_dropping_a_drawn_case_swaps_in_one_from_the_same_stratum(self) -> None:
        """An excluded case (page gone) is replaced without redrawing the rest."""
        rows = _by_id(_population())
        before = sample_cases(list(rows.values()), seed=1)
        dropped = next(i for i in before if not rows[i].posted and _bucket(rows[i]) == "3")

        after = sample_cases([r for r in rows.values() if r.id != dropped], seed=1)

        [added] = set(after) - set(before)
        assert set(before) - set(after) == {dropped}
        assert not rows[added].posted
        assert _bucket(rows[added]) == "3"
        assert rows[added].prefix == rows[dropped].prefix

    def test_rows_that_must_go_in_never_push_a_source_past_its_quota(self) -> None:
        rows = [r for r in _population() if r.prefix != "rz24" or not r.posted]
        rows += [_candidate(i, "rz24", posted=True, score=8, has_lead=False) for i in range(25)]
        by_id = _by_id(rows)

        sample = sample_cases(rows, seed=1)

        published = Counter(by_id[i].prefix for i in sample if by_id[i].posted)
        assert published == {"rz24": 17, "rzn": 23}

    def test_a_skipped_event_without_a_score_is_left_out(self) -> None:
        rows = [
            *_population(),
            EvalCandidate(id="rzn/x", posted=False, score=None, is_event=True, has_lead=True),
        ]

        sample = sample_cases(rows, seed=1)

        assert "rzn/x" not in sample
        assert len(sample) == 100

    def test_skipped_rows_without_a_lead_keep_their_share_of_a_cell(self) -> None:
        rows = [r for r in _population() if not (r.prefix == "rz24" and r.score == 3)]
        rows += [_candidate(i, "rz24", posted=False, score=3, has_lead=False) for i in range(40)]
        rows += [_candidate(i + 100, "rz24", posted=False, score=3) for i in range(40)]
        by_id = _by_id(rows)

        sample = sample_cases(rows, seed=1)

        cell = [
            by_id[i]
            for i in sample
            if by_id[i].prefix == "rz24" and not by_id[i].posted and _bucket(by_id[i]) == "3"
        ]
        assert len(cell) == 10
        assert sum(not c.has_lead for c in cell) == 5

    def test_a_half_case_of_natural_share_rounds_up(self) -> None:
        """Score 0–2 takes 17 (8 + 9); with half the rows lacking a lead, 9 → 4.5 → 5."""
        rows = [r for r in _population() if r.posted or _bucket(r) != "0-2"]
        for prefix in ("rz24", "rzn"):
            rows += [
                _candidate(i, prefix, posted=False, score=1, has_lead=False) for i in range(40)
            ]
            rows += [_candidate(i + 100, prefix, posted=False, score=1) for i in range(40)]
        by_id = _by_id(rows)

        sample = sample_cases(rows, seed=1)

        low = [by_id[i] for i in sample if not by_id[i].posted and _bucket(by_id[i]) == "0-2"]
        without_lead = sorted(
            sum(1 for c in low if c.prefix == prefix and not c.has_lead)
            for prefix in ("rz24", "rzn")
        )
        assert without_lead == [4, 5]

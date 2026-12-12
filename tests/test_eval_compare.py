"""Comparing two eval Runs against the labels."""

from datetime import UTC, date, datetime

import pytest

from rz_flow.evals.compare import compare_runs, compute_metrics
from rz_flow.evals.labels import Label, Worth
from rz_flow.evals.models import EvalCase, EvalInput, EvalResult, EvalRun
from rz_flow.models import Category

_D1, _D2 = date(2026, 11, 7), date(2026, 11, 8)


def _result(
    case_id: str,
    publish: bool | None,
    *,
    run_id: str = "A",
    is_event: bool = False,
    start: date | None = None,
    end: date | None = None,
) -> EvalResult:
    answered = publish is not None
    return EvalResult(
        run=EvalRun(
            run_id=run_id,
            model="m",
            eval_input=EvalInput.LEAD,
            min_score=7.0,
            started_at=datetime(2026, 12, 13, tzinfo=UTC),
        ),
        case_id=case_id,
        is_interesting=publish if answered else None,
        score=(8.0 if publish else 3.0) if answered else None,
        is_event=is_event if answered else None,
        event_start=start,
        event_end=end,
        ua_title=f"UA {run_id} {case_id}" if answered else None,
        ua_summary=f"Опис {run_id} {case_id}" if answered else None,
        error=None if answered else "boom",
    )


def _label(
    case_id: str,
    worth: Worth,
    is_event: bool = False,
    start: date | None = None,
    end: date | None = None,
) -> Label:
    return Label(id=case_id, worth=worth, is_event=is_event, event_start=start, event_end=end)


def _case(case_id: str) -> EvalCase:
    return EvalCase(
        id=case_id,
        url=f"https://example.pl/{case_id}",
        category=Category.WIADOMOSCI,
        title_pl=f"Tytuł {case_id}",
        summary_pl="",
        body_pl=None,
        judged_at=datetime(2026, 11, 4, tzinfo=UTC),
    )


# Labels: 4 worth posting, 3 not, 1 unsure, 1 unlabelled (e9)
_LABELS = {
    label.id: label
    for label in [
        _label("e1", Worth.YES, True, _D1, _D2),
        _label("e2", Worth.YES, True, _D1),
        _label("e3", Worth.YES),
        _label("e4", Worth.YES),
        _label("e5", Worth.NO),
        _label("e6", Worth.NO, True),
        _label("e7", Worth.NO),
        _label("e8", Worth.UNSURE),
    ]
}

# A publishes e1 e2 e3 e5 e8: TP 3 (e1 e2 e3), FP 1 (e5), FN 1 (e4), TN 2 (e6 e7)
_RUN_A = {
    r.case_id: r
    for r in [
        _result("e1", True, is_event=True, start=_D1, end=_D2),
        _result("e2", True, is_event=True, start=_D2),
        _result("e3", True),
        _result("e4", False),
        _result("e5", True),
        _result("e6", False, is_event=True),
        _result("e7", False),
        _result("e8", True),
        _result("e9", True),
    ]
}


class TestComputeMetrics:
    def test_precision_and_recall_of_publish_over_yes_no_labels(self) -> None:
        metrics = compute_metrics(_RUN_A, _LABELS, set(_RUN_A))

        assert (metrics.tp, metrics.fp, metrics.fn, metrics.tn) == (3, 1, 1, 2)
        assert metrics.precision == pytest.approx(0.75)
        assert metrics.recall == pytest.approx(0.75)

    def test_is_event_accuracy_over_every_labelled_case(self) -> None:
        metrics = compute_metrics(_RUN_A, _LABELS, set(_RUN_A))

        # 8 labelled cases (unsure included); all is_event answers match
        assert (metrics.event_correct, metrics.event_cases) == (8, 8)

    def test_event_date_exact_match_over_labelled_events(self) -> None:
        metrics = compute_metrics(_RUN_A, _LABELS, set(_RUN_A))

        # e1 matches; e2 has the wrong day; e6 has no date on both sides
        assert (metrics.date_exact, metrics.date_cases) == (2, 3)

    def test_only_the_cases_given_are_counted(self) -> None:
        metrics = compute_metrics(_RUN_A, _LABELS, {"e1", "e5"})

        assert (metrics.tp, metrics.fp, metrics.fn, metrics.tn) == (1, 1, 0, 0)

    def test_no_publish_answer_means_no_precision(self) -> None:
        metrics = compute_metrics({"e4": _result("e4", False)}, _LABELS, {"e4"})

        assert metrics.precision is None
        assert metrics.recall == 0.0


def _run_b() -> dict[str, EvalResult]:
    """B drops the false positive e5, keeps the rest as A, and fails on e3."""
    results = {
        k: v.model_copy(
            update={
                "run": v.run.model_copy(update={"run_id": "B"}),
                "ua_title": f"UA B {k}",
                "ua_summary": f"Опис B {k}",
            }
        )
        for k, v in _RUN_A.items()
    }
    results["e5"] = _result("e5", False, run_id="B")
    results["e3"] = _result("e3", None, run_id="B")
    return results


class TestCompareRuns:
    def _report(self, a: dict[str, EvalResult], b: dict[str, EvalResult]) -> str:
        cases = {i: _case(i) for i in set(a) | set(b)}
        return compare_runs("A", a, "B", b, _LABELS, cases, samples=3)

    def test_only_cases_answered_in_both_runs_are_compared(self) -> None:
        report = self._report(_RUN_A, _run_b())

        assert "Cases answered in both: 8 of 9" in report
        # Without e3: A has TP 2 FP 1 → 0.67; B has TP 2 FP 0 → 1.00
        assert "Precision (publish)  0.67 (2/3)" in report
        assert "1.00 (2/2)" in report

    def test_lower_precision_than_the_baseline_is_flagged(self) -> None:
        report = self._report(_run_b(), _RUN_A)

        assert "⚠️" in report
        assert "below the baseline" in report

    def test_equal_or_higher_precision_passes(self) -> None:
        report = self._report(_RUN_A, _run_b())

        assert "⚠️" not in report

    def test_decisions_that_differ_are_listed_with_their_label(self) -> None:
        report = self._report(_RUN_A, _run_b())

        assert "e5  label no  A publish  B skip" in report
        assert "e1  label" not in report

    def test_summaries_are_shown_side_by_side(self) -> None:
        report = self._report(_RUN_A, _run_b())

        shown = [line for line in report.splitlines() if line.startswith("── ")]
        assert len(shown) == 3
        first = shown[0].split()[1]
        assert f"A: UA A {first}" in report
        assert f"B: UA B {first}" in report
        assert f"Опис B {first}" in report

    @pytest.mark.parametrize("silent", ["A", "B"])
    def test_a_run_that_never_publishes_cannot_be_judged_on_precision(self, silent: str) -> None:
        never = {
            k: _result(k, False, run_id=silent, is_event=v.is_event or False)
            for k, v in _RUN_A.items()
        }
        a, b = (never, _run_b()) if silent == "A" else (_RUN_A, never)

        report = self._report(a, b)

        assert "✓" not in report
        assert "⚠️ Precision cannot be compared" in report
        assert f"{silent} publishes no case" in report

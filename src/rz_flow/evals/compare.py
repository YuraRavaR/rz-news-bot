"""Comparing two eval Runs against the labels, offline (no Gemini).

Only cases answered in both Runs count, so a Run cut short by the daily quota is
compared on the cases it reached. The primary metric is the precision of "publish":
a junk Post is worse than a missed one, so the second Run must not fall below the
first (the baseline). Recall, ``is_event`` accuracy and exact Event dates are shown
next to it and never decide. With about 40 "publish" cases, a difference of 2–3
Posts is noise. About 20 summaries are printed side by side for a review by eye.
"""

import random
from dataclasses import dataclass

from rz_flow.evals.labels import Label, Worth
from rz_flow.evals.models import EvalCase, EvalResult


@dataclass(frozen=True)
class Metrics:
    """One Run's answers against the labels, over a given set of cases."""

    tp: int
    fp: int
    fn: int
    tn: int
    # Labelled cases (unsure included) and how many got is_event right
    event_cases: int
    event_correct: int
    # Cases labelled as events, and how many got the exact Event date (none = none)
    date_cases: int
    date_exact: int

    @property
    def precision(self) -> float | None:
        published = self.tp + self.fp
        return self.tp / published if published else None

    @property
    def recall(self) -> float | None:
        worth = self.tp + self.fn
        return self.tp / worth if worth else None

    @property
    def event_accuracy(self) -> float | None:
        return self.event_correct / self.event_cases if self.event_cases else None

    @property
    def date_accuracy(self) -> float | None:
        return self.date_exact / self.date_cases if self.date_cases else None


def compute_metrics(
    results: dict[str, EvalResult], labels: dict[str, Label], case_ids: set[str]
) -> Metrics:
    """Metrics over ``case_ids``: those answered and labelled; "unsure" is left out of
    precision and recall.
    """
    tp = fp = fn = tn = 0
    event_cases = event_correct = date_cases = date_exact = 0
    for case_id in sorted(case_ids):
        result, label = results.get(case_id), labels.get(case_id)
        if result is None or label is None or result.publish is None:
            continue
        if label.worth is not Worth.UNSURE:
            worth = label.worth is Worth.YES
            if result.publish:
                tp, fp = tp + worth, fp + (not worth)
            else:
                fn, tn = fn + worth, tn + (not worth)
        event_cases += 1
        event_correct += result.is_event == label.is_event
        if label.is_event:
            date_cases += 1
            date_exact += (result.event_start, result.event_end) == (
                label.event_start,
                label.event_end,
            )
    return Metrics(tp, fp, fn, tn, event_cases, event_correct, date_cases, date_exact)


def _ratio(value: float | None, numerator: int, denominator: int) -> str:
    return "—" if value is None else f"{value:.2f} ({numerator}/{denominator})"


def _rows(m: Metrics) -> list[str]:
    return [
        _ratio(m.precision, m.tp, m.tp + m.fp),
        _ratio(m.recall, m.tp, m.tp + m.fn),
        _ratio(m.event_accuracy, m.event_correct, m.event_cases),
        _ratio(m.date_accuracy, m.date_exact, m.date_cases),
    ]


_ROW_NAMES = ("Precision (publish)", "Recall", "is_event accuracy", "Event date exact")


def _precision_verdict(a: Metrics, b: Metrics) -> str:
    """The primary metric's verdict: B must not fall below the baseline A."""
    if a.precision is None or b.precision is None:
        silent = [name for name, m in (("A", a), ("B", b)) if m.precision is None]
        verb = "publishes" if len(silent) == 1 else "publish"
        return (
            f"⚠️ Precision cannot be compared: {' and '.join(silent)} {verb} "
            "no case labelled yes or no"
        )
    if b.precision < a.precision:
        return "⚠️ B's precision is below the baseline"
    return "✓ B's precision is not below the baseline"


def _decision(result: EvalResult) -> str:
    return "publish" if result.publish else "skip"


# Fixed, so the same two Runs always show the same summaries
_SUMMARY_SEED = 0


def _summary_cases(
    a: dict[str, EvalResult], b: dict[str, EvalResult], common: list[str], samples: int
) -> list[str]:
    """Cases for the review by eye: ones either Run would post first, then any."""
    rng = random.Random(_SUMMARY_SEED)
    posted = [i for i in common if a[i].publish or b[i].publish]
    rest = [i for i in common if i not in set(posted)]
    picked = rng.sample(posted, min(samples, len(posted)))
    picked += rng.sample(rest, min(samples - len(picked), len(rest)))
    return sorted(picked)


def compare_runs(
    run_a: str,
    a: dict[str, EvalResult],
    run_b: str,
    b: dict[str, EvalResult],
    labels: dict[str, Label],
    cases: dict[str, EvalCase],
    samples: int = 20,
) -> str:
    """The comparison of Run B against the baseline Run A, as text."""
    every = set(a) | set(b)
    common = sorted(
        i
        for i in every
        if i in a and i in b and a[i].publish is not None and b[i].publish is not None
    )
    in_common = set(common)
    labelled = [labels[i] for i in common if i in labels]
    metrics_a = compute_metrics(a, labels, in_common)
    metrics_b = compute_metrics(b, labels, in_common)

    lines = [
        f"A (baseline): {run_a}",
        f"B: {run_b}",
        f"Cases answered in both: {len(common)} of {len(every)}; "
        f"labelled yes/no {sum(lbl.worth is not Worth.UNSURE for lbl in labelled)}, "
        f"unsure {sum(lbl.worth is Worth.UNSURE for lbl in labelled)}, "
        f"unlabelled {len(common) - len(labelled)}",
        "",
        f"{'':<20} {'A':<16} B",
    ]
    for name, value_a, value_b in zip(_ROW_NAMES, _rows(metrics_a), _rows(metrics_b), strict=True):
        lines.append(f"{name:<20} {value_a:<16} {value_b}")
    lines.append("")

    lines.append(_precision_verdict(metrics_a, metrics_b))
    lines.append("With about 40 publish cases, a difference of 2–3 Posts is noise.")

    differ = [i for i in common if a[i].publish != b[i].publish]
    lines += ["", f"Decisions that differ ({len(differ)}):"]
    for case_id in differ:
        label = labels.get(case_id)
        worth = label.worth.value if label else "—"
        lines.append(
            f"  {case_id}  label {worth}  A {_decision(a[case_id])}  B {_decision(b[case_id])}"
        )

    shown = _summary_cases(a, b, common, samples)
    lines += ["", f"Summaries side by side ({len(shown)}):"]
    for case_id in shown:
        case = cases.get(case_id)
        lines += [
            "",
            f"── {case_id} · {case.title_pl if case else ''}",
            f"A: {a[case_id].ua_title}",
            f"   {a[case_id].ua_summary}",
            f"B: {b[case_id].ua_title}",
            f"   {b[case_id].ua_summary}",
        ]
    return "\n".join(lines)

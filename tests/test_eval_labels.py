"""Labelling the eval set by hand: blind, resumable, one JSON line per case."""

import json
import pathlib
from datetime import UTC, date, datetime

import pytest

from rz_flow.evals.labels import Label, Worth, label_cases, read_labels
from rz_flow.evals.models import EvalCase
from rz_flow.models import Category


def _case(case_id: str, body: str | None = "Treść artykułu.") -> EvalCase:
    return EvalCase(
        id=case_id,
        url=f"https://rzeszow-news.pl/{case_id}/",
        category=Category.WIADOMOSCI,
        title_pl=f"Tytuł {case_id}",
        summary_pl=f"Lead {case_id}",
        body_pl=body,
        judged_at=datetime(2026, 11, 4, 9, 0, tzinfo=UTC),
    )


class _Terminal:
    """Scripted answers in, everything shown collected."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.shown: list[str] = []
        self.prompts: list[str] = []

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def show(self, text: str) -> None:
        self.shown.append(text)

    @property
    def screen(self) -> str:
        return "\n".join(self.shown)


def _run(cases: list[EvalCase], path: pathlib.Path, answers: list[str]) -> tuple[int, _Terminal]:
    terminal = _Terminal(answers)
    count = label_cases(cases, path, ask=terminal.ask, show=terminal.show)
    return count, terminal


def _lines(path: pathlib.Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_answer_becomes_one_json_line(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "labels.jsonl"

    count, _ = _run(
        [_case("a"), _case("b"), _case("c")],
        path,
        ["y", "y", "2026-11-07", "2026-11-08", "n", "n", "u", "y", "2026-11-06", ""],
    )

    assert count == 3
    assert _lines(path) == [
        {
            "id": "a",
            "worth": "yes",
            "is_event": True,
            "event_start": "2026-11-07",
            "event_end": "2026-11-08",
        },
        {"id": "b", "worth": "no", "is_event": False, "event_start": None, "event_end": None},
        {
            "id": "c",
            "worth": "unsure",
            "is_event": True,
            "event_start": "2026-11-06",
            "event_end": None,
        },
    ]


def test_an_event_without_a_date_has_none(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "labels.jsonl"

    _run([_case("a")], path, ["y", "y", ""])

    assert read_labels(path)["a"] == Label(
        id="a", worth=Worth.YES, is_event=True, event_start=None, event_end=None
    )


def test_a_last_day_equal_to_the_first_is_a_single_day(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "labels.jsonl"

    _run([_case("a")], path, ["y", "y", "2026-11-07", "2026-11-07"])

    assert read_labels(path)["a"].event_end is None


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (["maybe", "Y", "n"], Label(id="a", worth=Worth.YES, is_event=False)),
        (["n", "", "n"], Label(id="a", worth=Worth.NO, is_event=False)),
        (
            ["y", "y", "7 listopada", "2026-11-07", "2026-11-01", "2026-11-09"],
            Label(
                id="a",
                worth=Worth.YES,
                is_event=True,
                event_start=date(2026, 11, 7),
                event_end=date(2026, 11, 9),
            ),
        ),
    ],
    ids=["bad-worth", "empty-event-answer", "bad-dates"],
)
def test_an_invalid_answer_is_asked_again(
    tmp_path: pathlib.Path, answers: list[str], expected: Label
) -> None:
    path = tmp_path / "labels.jsonl"

    _run([_case("a")], path, answers)

    assert read_labels(path)["a"] == expected


def test_labelled_cases_are_skipped_so_a_session_resumes(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "labels.jsonl"
    _run([_case("a"), _case("b")], path, ["n", "n"])

    count, terminal = _run([_case("a"), _case("b")], path, ["y", "n"])

    assert count == 1
    assert "Tytuł a" not in terminal.screen
    assert list(read_labels(path)) == ["a", "b"]


@pytest.mark.parametrize("stop", [["q"], []], ids=["q", "end-of-input"])
def test_quitting_keeps_what_was_answered(tmp_path: pathlib.Path, stop: list[str]) -> None:
    path = tmp_path / "labels.jsonl"

    count, _ = _run([_case("a"), _case("b")], path, ["n", "n", *stop])

    assert count == 1
    assert list(read_labels(path)) == ["a"]


def test_the_labeller_sees_title_full_text_link_and_date(tmp_path: pathlib.Path) -> None:
    _, terminal = _run([_case("a")], tmp_path / "labels.jsonl", ["n", "n"])

    for text in ("Tytuł a", "Treść artykułu.", "https://rzeszow-news.pl/a/"):
        assert text in terminal.screen
    assert "2026-11-04" in terminal.screen
    assert "1/1" in terminal.screen


def test_a_full_text_that_opens_with_the_lead_takes_its_place(tmp_path: pathlib.Path) -> None:
    """The listed lead is usually the start of the full text: it is shown once."""
    case = _case("a", body="Lead a, a potem dalej.\n\nDrugi akapit.")

    _, terminal = _run([case], tmp_path / "labels.jsonl", ["n", "n"])

    assert terminal.screen.count("Lead a") == 1


def test_a_lead_that_differs_only_in_its_dash_is_shown_once(tmp_path: pathlib.Path) -> None:
    """rzeszow-news.pl lists the lead with "-" where the page has "–" or "—"."""
    case = EvalCase(
        **_case("a").model_dump(exclude={"summary_pl", "body_pl"}),
        summary_pl="Miliardy złotych - taką kwotą — dysponuje NFZ",
        body_pl="Miliardy złotych – taką kwotą - dysponuje NFZ w tym roku.",
    )

    _, terminal = _run([case], tmp_path / "labels.jsonl", ["n", "n"])

    assert terminal.screen.count("Miliardy złotych") == 1


def test_a_lead_the_full_text_lacks_is_shown_too(tmp_path: pathlib.Path) -> None:
    """The labeller sees what the AI saw in a lead eval Run."""
    _, terminal = _run([_case("a")], tmp_path / "labels.jsonl", ["n", "n"])

    assert terminal.screen.index("Lead a") < terminal.screen.index("Treść artykułu.")


def test_without_a_body_the_lead_is_shown(tmp_path: pathlib.Path) -> None:
    _, terminal = _run([_case("a", body=None)], tmp_path / "labels.jsonl", ["n", "n"])

    assert "Lead a" in terminal.screen


def test_a_case_without_a_lead_or_body_says_so(tmp_path: pathlib.Path) -> None:
    case = _case("a", body=None).model_copy(update={"summary_pl": ""})

    _, terminal = _run([case], tmp_path / "labels.jsonl", ["n", "n"])

    assert "(no full text and no lead)" in terminal.screen


def test_no_labels_file_means_no_labels(tmp_path: pathlib.Path) -> None:
    assert read_labels(tmp_path / "labels.jsonl") == {}


def test_progress_counts_labelled_cases_from_earlier_sessions(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "labels.jsonl"
    _run([_case("a"), _case("b")], path, ["n", "n"])

    _, terminal = _run([_case("a"), _case("b")], path, ["n", "n"])

    assert "2/2" in terminal.screen

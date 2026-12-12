"""Labels made by hand for the eval set, and the labeller that asks for them.

Labelling is blind: the labeller sees the title, the full text (the lead when there is
none; the lead is the full text's start), the link and the day the Article was judged
(relative dates resolve against it), never the AI's answer. Every answer is appended
to ``evals/labels.jsonl`` at once, so a session can stop and resume. The file holds
IDs and labels only, no Article text.
"""

import json
from collections.abc import Callable
from datetime import date
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

from rz_flow.evals.models import EvalCase


class Worth(StrEnum):
    """Is the Article worth posting in the Main channel?"""

    YES = "yes"
    NO = "no"
    # Left out of the metrics
    UNSURE = "unsure"


class Label(BaseModel):
    """One case labelled by hand."""

    id: str
    worth: Worth
    is_event: bool
    # The Event date as the labeller read it; a single-day event has no end
    event_start: date | None = None
    event_end: date | None = None


_WORTH_ANSWERS = {"y": Worth.YES, "n": Worth.NO, "u": Worth.UNSURE}
_QUIT = "q"


class _Quit(Exception):
    pass


def read_labels(path: Path) -> dict[str, Label]:
    """Every label in the file, by case ID; a later line for a case wins."""
    if not path.exists():
        return {}
    labels: dict[str, Label] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            label = Label.model_validate_json(line)
            labels[label.id] = label
    return labels


def _append(path: Path, label: Label) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(label.model_dump(mode="json"), ensure_ascii=False) + "\n")


def _show_case(case: EvalCase, number: int, total: int, show: Callable[[str], None]) -> None:
    show("")
    show(f"══════ {number}/{total} · {case.id} · {case.judged_at.date().isoformat()} ══════")
    show(case.title_pl)
    show("")
    # The lead is the start of the full text, so it is shown only without one
    show(case.body_pl or case.summary_pl or "(немає ні тексту, ні ліду)")
    show("")
    show(case.url)


def _ask_until[T](ask: Callable[[str], str], prompt: str, parse: Callable[[str], T]) -> T:
    """Ask until ``parse`` accepts the answer; ``q`` or the end of input stops the session."""
    while True:
        try:
            answer = ask(prompt).strip()
        except EOFError:
            raise _Quit from None
        if answer.lower() == _QUIT:
            raise _Quit
        try:
            return parse(answer)
        except ValueError:
            continue


def _parse_worth(answer: str) -> Worth:
    try:
        return _WORTH_ANSWERS[answer.lower()]
    except KeyError:
        raise ValueError(f"not y/n/u: {answer!r}") from None


def _parse_yes_no(answer: str) -> bool:
    if answer.lower() not in ("y", "n"):
        raise ValueError(f"not y/n: {answer!r}")
    return answer.lower() == "y"


def _parse_optional_date(answer: str) -> date | None:
    return date.fromisoformat(answer) if answer else None


def _ask_label(case: EvalCase, ask: Callable[[str], str]) -> Label:
    worth = _ask_until(ask, "Варто публікувати? [y/n/u, q — вийти]: ", _parse_worth)
    is_event = _ask_until(ask, "Це подія? [y/n]: ", _parse_yes_no)
    if not is_event:
        return Label(id=case.id, worth=worth, is_event=False)
    start = _ask_until(ask, "Перший день (YYYY-MM-DD, Enter — без дати): ", _parse_optional_date)
    if start is None:
        return Label(id=case.id, worth=worth, is_event=True)

    def parse_end(answer: str) -> date | None:
        end = _parse_optional_date(answer)
        if end is not None and end < start:
            raise ValueError("the last day is before the first")
        return None if end == start else end

    end = _ask_until(ask, "Останній день (YYYY-MM-DD, Enter — один день): ", parse_end)
    return Label(id=case.id, worth=worth, is_event=True, event_start=start, event_end=end)


def label_cases(
    cases: list[EvalCase],
    labels_path: Path,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> int:
    """Ask for a label for every case not labelled yet, in the set's order, appending
    each one at once. Stops at ``q`` or the end of input. Returns how many were
    labelled in this session.
    """
    labelled = set(read_labels(labels_path))
    total = len(cases)
    count = 0
    for number, case in enumerate(cases, start=1):
        if case.id in labelled:
            continue
        _show_case(case, number, total, show)
        try:
            label = _ask_label(case, ask)
        except _Quit:
            break
        _append(labels_path, label)
        count += 1
    return count

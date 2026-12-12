"""The labeller in a browser: a local page, every answer appended to the labels file."""

import pathlib
import threading
from collections.abc import Iterator
from datetime import UTC, date, datetime

import httpx
import pytest

from rz_flow.evals.label_web import make_server
from rz_flow.evals.labels import Label, Worth, read_labels
from rz_flow.evals.models import EvalCase
from rz_flow.models import Category


def _case(case_id: str, title: str | None = None, body: str | None = None) -> EvalCase:
    return EvalCase(
        id=case_id,
        url=f"https://rzeszow-news.pl/{case_id}/",
        category=Category.WIADOMOSCI,
        title_pl=title or f"Tytuł {case_id}",
        summary_pl=f"Lead {case_id}",
        body_pl=body,
        judged_at=datetime(2026, 11, 4, 9, 0, tzinfo=UTC),
    )


@pytest.fixture
def labels_path(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "evals" / "labels.jsonl"


def _serve(cases: list[EvalCase], labels_path: pathlib.Path) -> Iterator[httpx.Client]:
    server = make_server(cases, labels_path, port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    host, port = server.server_address[:2]
    try:
        with httpx.Client(base_url=f"http://{host!s}:{port}") as client:
            yield client
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def client(labels_path: pathlib.Path) -> Iterator[httpx.Client]:
    cases = [
        _case("rzn/a", body="Lead rzn/a\n\nDruga część."),
        _case("rz24/b", title="Koncert </script><script>alert(1)</script>"),
    ]
    yield from _serve(cases, labels_path)


def test_the_page_shows_every_case_blind(client: httpx.Client) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Druga część." in response.text
    assert "https://rzeszow-news.pl/rzn/a/" in response.text
    assert "2026-11-04" in response.text


def test_site_text_cannot_close_the_pages_script(client: httpx.Client) -> None:
    page = client.get("/").text

    assert "<script>alert(1)" not in page


def test_an_answer_is_appended_to_the_labels_file(
    client: httpx.Client, labels_path: pathlib.Path
) -> None:
    response = client.post(
        "/labels",
        json={
            "id": "rzn/a",
            "worth": "yes",
            "is_event": True,
            "event_start": "2026-11-08",
            "event_end": "2026-11-09",
        },
    )

    assert response.status_code == 200
    assert read_labels(labels_path) == {
        "rzn/a": Label(
            id="rzn/a",
            worth=Worth.YES,
            is_event=True,
            event_start=date(2026, 11, 8),
            event_end=date(2026, 11, 9),
        )
    }


def test_a_second_answer_for_a_case_replaces_the_first(
    client: httpx.Client, labels_path: pathlib.Path
) -> None:
    client.post("/labels", json={"id": "rzn/a", "worth": "yes", "is_event": False})
    client.post("/labels", json={"id": "rzn/a", "worth": "unsure", "is_event": False})

    assert read_labels(labels_path)["rzn/a"].worth is Worth.UNSURE


def test_the_page_carries_the_labels_saved_so_far(client: httpx.Client) -> None:
    client.post("/labels", json={"id": "rz24/b", "worth": "no", "is_event": False})

    page = client.get("/").text

    assert '"rz24/b": {"id": "rz24/b", "worth": "no"' in page


@pytest.mark.parametrize(
    "payload",
    [
        {"id": "rzn/unknown", "worth": "yes", "is_event": False},
        {"id": "rzn/a", "worth": "maybe", "is_event": False},
        {
            "id": "rzn/a",
            "worth": "yes",
            "is_event": True,
            "event_start": "2026-11-09",
            "event_end": "2026-11-08",
        },
    ],
    ids=["not in the set", "bad worth", "last day before the first"],
)
def test_a_bad_answer_is_refused_and_not_written(
    client: httpx.Client, labels_path: pathlib.Path, payload: dict[str, object]
) -> None:
    response = client.post("/labels", json=payload)

    assert response.status_code == 400
    assert read_labels(labels_path) == {}


def test_a_body_that_is_not_json_is_refused(
    client: httpx.Client, labels_path: pathlib.Path
) -> None:
    response = client.post("/labels", content=b"worth=yes")

    assert response.status_code == 400
    assert read_labels(labels_path) == {}


def test_a_single_day_and_a_non_event_keep_no_extra_dates(
    client: httpx.Client, labels_path: pathlib.Path
) -> None:
    client.post(
        "/labels",
        json={
            "id": "rzn/a",
            "worth": "yes",
            "is_event": True,
            "event_start": "2026-11-08",
            "event_end": "2026-11-08",
        },
    )
    client.post(
        "/labels",
        json={"id": "rz24/b", "worth": "no", "is_event": False, "event_start": "2026-11-08"},
    )

    labels = read_labels(labels_path)
    assert labels["rzn/a"].event_end is None
    assert labels["rz24/b"].event_start is None


def test_an_unknown_path_is_not_found(client: httpx.Client) -> None:
    assert client.get("/nothing").status_code == 404
    assert client.post("/nothing", json={}).status_code == 404

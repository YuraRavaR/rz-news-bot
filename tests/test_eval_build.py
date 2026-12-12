"""Building the eval set: sample, fetch each case's body, write the cases file."""

import pathlib
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from rz_flow.evals.build import (
    SetBuildInterruptedError,
    SetExistsError,
    build_set,
    read_case_ids,
)
from rz_flow.evals.models import EvalCandidate
from rz_flow.evals.sampling import sample_cases
from rz_flow.evals.store import TursoEvalStore
from rz_flow.models import AIDecision, Article, Category, CategoryTag, Decision
from rz_flow.storage import TursoStorage
from tests.conftest import FIXTURES_DIR

_RZ24_URL = "https://rzeszow24.info/wiadomosci/spowiedz/4pzNQRy1ASNfHhJmTud2"
_RZN_URL = "https://rzeszow-news.pl/spowiedz-przedswiateczna-w-rzeszowie/"
_GONE_URL = "https://rzeszow-news.pl/usuniety-artykul/"
_BROKEN_URL = "https://rzeszow-news.pl/nowy-wyglad-strony/"


@pytest.fixture
async def store(tmp_path: pathlib.Path) -> AsyncIterator[TursoEvalStore]:
    db = f"file:{tmp_path / 'eval.db'}"
    posts = TursoStorage(database_url=db, auth_token="")
    await posts.init()
    for article_id, url in (
        ("rz24/4pzNQRy1ASNfHhJmTud2", _RZ24_URL),
        ("rzn/spowiedz-przedswiateczna-w-rzeszowie", _RZN_URL),
        ("rzn/usuniety-artykul", _GONE_URL),
        ("rzn/nowy-wyglad-strony", _BROKEN_URL),
    ):
        article = Article(
            id=article_id, url=url, category=Category.WIADOMOSCI, title_pl="T", summary_pl="L"
        )
        decision = AIDecision(
            is_interesting=False,
            is_event=False,
            score=3,
            category_tag=CategoryTag.OTHER,
            ua_title="Т",
            ua_summary="О",
            reason="r",
        )
        await posts.save_decision(article, Decision.SKIPPED, decision)
    await posts.close()
    eval_store = TursoEvalStore(database_url=db, auth_token="")
    await eval_store.init()
    yield eval_store
    await eval_store.close()


def _page(name: str) -> str:
    return (FIXTURES_DIR / "article" / name).read_text(encoding="utf-8")


def _mock_pages(router: respx.MockRouter) -> None:
    router.get(_RZ24_URL).respond(200, text=_page("rzeszow24_article.html"))
    router.get(_RZN_URL).respond(200, text=_page("rzeszow_news_article.html"))
    router.get(_GONE_URL).respond(404, text="<html>404</html>")
    router.get(_BROKEN_URL).respond(200, text="<html><body>Nowa strona</body></html>")


async def _no_sleep(_: float) -> None:
    return None


@respx.mock
async def test_cases_with_a_body_are_written_and_their_bodies_stored(
    store: TursoEvalStore, tmp_path: pathlib.Path
) -> None:
    _mock_pages(respx.mock)
    cases_path = tmp_path / "cases.txt"

    async with httpx.AsyncClient() as client:
        report = await build_set(store, client, cases_path, seed=1, sleep=_no_sleep)

    kept = read_case_ids(cases_path)
    assert sorted(kept) == [
        "rz24/4pzNQRy1ASNfHhJmTud2",
        "rzn/spowiedz-przedswiateczna-w-rzeszowie",
    ]
    assert report.kept == kept
    cases = await store.cases(kept)
    assert all(c.body_pl for c in cases)


@respx.mock
async def test_gone_and_bodiless_pages_are_excluded_with_their_reason(
    store: TursoEvalStore, tmp_path: pathlib.Path
) -> None:
    _mock_pages(respx.mock)

    async with httpx.AsyncClient() as client:
        report = await build_set(store, client, tmp_path / "cases.txt", seed=1, sleep=_no_sleep)

    assert set(report.excluded) == {"rzn/usuniety-artykul", "rzn/nowy-wyglad-strony"}
    assert "404" in report.excluded["rzn/usuniety-artykul"]
    assert report.excluded["rzn/nowy-wyglad-strony"].startswith("no body")
    [gone] = await store.cases(["rzn/usuniety-artykul"])
    assert gone.body_pl is None


@respx.mock
async def test_an_unreachable_page_stops_the_build_without_a_cases_file(
    store: TursoEvalStore, tmp_path: pathlib.Path
) -> None:
    """A passing network fault (or a Cloudflare challenge) must not change the set for
    good: the build stops and is run again.
    """
    _mock_pages(respx.mock)
    unreachable = respx.mock.get(_RZN_URL).mock(side_effect=httpx.ConnectError("refused"))
    cases_path = tmp_path / "cases.txt"

    async with httpx.AsyncClient() as client:
        with pytest.raises(SetBuildInterruptedError, match="ConnectError"):
            await build_set(store, client, cases_path, seed=1, sleep=_no_sleep)

    assert unreachable.call_count == 3
    assert not cases_path.exists()


@respx.mock
async def test_a_blocked_page_stops_the_build(
    store: TursoEvalStore, tmp_path: pathlib.Path
) -> None:
    _mock_pages(respx.mock)
    respx.mock.get(_RZ24_URL).respond(403, text="Just a moment...")

    async with httpx.AsyncClient() as client:
        with pytest.raises(SetBuildInterruptedError, match="403"):
            await build_set(store, client, tmp_path / "cases.txt", seed=1, sleep=_no_sleep)


@respx.mock
async def test_a_stored_body_is_not_fetched_again(
    store: TursoEvalStore, tmp_path: pathlib.Path
) -> None:
    """Running the build again after a stop reuses the bodies it already stored."""
    _mock_pages(respx.mock)
    await store.save_body("rz24/4pzNQRy1ASNfHhJmTud2", "Tekst zapisany wcześniej.")
    rz24_page = respx.mock.get(_RZ24_URL).respond(200, text=_page("rzeszow24_article.html"))

    async with httpx.AsyncClient() as client:
        report = await build_set(store, client, tmp_path / "cases.txt", seed=1, sleep=_no_sleep)

    assert rz24_page.call_count == 0
    assert "rz24/4pzNQRy1ASNfHhJmTud2" in report.kept


class _StoreWithAPhantom(TursoEvalStore):
    """A candidate whose row is gone from posts by the time its case is read."""

    async def eligible_candidates(self) -> list[EvalCandidate]:
        phantom = EvalCandidate(
            id="rzn/zniknal", posted=False, score=3, is_event=False, has_lead=True
        )
        return [*await super().eligible_candidates(), phantom]


@respx.mock
async def test_a_case_missing_from_posts_is_excluded(tmp_path: pathlib.Path) -> None:
    _mock_pages(respx.mock)
    db = f"file:{tmp_path / 'eval.db'}"
    posts = TursoStorage(database_url=db, auth_token="")
    await posts.init()
    await posts.close()
    store = _StoreWithAPhantom(database_url=db, auth_token="")

    async with httpx.AsyncClient() as client:
        report = await build_set(store, client, tmp_path / "cases.txt", seed=1, sleep=_no_sleep)
    await store.close()

    assert report.kept == []
    assert report.excluded == {"rzn/zniknal": "not in posts"}


async def test_an_existing_set_is_never_rebuilt(
    store: TursoEvalStore, tmp_path: pathlib.Path
) -> None:
    """Labels refer to the set: a new sample would silently orphan them."""
    cases_path = tmp_path / "cases.txt"
    cases_path.write_text("rzn/a\n", encoding="utf-8")

    async with httpx.AsyncClient() as client:
        with pytest.raises(SetExistsError):
            await build_set(store, client, cases_path, seed=1, sleep=_no_sleep)

    assert cases_path.read_text(encoding="utf-8") == "rzn/a\n"


def test_case_ids_are_read_in_order_skipping_blank_lines(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "cases.txt"
    path.write_text("rzn/b\n\nrz24/a\n", encoding="utf-8")

    assert read_case_ids(path) == ["rzn/b", "rz24/a"]


async def test_an_excluded_case_is_replaced_from_its_stratum(tmp_path: pathlib.Path) -> None:
    db = f"file:{tmp_path / 'many.db'}"
    posts = TursoStorage(database_url=db, auth_token="")
    await posts.init()
    for n in range(25):
        article = Article(
            id=f"rzn/artykul-{n}",
            url=f"https://rzeszow-news.pl/artykul-{n}/",
            category=Category.WIADOMOSCI,
            title_pl="T",
            summary_pl="L",
        )
        decision = AIDecision(
            is_interesting=False,
            is_event=False,
            score=3,
            category_tag=CategoryTag.OTHER,
            ua_title="Т",
            ua_summary="О",
            reason="r",
        )
        await posts.save_decision(article, Decision.SKIPPED, decision)
    await posts.close()
    store = TursoEvalStore(database_url=db, auth_token="")
    await store.init()
    first_draw = sample_cases(await store.eligible_candidates(), seed=1)
    gone = first_draw[0]

    with respx.mock:
        # respx matches routes in the order they were added
        respx.get(f"https://rzeszow-news.pl/{gone.removeprefix('rzn/')}/").respond(404)
        respx.get(url__regex=r"https://rzeszow-news\.pl/.*").respond(
            200, text=_page("rzeszow_news_article.html")
        )
        async with httpx.AsyncClient() as client:
            report = await build_set(store, client, tmp_path / "cases.txt", seed=1, sleep=_no_sleep)
    await store.close()

    assert len(first_draw) == 20
    assert len(report.kept) == 20
    assert gone in report.excluded
    assert gone not in report.kept
    assert read_case_ids(tmp_path / "cases.txt") == report.kept

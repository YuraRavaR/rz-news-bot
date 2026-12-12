"""``rz-flow-eval``: build, label, run and compare the eval set (#55).

Usage:
    uv run rz-flow-eval build [--seed N]        # draw the set, fetch bodies, write evals/cases.txt
    uv run rz-flow-eval label                   # label the set by hand (blind, resumable)
    uv run rz-flow-eval run [--model M] [--input lead|full]   # one eval Run (eval.yml in CI)
    uv run rz-flow-eval compare RUN_A RUN_B [--samples N]     # A is the baseline

Every command reads the production Turso database (``--staging`` for the staging
one). Only ``run`` calls Gemini: 100 requests on the production model.
"""

import argparse
import asyncio
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
import structlog

from rz_flow.ai import GeminiAIFilter
from rz_flow.config import Settings, get_settings
from rz_flow.evals.build import SetExistsError, build_set, read_case_ids
from rz_flow.evals.compare import compare_runs
from rz_flow.evals.labels import label_cases, read_labels
from rz_flow.evals.models import EvalInput
from rz_flow.evals.run import EvalRunRefusedError, format_outcome, run_eval
from rz_flow.evals.store import TursoEvalStore
from rz_flow.flow_config import load_flow_config
from rz_flow.logging_config import configure_logging
from rz_flow.scraper import _HEADERS

CASES_PATH = Path("evals/cases.txt")
LABELS_PATH = Path("evals/labels.jsonl")
DEFAULT_SEED = 55

log = structlog.get_logger("eval")


def _store(settings: Settings, staging: bool) -> TursoEvalStore:
    if staging:
        url, token = settings.staging_turso_credentials()
    else:
        url, token = settings.turso_database_url, settings.turso_auth_token
    return TursoEvalStore(database_url=url, auth_token=token)


def _write_step_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"```\n{text}\n```\n")


async def _build(store: TursoEvalStore, settings: Settings, seed: int) -> int:
    async with httpx.AsyncClient(
        timeout=settings.scraper_timeout, follow_redirects=True, headers=_HEADERS, http2=True
    ) as client:
        try:
            report = await build_set(store, client, CASES_PATH, seed)
        except SetExistsError as exc:
            print(exc)
            return 2
    print(f"{len(report.kept)} cases written to {CASES_PATH}")
    for case_id, reason in report.excluded.items():
        print(f"  excluded {case_id}: {reason}")
    return 0


async def _label(store: TursoEvalStore) -> int:
    cases = await store.cases(read_case_ids(CASES_PATH))
    count = label_cases(cases, LABELS_PATH)
    labelled = len(read_labels(LABELS_PATH))
    print(f"\n{count} labelled now; {labelled} of {len(cases)} in {LABELS_PATH}")
    return 0


async def _run(store: TursoEvalStore, settings: Settings, model: str | None, input: str) -> int:
    production_model = load_flow_config().pipeline.gemini_model
    model = model or production_model
    ai = GeminiAIFilter(
        api_key=settings.gemini_api_key, model=model, min_score=settings.ai_min_score
    )
    try:
        outcome = await run_eval(
            store,
            ai,
            read_case_ids(CASES_PATH),
            model=model,
            input=EvalInput(input),
            min_score=settings.ai_min_score,
            production_model=production_model,
            now=datetime.now(UTC),
        )
    except EvalRunRefusedError as exc:
        print(exc)
        _write_step_summary(f"Refused: {exc}")
        return 2
    text = format_outcome(outcome)
    print(text)
    _write_step_summary(text)
    return 1 if outcome.stopped_at is not None else 0


async def _compare(store: TursoEvalStore, run_a: str, run_b: str, samples: int) -> int:
    a = {r.case_id: r for r in await store.results(run_a)}
    b = {r.case_id: r for r in await store.results(run_b)}
    for run_id, results in ((run_a, a), (run_b, b)):
        if not results:
            print(f"No results for eval Run {run_id}")
            return 2
    cases = {c.id: c for c in await store.cases(sorted(set(a) | set(b)))}
    print(compare_runs(run_a, a, run_b, b, read_labels(LABELS_PATH), cases, samples=samples))
    return 0


async def _async_main(args: argparse.Namespace) -> int:
    settings = get_settings()
    store = _store(settings, args.staging)
    try:
        await store.init()
        if args.command == "build":
            return await _build(store, settings, args.seed)
        if args.command == "label":
            return await _label(store)
        if args.command == "run":
            return await _run(store, settings, args.model, args.input)
        return await _compare(store, args.run_a, args.run_b, args.samples)
    finally:
        await store.close()


def main() -> None:
    """CLI entry point registered in pyproject.toml [project.scripts]."""
    parser = argparse.ArgumentParser(description="Rz-Flow eval set (#55)")
    parser.add_argument(
        "--staging", action="store_true", help="Use the staging Turso DB (TURSO_STAGING_*)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help=f"Draw the set and write {CASES_PATH} (once)")
    build.add_argument("--seed", type=int, default=DEFAULT_SEED)

    commands.add_parser("label", help=f"Label the set by hand into {LABELS_PATH}")

    run = commands.add_parser("run", help="One eval Run (100 Gemini requests)")
    run.add_argument("--model", help="Gemini model; default: config.yaml pipeline.gemini_model")
    run.add_argument("--input", choices=[i.value for i in EvalInput], default=EvalInput.LEAD.value)

    compare = commands.add_parser("compare", help="Compare two eval Runs; A is the baseline")
    compare.add_argument("run_a")
    compare.add_argument("run_b")
    compare.add_argument("--samples", type=int, default=20, help="Summaries shown side by side")

    args = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.app_env)
    sys.exit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()

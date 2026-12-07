"""Entry point for Rz-Flow.

Usage:
    uv run rz-flow               # normal production run
    uv run rz-flow --dry-run     # evaluate but don't publish (prod Turso)
    uv run rz-flow --staging     # publish to staging channel + staging Turso DB
    uv run rz-flow --staging --dry-run   # staging DB reads only, no writes / no posts
    uv run rz-flow --init-db     # create DB tables and exit
    uv run rz-flow --init-db --staging   # init staging DB only
    uv run rz-flow --digest [--dry-run] [--staging]   # post the weekend's Digest and exit
    uv run rz-flow --weekly-report [--dry-run] [--staging]   # last week's report to the admin
"""

import argparse
import asyncio
import os
import sys
from datetime import date, datetime

import structlog

from rz_flow.config import get_settings
from rz_flow.digest import run_digest
from rz_flow.flow_config import load_flow_config
from rz_flow.logging_config import configure_logging
from rz_flow.pipeline import Pipeline
from rz_flow.storage import create_storage
from rz_flow.telegram import TelegramPublisher
from rz_flow.weekly_report import run_weekly_report


async def _async_main(
    dry_run: bool = False,
    init_db_only: bool = False,
    staging: bool = False,
    digest: bool = False,
    weekly_report: bool = False,
    today: date | None = None,
    now: datetime | None = None,
) -> int:
    """Run one CLI mode; the clock is injectable for tests: ``now`` for the Digest,
    ``today`` (Warsaw) for the Weekly report.
    """
    settings = get_settings()
    flow_config = load_flow_config()
    log = structlog.get_logger("main")

    if staging and not init_db_only:
        missing = settings.staging_config_errors()
        if missing:
            log.error("staging_config_incomplete", missing=missing)
            return 2

    if staging:
        db_url, db_token = settings.staging_turso_credentials()
    else:
        db_url, db_token = settings.turso_database_url, settings.turso_auth_token

    storage = create_storage(
        database_url=db_url,
        auth_token=db_token,
        max_error_attempts=flow_config.pipeline.max_error_attempts,
    )

    try:
        await storage.init()
        if init_db_only:
            log.info("db_initialized", staging=staging)
            return 0

        if digest:
            return await run_digest(
                settings, flow_config, storage, now=now, dry_run=dry_run, staging=staging
            )
        if weekly_report:
            return await run_weekly_report(
                settings, storage, today=today, dry_run=dry_run, staging=staging
            )

        pipeline = Pipeline(
            settings=settings,
            storage=storage,
            flow_config=flow_config,
            use_staging_channel=staging,
        )
        admin = TelegramPublisher(
            bot_token=settings.telegram_bot_token,
            channel_id=settings.telegram_channel_id,
            admin_chat_id=settings.telegram_admin_chat_id,
            report_display_timezone=flow_config.pipeline.report_display_timezone,
        )

        try:
            stats = await pipeline.run(dry_run=dry_run)
        except Exception as exc:
            log.exception("pipeline_fatal_error", error=str(exc))
            # Send alert to Telegram if this is a real run (not dry run)
            if not dry_run and settings.is_production:
                await admin.send_alert(f"Pipeline crashed: {type(exc).__name__}: {exc}")
            _write_github_summary(
                f"❌ Pipeline crashed: {type(exc).__name__}: {exc}",
                dry_run=dry_run,
                staging=staging,
            )
            return 1

        # Send Telegram alert if quota was exhausted (informational, not a crash)
        if stats.quota_exhausted and not dry_run and settings.is_production:
            await admin.send_alert(
                "Gemini daily quota exhausted. "
                f"Processed {stats.posted + stats.skipped} articles before stopping. "
                "Quota resets at midnight UTC."
            )

        # Send run report to admin chat after every run (only if admin chat is configured)
        if settings.telegram_admin_chat_id:
            for alert in stats.alerts:
                await admin.send_alert(alert)
            await admin.send_run_report(stats, dry_run=dry_run, staging=staging)
        else:
            if stats.alerts:
                log.warning("pipeline_alerts", alerts=stats.alerts)
            log.info("run_report_skipped", reason="telegram_admin_chat_id_unset")

        # Write summary to GitHub Actions step summary (no-op locally)
        quota_flag = " [QUOTA EXHAUSTED]" if stats.quota_exhausted else ""
        _write_github_summary(
            f"{'⚠️' if stats.quota_exhausted else '✅'}{quota_flag} "
            f"posted={stats.posted} skipped={stats.skipped} errors={stats.errors}",
            dry_run=dry_run,
            staging=staging,
        )

        # Non-zero exit if all new articles errored (triggers GitHub Alert)
        if stats.new_articles > 0 and stats.errors == stats.new_articles:
            return 1
        return 0

    finally:
        await storage.close()


def _write_github_summary(
    message: str,
    dry_run: bool = False,
    staging: bool = False,
) -> None:
    """Append a line to GITHUB_STEP_SUMMARY if running in GitHub Actions."""
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_file:
        return
    mode = " (dry run)" if dry_run else ""
    st = " (staging)" if staging else ""
    try:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(f"**Rz-Flow{mode}{st}**: {message}\n")
    except OSError:
        pass


def main() -> None:
    """CLI entry point registered in pyproject.toml [project.scripts]."""
    parser = argparse.ArgumentParser(description="Rz-Flow Telegram channel bot")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not publish channel posts and do not persist decisions to Turso",
    )
    parser.add_argument(
        "--staging",
        action="store_true",
        help=(
            "Use TELEGRAM_STAGING_CHANNEL_ID and TURSO_STAGING_* (separate from production). "
            "Combine with --dry-run to exercise staging DB reads only (no writes, no posts)."
        ),
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Create DB tables and exit (use with --staging to init staging DB)",
    )
    parser.add_argument(
        "--digest",
        action="store_true",
        help=(
            "Post the coming weekend's Digest to the Events channel (at most once per "
            "weekend) and exit; no scraping, no Run"
        ),
    )
    parser.add_argument(
        "--weekly-report",
        action="store_true",
        help=(
            "Send the previous Monday–Sunday's report to the admin chat and exit; "
            "reads storage only (no Gemini, no scraping)"
        ),
    )
    args = parser.parse_args()

    # Set up logging before anything else
    settings = get_settings()
    configure_logging(settings.app_env)

    exit_code = asyncio.run(
        _async_main(
            dry_run=args.dry_run,
            init_db_only=args.init_db,
            staging=args.staging,
            digest=args.digest,
            weekly_report=args.weekly_report,
        )
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

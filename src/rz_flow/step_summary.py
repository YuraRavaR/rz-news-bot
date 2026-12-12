"""The GitHub Actions step summary: a no-op outside GitHub Actions."""

import os


def append_step_summary(markdown: str) -> None:
    """Append ``markdown`` (and a newline) to ``GITHUB_STEP_SUMMARY`` when it is set.

    A summary that cannot be written is skipped: it must never fail the job.
    """
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{markdown}\n")
    except OSError:
        pass

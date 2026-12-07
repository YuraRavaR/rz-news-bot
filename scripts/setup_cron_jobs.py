"""Create or update the cron-job.org jobs that dispatch the Rz-Flow workflows (#74).

Usage:
    uv run python scripts/setup_cron_jobs.py --dry-run   # print payloads, no requests or secrets
    uv run python scripts/setup_cron_jobs.py             # create/update the jobs

The API key comes from console.cron-job.org → Settings → API; delete it afterwards, the
jobs keep working without it. GitHub's schedule blocks stay as the backup.

Secrets come from the environment (CRONJOB_API_KEY, GH_TOKEN) or a hidden prompt.
A job is matched by title: an existing one is updated (PATCH), a missing one is
created (PUT), so re-running it after renewing the PAT (yearly) just swaps the token.
"""

import getpass
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

CRONJOB_API = "https://api.cron-job.org"
DISPATCH = "https://api.github.com/repos/YuraRavaR/rz-news-bot/actions/workflows/{}/dispatches"
POST = 1

JOBS: list[dict[str, Any]] = [
    {
        "title": "rz-flow publish",
        "workflow": "publish.yml",
        "body": {"ref": "main"},
        "hours": [4, 7, 10, 13, 16, 19],
        "wdays": [-1],
    },
    {
        "title": "rz-flow digest",
        "workflow": "digest-and-report.yml",
        "body": {"ref": "main", "inputs": {"mode": "digest"}},
        "hours": [8, 11],
        "wdays": [5],  # Friday (0 = Sunday)
    },
    {
        "title": "rz-flow weekly report",
        "workflow": "digest-and-report.yml",
        "body": {"ref": "main", "inputs": {"mode": "weekly-report"}},
        "hours": [8],
        "wdays": [1],  # Monday
    },
]


def job_payload(spec: dict[str, Any], gh_token: str) -> dict[str, Any]:
    return {
        "title": spec["title"],
        "url": DISPATCH.format(spec["workflow"]),
        "enabled": True,
        "saveResponses": True,
        "requestMethod": POST,
        "schedule": {
            "timezone": "UTC",
            "expiresAt": 0,
            "minutes": [23],
            "hours": spec["hours"],
            "mdays": [-1],
            "months": [-1],
            "wdays": spec["wdays"],
        },
        "extendedData": {
            "headers": {
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {gh_token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
            },
            "body": json.dumps(spec["body"]),
        },
        "notification": {
            "onFailure": False,
            "onSuccess": False,
            "onDisable": False,
            "onSslCertExpiry": False,
            "mode": 0,
        },
    }


def call(
    api_key: str, method: str, path: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        CRONJOB_API + path,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        hints = {401: " (cron-job.org rejected the API key)", 403: " (IP not allowed)"}
        hint = hints.get(e.code, "")
        body = e.read().decode(errors="replace")
        sys.exit(f"{method} {path} -> HTTP {e.code}{hint}: {body}")
    result: dict[str, Any] = json.loads(raw) if raw else {}
    return result


def secret(name: str, prompt: str, keep: str) -> str:
    """Read a secret and drop every character that cannot be part of it (paste junk)."""
    value = os.environ.get(name) or getpass.getpass(prompt)
    return "".join(ch for ch in value if ch.isalnum() or ch in keep)


def main() -> None:
    if "--dry-run" in sys.argv:
        for spec in JOBS:
            print(json.dumps({"job": job_payload(spec, "github_pat_***")}, indent=2))
        return

    # cron-job.org keys may hold base64/URL-safe symbols: strip only whitespace/control
    api_key = secret("CRONJOB_API_KEY", "cron-job.org API key: ", keep="+/=-_.~")
    gh_token = secret("GH_TOKEN", "GitHub PAT (github_pat_...): ", keep="_")
    print(f"API key: {len(api_key)} chars, PAT: {len(gh_token)} chars")
    if not gh_token.startswith("github_pat_") or len(gh_token) != 93:
        sys.exit(f"GH_TOKEN does not look like a fine-grained PAT (length {len(gh_token)})")

    existing = {j["title"]: j["jobId"] for j in call(api_key, "GET", "/jobs").get("jobs", [])}
    for spec in JOBS:
        payload = {"job": job_payload(spec, gh_token)}
        job_id = existing.get(spec["title"])
        if job_id is None:
            job_id = call(api_key, "PUT", "/jobs", payload)["jobId"]
            print(f"created  {spec['title']!r} (job {job_id})")
            time.sleep(1.5)  # create is limited to 1 request/s
        else:
            call(api_key, "PATCH", f"/jobs/{job_id}", payload)
            print(f"updated  {spec['title']!r} (job {job_id})")

    for j in call(api_key, "GET", "/jobs").get("jobs", []):
        if j["title"] in {s["title"] for s in JOBS}:
            nxt = j.get("nextExecution")
            when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(nxt)) if nxt else "?"
            print(f"  {j['title']}: enabled={j['enabled']} next={when}")


if __name__ == "__main__":
    main()

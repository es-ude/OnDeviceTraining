#!/usr/bin/env python3
"""Decides whether a develop push run may reuse the green pull_request run of the same commit.

The CI gate runs this before `uv sync`, so it uses the standard library only. It answers
"reuse" only when the evidence is complete; any API error, missing data or ambiguity
means a full run.
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from typing import Any, Callable

PER_PAGE = 100
MAX_PAGES = 20
# Jobs that do not test the commit: the gate itself, and cache-warm, which runs only on
# push and is therefore skipped in every pull_request run. A new job that skips on
# pull_request runs must join this set, or reuse never fires.
NON_TEST_JOBS = {"gate", "cache-warm"}
# ci.yml's run-name starts every pull_request run's name with this marker, holding the PR
# base of the event that started the run. Anchored at the start, where a PR title (which
# follows the marker) cannot reach; exactly 40 lowercase hex digits, then a space or the end.
MARKER = re.compile(r"base ([0-9a-f]{40})(?: |\Z)")


def _all_pages(api: Callable[[str], Any], path: str, key: str | None = None) -> list:
    """Every item of a paged list endpoint; `key` names the list in an object response."""
    items: list = []
    sep = "&" if "?" in path else "?"
    for page in range(1, MAX_PAGES + 1):
        body = api(f"{path}{sep}per_page={PER_PAGE}&page={page}")
        chunk = body if key is None else body[key]
        items.extend(chunk)
        if len(chunk) < PER_PAGE:
            if key is not None and len(items) != body["total_count"]:
                raise RuntimeError(f"{path}: got {len(items)} of {body['total_count']} {key}")
            return items
    raise RuntimeError(f"{path}: more than {MAX_PAGES} pages")


def marker_base(display_title: str | None) -> str | None:
    """The run-time PR base recorded in a run's display title; None without a valid marker.

    Only this marker names the base the run merged with. The PR itself, and the run's
    pull_requests while the PR is open, show the PR's current base, which differs once the
    PR is retargeted; a merged PR's run lists no pull_requests at all."""
    match = MARKER.match(display_title or "")
    return match[1] if match else None


def _check_run(api: Callable[[str], Any], repo: str, sha: str, run: dict) -> tuple[bool, str]:
    """(proven, detail): proven when `run` shows `sha` green; detail names the base and
    compare status it checked, or why it does not prove it."""
    if run["head_repository"]["full_name"] != repo:
        return False, f"run {run['id']} comes from another repository"
    base = marker_base(run.get("display_title"))
    if base is None:
        return False, f"run {run['id']}: its name records no run-time PR base"
    jobs = _all_pages(api, f"repos/{repo}/actions/runs/{run['id']}/jobs", "jobs")
    bad = [f"{j['name']}={j['conclusion']}" for j in jobs if j["name"] not in NON_TEST_JOBS and j["conclusion"] != "success"]
    if bad:
        return False, f"run {run['id']} has jobs that did not succeed: {', '.join(bad)}"
    status = api(f"repos/{repo}/compare/{base}...{sha}")["status"]
    if status not in ("ahead", "identical"):
        # The run tested a merge with the base, not this commit's own tree.
        return False, f"run {run['id']}: {sha} is {status} of its PR base {base}"
    return True, f"base {base} compare {status}"


def decide(
    api: Callable[[str], Any], repo: str, sha: str, workflow_path: str = ".github/workflows/ci.yml"
) -> tuple[bool, str]:
    """(reuse, reason): reuse is True only when a green same-repo pull_request run of
    `workflow_path` tested exactly `sha`: `sha` must be ahead of (or equal to) the PR base
    the run merged it with, which the run's name records (marker_base). `api(path)` returns
    the parsed JSON of GET https://api.github.com/<path>. The caller must also know the push
    was a fast-forward (the gate checks github.event.forced)."""
    try:
        runs = _all_pages(api, f"repos/{repo}/actions/runs?head_sha={sha}&event=pull_request", "workflow_runs")
        green = [
            r
            for r in runs
            if r["event"] == "pull_request"
            and r["status"] == "completed"
            and r["conclusion"] == "success"
            and r["head_sha"] == sha
            and r["path"] == workflow_path
        ]
        if not green:
            return False, f"no green pull_request run of {workflow_path} for {sha}"
        reasons = []
        for run in green:
            proven, detail = _check_run(api, repo, sha, run)
            if proven:
                return True, f"pull_request run {run['id']} tested {sha} and every job succeeded; {detail}"
            reasons.append(detail)
        return False, "; ".join(reasons)
    except Exception as exc:  # noqa: BLE001 - every failure means a full run
        return False, f"lookup failed, full run: {type(exc).__name__}: {exc}"


def _github_api(token: str) -> Callable[[str], Any]:
    def api(path: str) -> Any:
        request = urllib.request.Request(
            f"https://api.github.com/{path}",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "User-Agent": "ci-gate",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    return api


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--sha", required=True, help="the pushed commit")
    parser.add_argument("--dry-run", action="store_true", help="print only; do not write $GITHUB_OUTPUT")
    args = parser.parse_args(argv)

    token = os.environ.get("GITHUB_TOKEN")
    if token:
        reuse, reason = decide(_github_api(token), args.repo, args.sha)
    else:
        reuse, reason = False, "GITHUB_TOKEN is not set, full run"
    flag = "true" if reuse else "false"
    print(f"reuse={flag}: {reason}")
    if not args.dry_run:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(f"reuse={flag}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

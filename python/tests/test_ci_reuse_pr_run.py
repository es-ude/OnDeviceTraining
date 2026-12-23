"""A develop push skips the suite only when a green pull_request run tested that exact commit."""
import sys
from pathlib import Path
from urllib.parse import parse_qsl

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

import reuse_pr_run  # noqa: E402
from reuse_pr_run import decide  # noqa: E402

REPO = "owner/repo"
SHA = "a" * 40
BASE = "b" * 40
RUN_ID = 7
JOB_NAMES = ["gate", "alloc-locality", "c-build-and-test", "python-test"]


def _run(**overrides):
    run = {
        "id": RUN_ID,
        "event": "pull_request",
        "status": "completed",
        "conclusion": "success",
        "head_sha": SHA,
        "path": ".github/workflows/ci.yml",
        "head_repository": {"full_name": REPO},
        "pull_requests": [{"base": {"sha": BASE}, "head": {"sha": SHA}}],
    }
    run.update(overrides)
    return run


def _jobs(conclusions=None):
    conclusions = conclusions or {}
    jobs = [{"name": n, "conclusion": conclusions.get(n, "success")} for n in JOB_NAMES]
    return [{"total_count": len(jobs), "jobs": jobs}]


def _routes(runs=None, jobs=None, compare="ahead", pulls=None):
    runs = [_run()] if runs is None else runs
    return {
        f"repos/{REPO}/actions/runs": [{"total_count": len(runs), "workflow_runs": runs}],
        f"repos/{REPO}/actions/runs/{RUN_ID}/jobs": jobs or _jobs(),
        f"repos/{REPO}/compare/{BASE}...{SHA}": {"status": compare},
        f"repos/{REPO}/commits/{SHA}/pulls": [pulls or []],
    }


def fake_api(routes):
    """Serves a route's pages by the `page` query parameter; an unknown path or page raises."""

    def api(path):
        base, _, query = path.partition("?")
        pages = routes[base]
        if not isinstance(pages, list):
            return pages
        return pages[int(dict(parse_qsl(query)).get("page", "1")) - 1]

    return api


def test_reuses_green_same_repo_run_with_ancestor_base():
    reuse, reason = decide(fake_api(_routes()), REPO, SHA)
    assert reuse, reason
    # The gate log must show what the base check compared.
    assert f"base {BASE} compare ahead" in reason


def test_no_reuse_when_a_job_was_skipped():
    reuse, _ = decide(fake_api(_routes(jobs=_jobs({"c-build-and-test": "skipped"}))), REPO, SHA)
    assert not reuse


def test_skipped_cache_warm_job_does_not_block_reuse():
    # cache-warm runs only on push, so every pull_request run lists it as skipped.
    jobs = _jobs()
    jobs[0]["jobs"].append({"name": "cache-warm", "conclusion": "skipped"})
    jobs[0]["total_count"] += 1
    reuse, reason = decide(fake_api(_routes(jobs=jobs)), REPO, SHA)
    assert reuse, reason


@pytest.mark.parametrize("last_job", ["success", "failure"])
def test_every_job_page_is_read(last_job):
    first = [{"name": f"job-{i}", "conclusion": "success"} for i in range(reuse_pr_run.PER_PAGE)]
    second = [{"name": "c-asan-build-and-test", "conclusion": last_job}]
    total = len(first) + len(second)
    jobs = [{"total_count": total, "jobs": first}, {"total_count": total, "jobs": second}]
    reuse, reason = decide(fake_api(_routes(jobs=jobs)), REPO, SHA)
    assert reuse == (last_job == "success"), reason


def test_no_reuse_for_fork_head_repository():
    reuse, _ = decide(fake_api(_routes(runs=[_run(head_repository={"full_name": "someone/fork"})])), REPO, SHA)
    assert not reuse


@pytest.mark.parametrize("status", ["diverged", "behind"])
def test_no_reuse_when_base_is_not_an_ancestor(status):
    reuse, _ = decide(fake_api(_routes(compare=status)), REPO, SHA)
    assert not reuse


def test_falls_back_to_commit_pulls_when_run_has_no_pull_requests():
    # A merged PR's run lists no pull_requests; the commit's PR list also holds later PRs
    # that merely contain the commit, and fork PRs never count.
    later_pr = {"base": {"sha": SHA}, "head": {"sha": "c" * 40, "repo": {"full_name": REPO}}}
    fork_pr = {"base": {"sha": "d" * 40}, "head": {"sha": SHA, "repo": {"full_name": "someone/fork"}}}
    own_pr = {"base": {"sha": BASE}, "head": {"sha": SHA, "repo": {"full_name": REPO}}}
    routes = _routes(runs=[_run(pull_requests=[])], pulls=[later_pr, fork_pr, own_pr])
    reuse, reason = decide(fake_api(routes), REPO, SHA)
    assert reuse, reason


def test_no_reuse_when_the_commit_heads_prs_with_different_bases():
    prs = [
        {"base": {"sha": BASE}, "head": {"sha": SHA, "repo": {"full_name": REPO}}},
        {"base": {"sha": "d" * 40}, "head": {"sha": SHA, "repo": {"full_name": REPO}}},
    ]
    routes = _routes(runs=[_run(pull_requests=[])], pulls=prs)
    reuse, _ = decide(fake_api(routes), REPO, SHA)
    assert not reuse


def test_api_error_means_full_run():
    def api(path):
        raise OSError("HTTP 502")

    reuse, reason = decide(api, REPO, SHA)
    assert not reuse
    assert "502" in reason


def test_other_workflow_runs_do_not_count():
    run = _run(path=".github/workflows/other.yml")
    reuse, _ = decide(fake_api(_routes(runs=[run])), REPO, SHA)
    assert not reuse


def test_cli_writes_the_flag_the_gate_reads(tmp_path, monkeypatch):
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setattr(reuse_pr_run, "decide", lambda api, repo, sha: (True, "green"))
    assert reuse_pr_run.main(["--repo", REPO, "--sha", SHA]) == 0
    monkeypatch.setattr(reuse_pr_run, "decide", lambda api, repo, sha: (False, "red"))
    assert reuse_pr_run.main(["--repo", REPO, "--sha", SHA, "--dry-run"]) == 0
    assert out.read_text() == "reuse=true\n"

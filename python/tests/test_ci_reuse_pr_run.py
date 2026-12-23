"""A develop push skips the suite only when a green pull_request run tested that exact commit."""
import re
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
OLD_BASE = "c" * 40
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
        # The run-time PR base, recorded by ci.yml's run-name. A merged PR's run lists no
        # pull_requests, and a listed base is the PR's current one, so neither is read.
        "display_title": f"base {BASE} feat: a change",
        "pull_requests": [],
    }
    run.update(overrides)
    return run


def _jobs(conclusions=None):
    conclusions = conclusions or {}
    jobs = [{"name": n, "conclusion": conclusions.get(n, "success")} for n in JOB_NAMES]
    return [{"total_count": len(jobs), "jobs": jobs}]


def _routes(runs=None, jobs=None, compare="ahead", old_base_compare="diverged"):
    runs = [_run()] if runs is None else runs
    return {
        f"repos/{REPO}/actions/runs": [{"total_count": len(runs), "workflow_runs": runs}],
        f"repos/{REPO}/actions/runs/{RUN_ID}/jobs": jobs or _jobs(),
        f"repos/{REPO}/compare/{BASE}...{SHA}": {"status": compare},
        f"repos/{REPO}/compare/{OLD_BASE}...{SHA}": {"status": old_base_compare},
    }


def _no_reuse(routes):
    """decide() turns every exception into a full run, so a negative test must also show
    that the decision came from the check and not from a lookup error."""
    reuse, reason = decide(fake_api(routes), REPO, SHA)
    assert not reuse, reason
    assert "lookup failed" not in reason, reason
    return reason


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
    reason = _no_reuse(_routes(compare=status))
    assert f"{SHA} is {status} of its PR base {BASE}" in reason


def test_reuses_identical_commit_and_base():
    reuse, reason = decide(fake_api(_routes(compare="identical")), REPO, SHA)
    assert reuse, reason
    assert f"base {BASE} compare identical" in reason


def test_retargeted_pr_is_checked_against_its_run_time_base():
    # A stacked PR retargeted after its green run: the run tested the merge with the old
    # base, while the PR (and the run's pull_requests, while it is open) shows the new one.
    run = _run(
        display_title=f"base {OLD_BASE} feat: stacked change",
        pull_requests=[{"base": {"sha": BASE}, "head": {"sha": SHA}}],
    )
    reason = _no_reuse(_routes(runs=[run], compare="ahead", old_base_compare="diverged"))
    assert f"{SHA} is diverged of its PR base {OLD_BASE}" in reason


def test_a_later_run_proves_the_commit_when_an_earlier_one_does_not():
    # Each run is judged on its own marker: a run made before a retarget must not veto the
    # run made after it, whatever order the API lists them in.
    old_run = _run(display_title=f"base {OLD_BASE} feat: before the retarget")
    new_run = _run(id=RUN_ID + 1)
    routes = _routes(runs=[old_run, new_run])
    routes[f"repos/{REPO}/actions/runs/{RUN_ID + 1}/jobs"] = _jobs()
    reuse, reason = decide(fake_api(routes), REPO, SHA)
    assert reuse, reason
    assert f"pull_request run {RUN_ID + 1} tested {SHA}" in reason


def test_no_reuse_without_a_base_marker():
    # Runs from before the run-name, and PR titles alone, carry no run-time base.
    reason = _no_reuse(_routes(runs=[_run(display_title="feat: a change")]))
    assert "no run-time PR base" in reason


@pytest.mark.parametrize(
    "title",
    [
        "",
        f"base {BASE[:-1]} feat: 39 hex digits",
        f"base {BASE}b feat: 41 hex digits",
        f"base {BASE.upper()} feat: upper case",
        f"Base {BASE} feat: capital B",
        f" base {BASE} feat: leading space",
        f"base\t{BASE} feat: tab",
        f"base {BASE}: feat: no space after the sha",
        f"base  {BASE} feat: an empty base sha left two spaces",
    ],
)
def test_no_reuse_with_a_malformed_marker(title):
    reason = _no_reuse(_routes(runs=[_run(display_title=title)]))
    assert "no run-time PR base" in reason


def test_a_marker_in_the_pr_title_does_not_count():
    # The marker comes first; a PR title that copies the marker format comes after it, or,
    # with an empty base sha, after two spaces that no valid marker has.
    run = _run(display_title=f"base {OLD_BASE} base {BASE} fake marker in the title")
    reason = _no_reuse(_routes(runs=[run]))
    assert f"of its PR base {OLD_BASE}" in reason
    run = _run(display_title=f"feat: base {BASE} in the middle")
    assert "no run-time PR base" in _no_reuse(_routes(runs=[run]))


def test_workflow_run_name_writes_the_marker_the_gate_parses():
    # ci.yml's run-name and marker_base() must agree on the format, or reuse never fires.
    workflow = (REPO_ROOT / ".github/workflows/ci.yml").read_text()
    run_name = re.search(r"^run-name:(.*(?:\n  .*)*)", workflow, re.M)
    assert run_name, "ci.yml has no top-level run-name"
    match = re.search(
        r"github\.event_name == 'pull_request'\s*&&\s*format\('([^']*)',"
        r"\s*github\.event\.pull_request\.base\.sha,\s*github\.event\.pull_request\.title\)",
        run_name[1],
    )
    assert match, run_name[1]
    # GitHub's format() and str.format() both substitute {0}, {1}.
    assert reuse_pr_run.marker_base(match[1].format(BASE, f"base {OLD_BASE} title")) == BASE
    assert reuse_pr_run.marker_base(match[1].format(BASE, "")) == BASE
    assert reuse_pr_run.marker_base(match[1].format("", f"base {OLD_BASE} title")) is None


def _step(workflow, step_id_or_name):
    """The text of one gate step, from its `- name:` line to the next step."""
    steps = re.split(r"\n(?=      - )", workflow.split("\n  gate:\n", 1)[1].split("\n\n  cache-warm:", 1)[0])
    found = [s for s in steps if step_id_or_name in s]
    assert len(found) == 1, step_id_or_name
    return found[0]


def test_gate_reuses_only_fast_forward_pushes():
    # decide() cannot see whether the push was forced; the gate must check it, or a forced
    # push to develop could reuse a run whose base is no longer an ancestor of the branch.
    workflow = (REPO_ROOT / ".github/workflows/ci.yml").read_text()
    for step in ("Check out the reuse script", "id: reuse"):
        condition = re.search(r"^        if: (.*)$", _step(workflow, step), re.M)
        assert condition, step
        assert "github.event.forced == false" in condition[1], condition[1]
    skip = _step(workflow, "id: check")
    assert "FORCED: ${{ github.event.forced }}" in skip
    assert re.search(r'\[ "\$FORCED" = "false" \] && \[ "\$REUSE" = "true" \]', skip), skip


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

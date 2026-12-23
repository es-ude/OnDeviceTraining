# CI

The workflow is `.github/workflows/ci.yml`. Every check runs on every pull request; the
rules below only skip runs that would test a commit again, and reuse PyTorch outputs that
an earlier run already produced.

## CPU-only torch

CI has no GPU, so every job that needs Python deps runs the composite action
`.github/actions/python-deps-cpu` instead of `uv sync`. It syncs the lock without torch,
torchaudio, torchvision and the CUDA wheels the lock adds on Linux, then installs the
CPU-only builds of the locked torch versions (`uv pip install --torch-backend cpu`).
`tools/ci/locked_version.py` reads both the versions and the CUDA package names from
`uv.lock`, so a torch bump needs no CI edit. `pyproject.toml` and `uv.lock` stay as they
are: local machines and GPU hosts keep the locked torch.

A plain `uv run` syncs the project first and would put the locked CUDA torch back, so the
action sets `UV_NO_SYNC=1` for the rest of the job and checks that the CPU builds are the
ones installed. A test (`python/tests/test_ci_locked_version.py`) rejects a plain
`uv sync` step in `ci.yml`.

## PyTorch reference caches

The `c-bit-parity` job compares the C examples with PyTorch reference outputs (predictions
or reconstructions, and the trained weights the C run loads in `BIT_PARITY` mode). The
composite action `.github/actions/parity-references` keeps each example's references in
its own cache entry and trains an example only when its entry is missing. C outputs are
never cached.

Each key is exact (no fallback to a similar key) and is made of:

- the epoch `REF_CACHE_EPOCH`, set in the `env:` block of `ci.yml`;
- the runner image and the Python version;
- the build of the installed torch (`torchcpu` in CI, `torchcu<version>` for the locked
  CUDA torch), so references of the two builds never share an entry;
- the CPU capability torch picks its kernels for
  (`torch.backends.cpu.get_cpu_capability()`) and the CPU vendor from `/proc/cpuinfo`:
  hosted runners of one image may come with different CPU families, and float results can
  differ between them, so references made on one family are never reused or compared on
  another (the CPU model is only logged);
- a hash of the example's own Python files, every Python file under `examples/_shared/`,
  and `uv.lock`.

A test (`python/tests/test_ci_reference_inputs.py`) checks that every local Python file a
reference depends on is covered by its key. The files each entry stores are listed by hand
in `.github/actions/parity-references/action.yml`: a change to which files a trainer
writes means updating its path lists there (restore, save and the full-mode `REFS_` list).

### Bumping the epoch

Bump `REF_CACHE_EPOCH` (for example `v1` to `v2`) when the references must be retrained
although none of the keyed files changed, for instance:

- a full run reports `cached PyTorch references for <example> differ from a fresh run`;
- a dataset download changed upstream;
- a dependency outside `uv.lock` changes PyTorch's numbers.

Any new value works; the old entries are never read again and expire on their own. The
epoch is in the key of every dataset cache as well as the references, so one bump drops:

- every PyTorch reference entry;
- the processed keyword-spotting data (its keys also carry the torch build and the CPU,
  since `kws_mfcc` computes its features with torchaudio);
- the raw dataset downloads: HAR, ECG and MNIST (in `c-bit-parity` and the
  `c-stack-watermark` job) and the large SpeechCommands archive.

It leaves the Arm toolchain downloads, which are pinned by sha256, and the uv package
cache. The first run after the bump downloads every dataset again from its external
host, prepares the data, trains every example and fills the new entries. A flaky host
can fail that run; a rerun tries the downloads again.

## Full runs

A full run retrains every PyTorch reference and regenerates the keyword-spotting data from
the raw download (raw downloads stay cached: they are source data). Where a cache entry
exists, the run byte-compares it with the fresh outputs and fails with the error above if
any example differs, after all of them were compared. Where no entry exists yet, the run
saves the fresh outputs. If the comparison passes, the C bit-parity steps then run
against the fresh files; a stale cache stops the job before them.

A full run is a `workflow_dispatch` run of `ci.yml` with the input `full` set. Three ways
start one:

- **The manual button.** Actions, CI, "Run workflow", with "Full run" ticked.
- **The `full-ci` label.** Adding it to a pull request makes
  `.github/workflows/full-ci-label.yml` dispatch one full run on the PR's branch. The
  result shows as a separate "CI" run on the PR's head commit, next to the PR's normal
  run; later pushes to the PR get normal runs again (remove and re-add the label for
  another full run). The label `full-ci` must exist in the repository's labels. Other
  labels start nothing, and PRs from forks are not dispatched (their branch is not in
  this repository).

  The label's run is a `workflow_dispatch` run on the PR's branch, so it restores only
  cache entries saved on that branch or on `main`. The `develop` entries that the PR's own
  runs use are checked by the nightly. The label's run reports checks with the same names
  as the PR's run, on the PR's head commit. It tests the branch head, not the merge with
  the base, and it can stand in for the PR run's result in branch protection.
- **The nightly.** `.github/workflows/nightly.yml` dispatches a full run on `develop`
  every night.

The two dispatching workflows hold the only write permission in CI (`actions: write`,
to dispatch); `ci.yml` itself only reads. GitHub dispatches a workflow only when its copy
on the default branch (`main`) has the `workflow_dispatch` trigger, and runs schedules
only from `main`, so the button, the label and the nightly start working after the next
`develop` to `main` merge.

## When the gate skips a run

The `gate` job runs first. When it skips, every other job reports "skipped" instead of
running. It never fails: any lookup error, missing data or doubt means a normal run.

1. **A push of a commit that is the head of an open pull request.** The pull request's own
   run covers that commit.
2. **A fast-forward push to `develop` of a commit that a pull request run already tested.**
   `tools/ci/reuse_pr_run.py` looks for a green `pull_request` run of `ci.yml` from this
   repository for the exact commit, with every job green and the commit ahead of (or
   equal to) the PR base that run merged it with. The run records that base itself: the
   `run-name` of `ci.yml` starts every `pull_request` run's name with `base <sha>`, taken
   from the event that started the run. The PR shows only its current base, which is a
   different commit once the PR is retargeted, and a merged PR's runs no longer list their
   PR, so neither is used. A run whose name has no such marker is never reused, for
   instance a run made before the marker existed; a new push to the PR (or a rebase) gets a
   new run that has it. Pushes to `main` and forced pushes never reuse. The marker is only
   as trustworthy as the `ci.yml` that wrote it: a pull request runs the workflow from its
   own merge commit, so a same-repository author can change the `run-name`, or, in a run
   without it, choose a title that looks like a marker. Fork runs are never reused, and a
   same-repository author can already change any job, so this adds no new risk.

## The cache-warm job

When the gate skips a push run, `cache-warm` still runs the reference action in `warm`
mode on the pushed branch. It only looks the cache entries up and trains the examples
whose entry is missing, so later pull requests against that branch find the references.
It tests nothing and is not a required check. Every `pull_request` run lists it as
skipped, so it must stay in `NON_TEST_JOBS` of `tools/ci/reuse_pr_run.py`.

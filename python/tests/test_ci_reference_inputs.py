"""The PyTorch reference caches of c-bit-parity are keyed on every local file that feeds them."""
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

from reference_inputs import local_imports  # noqa: E402

ACTION = REPO_ROOT / ".github/actions/parity-references/action.yml"
WORKFLOW = REPO_ROOT / ".github/workflows/ci.yml"

# Per cache: the scripts whose outputs (directly, or through the data they prepare) it holds.
REFERENCE_ENTRIES = {
    "har": ["examples/har_classifier/train_pytorch.py", "examples/har_classifier/prepare_data.py"],
    "har_residual": [
        "examples/har_classifier/train_pytorch_residual.py",
        "examples/har_classifier/prepare_data.py",
    ],
    "ecg": ["examples/ecg_anomaly_ae/train_pytorch.py", "examples/ecg_anomaly_ae/prepare_data.py"],
    "mnist_mlp": ["examples/mnist_mlp/train_pytorch.py", "examples/mnist_mlp/prepare_data.py"],
    "mnist_cnn": ["examples/mnist_cnn/train_pytorch.py", "examples/mnist_cnn/prepare_data.py"],
    "kws_mfcc": ["examples/kws_mfcc/train_pytorch.py", "examples/kws_mfcc/prepare_data.py"],
    "kws_raw": ["examples/kws_raw/train_pytorch.py", "examples/kws_raw/prepare_data.py"],
}

KEY_LINE = re.compile(r"^\s*key:\s*ref-(?P<example>[a-z0-9_]+)-\$\{\{.*hashFiles\((?P<args>[^)]*)\)", re.M)


def reference_key_globs() -> dict[str, list[str]]:
    keys: dict[str, list[str]] = {}
    for match in KEY_LINE.finditer(ACTION.read_text()):
        assert match["example"] not in keys, f"two key lines for {match['example']}"
        keys[match["example"]] = re.findall(r"'([^']+)'", match["args"])
    return keys


def files_matching(globs: list[str]) -> set[Path]:
    # Path.glob, not fnmatch: like hashFiles, '*' stays inside one directory and '**' spans many.
    return {path.resolve() for pattern in globs for path in REPO_ROOT.glob(pattern)}


def test_local_imports_follows_shared_modules():
    found = local_imports(REPO_ROOT / "examples/mnist_mlp/prepare_data.py", REPO_ROOT)
    assert (REPO_ROOT / "examples/_shared/mnist_data.py").resolve() in found


def test_local_imports_is_transitive_and_skips_third_party():
    found = local_imports(REPO_ROOT / "examples/har_classifier/train_pytorch_residual.py", REPO_ROOT)
    # train_pytorch_residual -> train_pytorch -> keyed_sampler -> keyed_rng
    assert (REPO_ROOT / "examples/har_classifier/train_pytorch.py").resolve() in found
    assert (REPO_ROOT / "examples/_shared/keyed_rng.py").resolve() in found
    assert all(path.is_relative_to(REPO_ROOT) for path in found)


def test_local_imports_resolves_the_odt_package_under_python():
    # A trainer that imports `odt.*` depends on those files too; python/ is where they live.
    found = local_imports(REPO_ROOT / "examples/_shared/remat_frontier.py", REPO_ROOT)
    assert (REPO_ROOT / "python/odt/planner/frontier.py").resolve() in found
    assert (REPO_ROOT / "python/odt/__init__.py").resolve() in found


def test_every_reference_input_is_in_its_cache_key():
    keys = reference_key_globs()
    assert set(keys) == set(REFERENCE_ENTRIES)
    for example, entries in REFERENCE_ENTRIES.items():
        assert "uv.lock" in keys[example], f"{example}: uv.lock missing from its key"
        covered = files_matching(keys[example])
        for entry in entries:
            inputs = {(REPO_ROOT / entry).resolve()} | local_imports(REPO_ROOT / entry, REPO_ROOT)
            missing = sorted(str(path.relative_to(REPO_ROOT)) for path in inputs - covered)
            assert not missing, f"{example}: key misses {missing}"


def step_paths() -> dict[str, list[str]]:
    """`id` -> `path:` entries of every action step that has both."""
    paths: dict[str, list[str]] = {}
    for step in re.split(r"^    - ", ACTION.read_text(), flags=re.M)[1:]:
        step_id = re.search(r"^\s*id:\s*(\S+)", step, re.M)
        block = re.search(r"^(\s*)path:\s*\|\n((?:\1  .*\n)+)", step, re.M)
        single = re.search(r"^\s*path:\s*([^|\s].*)$", step, re.M)
        if step_id and (block or single):
            lines = block[2].splitlines() if block else [single[1]]
            paths[step_id[1]] = [line.strip() for line in lines]
    return paths


def test_every_cache_save_stores_what_its_restore_reads():
    # The cache version hashes the path list: a save with another list is never restored.
    paths = step_paths()
    saves = {step_id for step_id in paths if step_id.startswith("save-")}
    assert {f"save-ref-{example}" for example in REFERENCE_ENTRIES} <= saves
    for save in saves:
        assert paths[save] == paths[save.removeprefix("save-")], save


def test_every_cache_save_uses_its_restore_key():
    # A save under any other key than its restore's primary key (e.g. one without the
    # epoch) is never restored, and the next run downloads or trains again.
    steps = re.split(r"^    - ", ACTION.read_text(), flags=re.M)[1:]
    keys = {}
    for step in steps:
        step_id = re.search(r"^\s*id:\s*(\S+)", step, re.M)
        key = re.search(r"^\s*key:\s*(.+)$", step, re.M)
        if step_id and key:
            keys[step_id[1]] = key[1].strip()
    saves = {step_id for step_id in keys if step_id.startswith("save-")}
    assert {"save-datasets-raw", "save-speechcommands-raw"} <= saves
    for save in saves:
        restore = save.removeprefix("save-")
        assert keys[save] == f"${{{{ steps.{restore}.outputs.cache-primary-key }}}}", save
        assert restore in keys, save


def test_kws_processed_keys_include_uv_lock_the_epoch_and_the_torch_build():
    # One REF_CACHE_EPOCH bump must also drop the processed kws data the references train on.
    # kws_mfcc computes its features with torchaudio, so the torch build is part of the key.
    text = ACTION.read_text() + WORKFLOW.read_text()
    for prefix in ("kws-mfcc-6class-", "kws-raw-6class-"):
        lines = [line for line in text.splitlines() if re.search(rf"key:\s*{prefix}", line)]
        assert lines, f"no {prefix} key"
        assert all("uv.lock" in line for line in lines), lines
        assert all(
            f"{prefix}${{{{ steps.keyparts.outputs.epoch }}}}-${{{{ steps.keyparts.outputs.torch }}}}-" in line
            for line in lines
        ), lines


def test_every_reference_key_carries_the_epoch_and_torch_build_from_keyparts():
    # A composite action may see an empty env.REF_CACHE_EPOCH; then a bump would not
    # invalidate the caches. The keyparts step fails on an empty epoch and outputs it.
    # References made by CPU-only torch and by the locked (CUDA) torch never share an entry.
    lines = [line.strip() for line in ACTION.read_text().splitlines() if re.match(r"\s*key:\s*ref-", line)]
    assert len(lines) == len(REFERENCE_ENTRIES)
    for line in lines:
        assert re.match(
            r"key: ref-[a-z0-9_]+-\$\{\{ steps\.keyparts\.outputs\.epoch \}\}-"
            r"\$\{\{ steps\.keyparts\.outputs\.image \}\}-py\$\{\{ steps\.keyparts\.outputs\.py \}\}-"
            r"\$\{\{ steps\.keyparts\.outputs\.torch \}\}-",
            line,
        ), line
    assert "env.REF_CACHE_EPOCH" not in ACTION.read_text()


def test_every_dataset_cache_key_carries_the_epoch():
    # docs/conventions/ci.md says a bump refreshes data that changed upstream, so every
    # dataset cache (raw downloads and processed data) is keyed by the epoch. Only the
    # sha256-checked toolchain downloads are not.
    epoch = {
        ACTION: "${{ steps.keyparts.outputs.epoch }}",
        WORKFLOW: "${{ env.REF_CACHE_EPOCH }}",
    }
    names = []
    for path, part in epoch.items():
        for line in path.read_text().splitlines():
            key = re.match(r"\s*key:\s*([a-z][a-z0-9_-]*?)-\$\{\{", line)
            if key and not key[1].startswith("arm-gnu-toolchain"):
                names.append(key[1])
                assert line.strip().startswith(f"key: {key[1]}-{part}-"), line
    for raw in ("datasets-raw", "speechcommands-raw"):
        assert raw in names, f"no {raw} key"
    assert names.count("datasets-raw") == 2, names  # the parity action and the watermark job


def test_the_torch_key_part_carries_the_cpu_capability_and_vendor():
    # PyTorch picks its CPU kernels by the CPU's vector capability, and CPU families may
    # round differently: a cache filled on one must never be restored or compared on
    # another. The kws processed-data keys reuse this part.
    steps = re.split(r"^    - ", ACTION.read_text(), flags=re.M)[1:]
    (script,) = [step for step in steps if re.search(r"^\s*id:\s*keyparts\s*$", step, re.M)]
    assert "torch.backends.cpu.get_cpu_capability()" in script
    assert re.search(r"\^vendor_id.*/proc/cpuinfo", script)
    assert 'echo "torch=${torch}-${cpu}-${vendor}" >> "$GITHUB_OUTPUT"' in script


def test_full_mode_sets_aside_exactly_the_cached_files():
    # The full-mode stash moves REFS_<example> aside; a list other than the cached path
    # list leaves a file behind or compares one that was never cached.
    paths = step_paths()
    lists = {
        match["example"]: [line.strip() for line in match["body"].splitlines()]
        for match in re.finditer(
            r"^(?P<indent>\s*)REFS_(?P<example>[a-z0-9_]+):\s*\|\n(?P<body>(?:(?P=indent)  .*\n)+)", ACTION.read_text(), re.M
        )
    }
    assert set(lists) == set(REFERENCE_ENTRIES)
    for example, files in lists.items():
        assert files == paths[f"ref-{example}"], example


def test_full_mode_documented_epoch_matches_workflow():
    # docs/conventions/ci.md tells how to bump the epoch; the variable it names must exist.
    doc = (REPO_ROOT / "docs/conventions/ci.md").read_text()
    assert "REF_CACHE_EPOCH" in doc
    assert re.search(r"^env:\n(?:  .*\n)*?  REF_CACHE_EPOCH: \S+", WORKFLOW.read_text(), re.M)

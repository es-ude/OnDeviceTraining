"""The generated C compiles against the framework's headers with the repository's
warnings as errors: the goldens, and the HAR programs generated into a tmp dir."""

import shutil
import subprocess
from pathlib import Path

import pytest
from torch import nn

from odt import builder as b
from odt.ir2c import generate

from .programs import (
    REPO_ROOT,
    Tiny,
    TinyResidual,
    har_ft_ir,
    har_ir,
    har_res_ir,
    har_sym_ir,
    tiny_ir,
)

GOLDENS = Path(__file__).parent / "goldens"
INCLUDES = sorted(p for p in (REPO_ROOT / "src").rglob("include") if p.is_dir())
FLAGS = [
    "-std=gnu17",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Werror=incompatible-pointer-types",
    "-fsyntax-only",
]


def _compilers() -> dict[str, str]:
    """Name to family of ``cc``, plus gcc and clang where they are distinct compilers."""
    found = {}
    for name in ("cc", "gcc", "clang"):
        path = shutil.which(name)
        if path is None:
            continue
        version = subprocess.run([path, "--version"], capture_output=True, text=True).stdout
        found.setdefault("clang" if "clang" in version else "gcc", name)
    return dict(sorted((name, family) for family, name in found.items()))


FAMILIES = _compilers()
COMPILERS = list(FAMILIES)
pytestmark = pytest.mark.skipif(not COMPILERS, reason="no C compiler on PATH")


def _syntax_check(compiler: str, source: Path) -> None:
    includes = [f"-I{d}" for d in (source.parent, *INCLUDES)]
    # a wrapping toolchain adds link flags to a compile-only check; clang -Werror rejects them
    extra = ["-Wno-unused-command-line-argument"] if FAMILIES[compiler] == "clang" else []
    result = subprocess.run(
        [compiler, *FLAGS, *extra, *includes, str(source)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("compiler", COMPILERS)
@pytest.mark.parametrize("golden", ["tiny", "residual", "tinyFt", "tinySym"])
def test_goldens_compile(compiler: str, golden: str) -> None:
    _syntax_check(compiler, GOLDENS / f"{golden}.c")


@pytest.mark.parametrize("compiler", COMPILERS)
def test_golden_headers_share_a_translation_unit(compiler: str, tmp_path: Path) -> None:
    # one binary runs several programs: their headers' names must not clash
    source = tmp_path / "all.c"
    source.write_text(
        "".join(f'#include "{GOLDENS / name}.h"\n' for name in ("tiny", "residual", "tinyFt",
                                                              "tinySym"))
    )
    _syntax_check(compiler, source)


@pytest.mark.parametrize("compiler", COMPILERS)
@pytest.mark.parametrize(
    ("name", "ir"),
    [("har", har_ir), ("harRes", har_res_ir), ("harFt", har_ft_ir), ("harSym", har_sym_ir)],
)
def test_har_programs_compile(compiler: str, name: str, ir, tmp_path: Path) -> None:
    generate(ir(), name).write(tmp_path)
    _syntax_check(compiler, tmp_path / f"{name}.c")


@pytest.mark.parametrize("compiler", COMPILERS)
def test_variants_compile(compiler: str, tmp_path: Path) -> None:
    # no eval split (a NULL eval loader, one split fewer) and a keep conv without bias
    module = Tiny()
    module.conv = nn.Conv1d(2, 3, kernel_size=3, padding=1, bias=False)
    generate(tiny_ir(module, eval_split=False), "tiny").write(tmp_path / "variant")
    _syntax_check(compiler, tmp_path / "variant" / "tiny.c")
    # nn.Sequential children: node names _0, _1, ... become C-safe stems
    sequential = nn.Sequential(nn.Conv1d(2, 3, 3, padding=1), nn.ReLU(), nn.AvgPool1d(4),
                               nn.Flatten(), nn.Linear(3, 2))
    generate(tiny_ir(sequential), "tiny").write(tmp_path / "sequential")
    _syntax_check(compiler, tmp_path / "sequential" / "tiny.c")
    # a DAG finetune of three stages: two switches, each re-wiring the graph
    stages = (b.stage(1), b.stage(1, freeze=("conv1", "conv2")), b.stage(1))
    generate(tiny_ir(TinyResidual(), name="dagFt", stages=stages), "dagFt").write(
        tmp_path / "dagFt"
    )
    _syntax_check(compiler, tmp_path / "dagFt" / "dagFt.c")

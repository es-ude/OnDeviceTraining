"""Finds the repo-local Python files an example script imports, for the reference cache keys.

The c-bit-parity job caches the PyTorch reference outputs under keys built from file hashes
(.github/actions/parity-references/action.yml). A key that misses a module the script
imports would serve stale references after that module changed; the test of this module
checks every key against what `local_imports` finds. Stdlib only.
"""
from __future__ import annotations

import ast
from pathlib import Path


def _module_file(dotted: str, roots: list[Path]) -> list[Path]:
    """The files that importing `dotted` runs from the first root that has it: the module
    (or package `__init__.py`) and the `__init__.py` of every package on the way."""
    parts = dotted.split(".")
    for root in roots:
        target = root.joinpath(*parts)
        module = target.with_suffix(".py") if not target.is_dir() else target / "__init__.py"
        if not module.is_file():
            continue
        packages = [root.joinpath(*parts[:i]) / "__init__.py" for i in range(1, len(parts))]
        return [module] + [init for init in packages if init.is_file()]
    return []


def _imported_names(tree: ast.AST, package: Path) -> list[tuple[str, list[Path] | None]]:
    """Dotted names the tree imports, each with the roots to resolve it against (None: the
    default roots). A relative import resolves only against its own package directory."""
    names: list[tuple[str, list[Path] | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package
                for _ in range(node.level - 1):
                    base = base.parent
                prefix = f"{node.module}." if node.module else ""
                if node.module:
                    names.append((node.module, [base]))
                names += [(prefix + alias.name, [base]) for alias in node.names]
            else:
                # `from pkg import name` may name a submodule; a non-module name resolves to nothing.
                names.append((node.module, None))
                names += [(f"{node.module}.{alias.name}", None) for alias in node.names]
    return names


def local_imports(entry: Path, repo_root: Path) -> set[Path]:
    """The transitive closure of repo-local `.py` files `entry` imports (entry itself excluded).

    Names resolve against the repo root (the scripts put it on sys.path and import
    `examples._shared.x`), `examples/`, `examples/_shared/`, `python/` (the `odt` package)
    and the importing file's own directory. A name found in none of them is third-party or
    stdlib and is ignored.
    """
    repo_root = repo_root.resolve()
    shared_roots = [
        repo_root,
        repo_root / "examples",
        repo_root / "examples" / "_shared",
        repo_root / "python",
    ]
    entry = entry.resolve()
    found: set[Path] = set()
    pending = [entry]
    while pending:
        current = pending.pop()
        tree = ast.parse(current.read_text(), filename=str(current))
        for name, roots in _imported_names(tree, current.parent):
            for path in _module_file(name, roots or shared_roots + [current.parent]):
                path = path.resolve()
                if path != entry and path not in found:
                    found.add(path)
                    pending.append(path)
    return found


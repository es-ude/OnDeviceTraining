"""``uv run -m odt.ir2c <ir.json> --out <dir> [--program <name>]``: writes each
program's ``<name>.h`` and ``<name>.c`` into ``<dir>/<name>/``."""

import argparse
import sys
from pathlib import Path

from odt.ir import IrError, load, validate

from .generate import generate
from .errors import Ir2cError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="odt.ir2c", description=__doc__.split("\n")[0])
    parser.add_argument("ir", type=Path, help="the IR file odt.builder wrote")
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory, e.g. build/ir2c")
    parser.add_argument("--program", help="the program to generate (default: every one)")
    args = parser.parse_args(argv)
    try:
        ir = load(args.ir)
        # here, not only in generate: an IR without programs would generate nothing
        validate(ir)
        if not ir.programs():
            raise IrError(str(args.ir), "holds no program")
        programs = [args.program] if args.program is not None else ir.programs()
        generated = [generate(ir, name) for name in programs]
    except (IrError, Ir2cError) as err:
        print(f"ir2c: {err}", file=sys.stderr)
        return 2
    for g in generated:  # all or nothing: written only once every program generated
        g.write(args.out / g.name)
        print(f"wrote {args.out / g.name}/{g.name}.h and .c")
    return 0


if __name__ == "__main__":
    sys.exit(main())

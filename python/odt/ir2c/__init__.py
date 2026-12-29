"""ir2c: a program IR (``odt.ir``) in, a whole C training program out.

    uv run -m odt.ir2c har.ir.json --out build/ir2c

Torch-free: it reads only the IR file.
"""

from .errors import Ir2cError
from .generate import GeneratedC, generate

__all__ = ["GeneratedC", "Ir2cError", "generate"]

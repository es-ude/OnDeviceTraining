"""The error ir2c raises for an IR it can read but cannot turn into C."""


class Ir2cError(ValueError):
    """A valid IR that ir2c has no C for, such as a node type without an emitter.
    Kept apart from ``odt.ir.IrError`` so a caller can tell a malformed IR from a
    generator gap; the message reads the same: ``har/model/conv2: <reason>``."""

    def __init__(self, where: str, reason: str) -> None:
        super().__init__(f"{where}: {reason}")
        self.where = where
        self.reason = reason

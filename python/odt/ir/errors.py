"""The one error a malformed program IR raises."""


class IrError(ValueError):
    """An IR file or graph that ir2c cannot use. ``where`` is the graph key (or the
    file path), so the message reads ``har/model/conv2: <reason>``."""

    def __init__(self, where: str, reason: str) -> None:
        super().__init__(f"{where}: {reason}")
        self.where = where
        self.reason = reason

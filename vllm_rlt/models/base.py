"""Structural interfaces between a recurrent model and the loop runner."""

from typing import Protocol


class PackedLoopState(Protocol):
    def unpack(self) -> None: ...

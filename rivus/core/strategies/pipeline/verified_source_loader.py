"""VerifiedSourceLoader: an importlib loader that serves bytes the caller already hashed."""

from __future__ import annotations

from importlib.abc import SourceLoader


class VerifiedSourceLoader(SourceLoader):
    """Serves exactly the verified ``source`` bytes, so the file cannot change between the
    hash check and the import. Only :class:`AlphaSourceLoader` constructs one."""

    def __init__(self, filename: str, source: bytes) -> None:
        self._filename = filename
        self._source = source

    def get_filename(self, fullname: str) -> str:
        return self._filename

    def get_data(self, path: str) -> bytes:
        return self._source

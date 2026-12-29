"""Errors of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations


class MissingTradeTapeError(FileNotFoundError):
    """A game has no complete trade tape, so its bars cannot carry real traded volume.

    Carries ``game_id`` so a batch producer can name the offending game. Volume is never
    defaulted or carried forward: without a tape the game must fail.
    """

    def __init__(self, game_id: str, detail: str) -> None:
        self.game_id = game_id
        super().__init__(f"NBA game {game_id!r} has no usable trade tape: {detail}")

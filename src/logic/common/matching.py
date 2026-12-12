from __future__ import annotations
from collections.abc import Sequence
from itertools import islice

from ...interface import IPlayer, IPod, IRound
from .pairing import CommonPairing

from typing_extensions import override


class PairingRandom(CommonPairing):
    """Random Swiss pairing - not tied to any one game, since shuffling
    players into pods ignores pod size entirely."""

    IS_COMPLETE: bool = True
    # Random shuffles players into pods of any cap, so it supports any size.
    SUPPORTED_POD_SIZES = None

    @override
    def make_pairings(
        self, tour_round: IRound, players: set[IPlayer], pods: Sequence[IPod]
    ) -> set[IPlayer]:
        byes = self.assign_byes(tour_round, players, pods)
        active_players = sorted(players - byes, key=lambda p: p.uid)
        tour_round.rng("shuffle").shuffle(active_players)
        # PairingRandom ignores ratings for placement; assign_byes computes
        # the field ratings once internally when not passed one.

        queue = iter(active_players)
        for pod in pods:
            for p in islice(queue, pod.cap - len(pod._players)):
                pod.add_player(p)

        return players

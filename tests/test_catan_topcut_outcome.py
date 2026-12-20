"""Catan's top 7, 10 and 13 cuts copy Commander's: a play-in with seeded byes,
then a final of 4 where seed 1 picks its seat first.

Pattern: tests/test_commander_topcut_outcome.py. The final's seat order is the
play-in standings, which CatanRuleset.playoff_standings builds.
"""

import random
import unittest

from src.core import Tournament, TournamentAction, TournamentConfiguration
from src.interface import IGameResult
from src.logic.catan.rules import CatanRuleset

TournamentAction.LOGF = False  # type: ignore

# cut -> (byes, play-in tables as 1-based Swiss ranks)
_PLAY_IN = {
    7: (3, [(4, 5, 6, 7)]),
    10: (2, [(3, 6, 7, 10), (4, 5, 8, 9)]),
    13: (1, [(2, 7, 8, 13), (3, 6, 9, 12), (4, 5, 10, 11)]),
}


def _swiss(n: int, top_cut: int) -> Tournament:
    random.seed(1)
    t = Tournament(
        TournamentConfiguration(
            ruleset="CatanRuleset", auto_export=False, n_rounds=3, top_cut=top_cut
        )
    )
    t.add_player([f"P{i:02d}" for i in range(n)])
    for _ in range(3):
        t.create_pairings()
        t.random_results()
    return t


def _report(t: Tournament, pod, winner_idx: int) -> None:
    """The player at winner_idx wins 10 VP; the others score 2 VP."""
    vp = {p.uid: 10 if i == winner_idx else 2 for i, p in enumerate(pod.players)}
    t.report_match(
        pod, [IGameResult(frozenset({pod.players[winner_idx].uid}), tuple(vp.items()))]
    )


class TestCatanOddCuts(unittest.TestCase):
    def test_plays_every_stage_to_the_final(self):
        self.assertTrue(set(_PLAY_IN) <= set(CatanRuleset.PLAYOFFS))
        for top_cut, (n_byes, tables) in _PLAY_IN.items():
            with self.subTest(top_cut=top_cut):
                t = _swiss(16, top_cut)
                swiss = t.get_standings(t.tour_round)
                rank = {p: i + 1 for i, p in enumerate(swiss)}

                self.assertTrue(t.create_pairings())
                play_in = t.tour_round
                self.assertEqual(play_in.stage.value, top_cut)
                self.assertEqual(play_in.byes, set(swiss[:n_byes]))
                self.assertEqual(
                    sorted(tuple(rank[p] for p in pod.players) for pod in play_in.pods),
                    sorted(tables),
                )

                # The worst-seeded player of each table wins, so seed order
                # alone cannot make the final's order pass.
                winners = []
                for pod in play_in.pods:
                    worst = max(range(len(pod.players)), key=lambda i: rank[pod.players[i]])
                    _report(t, pod, worst)
                    winners.append(pod.players[worst])

                self.assertTrue(t.create_pairings())
                final = t.tour_round
                self.assertEqual(final.stage.value, 4)
                self.assertEqual(len(final.byes), 0)
                (pod,) = final.pods
                self.assertEqual(
                    list(pod.players)[:n_byes], swiss[:n_byes],
                    "bye holders pick seats first, in seed order",
                )
                self.assertEqual(set(pod.players), set(swiss[:n_byes]) | set(winners))
                # A tie on every final place keeps the seeds: the play-in
                # winners' extra game adds VP but must not outrank a bye holder.
                vps = [5] * 4
                vps[1] = 10
                t.report_match(pod, [IGameResult(
                    frozenset({pod.players[1].uid}),
                    tuple((p.uid, v) for p, v in zip(pod.players, vps)),
                )])
                order = t.get_standings(final)[:4]
                seats = list(pod.players)
                self.assertEqual(order, [seats[1]] + [seats[0]] + seats[2:])
                self.assertFalse(t.create_pairings())

    def test_field_smaller_than_cut_still_pairs(self):
        t = _swiss(12, 13)
        self.assertTrue(t.create_pairings())
        play_in = t.tour_round
        self.assertEqual(len(play_in.byes), 1)
        self.assertEqual(sorted(len(pod.players) for pod in play_in.pods), [3, 4, 4])


if __name__ == "__main__":
    unittest.main()

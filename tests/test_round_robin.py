import json
import unittest
from itertools import combinations

from src.core import Round, Tournament, TournamentAction, TournamentConfiguration
from src.logic.mtg.matching import berger_round

TournamentAction.LOGF = False

RR = "PairingRoundRobin"


def make(n, n_rounds=None, **config):
    n_rounds = n - 1 + n % 2 if n_rounds is None else n_rounds
    tour = Tournament(
        TournamentConfiguration(
            ruleset="Mtg1v1Ruleset",
            n_rounds=n_rounds,
            pairing_logics=[RR],
            **config,
        )
    )
    tour.add_player([f"P{i}" for i in range(n)])
    return tour


def play(tour, seed=None):
    """Pairs the next round, reports a result per table and returns the round."""
    assert tour.create_pairings(seed=seed)
    tour_round = tour.tour_round
    for pod in tour_round.pods:
        tour.report_win(pod.players[0])
    return tour_round


def meetings(rounds):
    return [
        frozenset(p.uid for p in pod.players) for r in rounds for pod in r.pods
    ]


class TestRoundRobin(unittest.TestCase):
    def test_berger_table_matches_fide_for_six(self):
        # FIDE C.05 Annex 1, 5-6 players.
        table = [
            [(i + 1, j + 1) for i, j in berger_round(6, r)] for r in range(5)
        ]
        self.assertEqual(
            table,
            [
                [(1, 6), (2, 5), (3, 4)],
                [(6, 4), (5, 3), (1, 2)],
                [(2, 6), (3, 1), (4, 5)],
                [(6, 5), (1, 4), (2, 3)],
                [(3, 6), (4, 2), (5, 1)],
            ],
        )

    def test_everyone_meets_everyone_once(self):
        for n in range(4, 10):
            with self.subTest(players=n):
                tour = make(n)
                rounds = [play(tour) for _ in range(tour.config.n_rounds)]
                self.assertEqual({r.logic.name for r in rounds}, {RR})
                met = meetings(rounds)
                uids = [p.uid for p in tour.players]
                self.assertEqual(len(met), len(set(met)))
                self.assertEqual(
                    set(met), {frozenset(x) for x in combinations(uids, 2)}
                )
                byes = [p.uid for r in rounds for p in r.byes]
                self.assertEqual(sorted(byes), sorted(uids) if n % 2 else [])
                self.assertFalse(tour.create_pairings())

    def test_schedule_rounds(self):
        logic = Tournament.get_pairing_logic(RR)
        self.assertEqual([logic.schedule_rounds(n) for n in (4, 5, 8)], [3, 5, 7])
        self.assertIsNone(
            Tournament.get_pairing_logic("Pairing1v1").schedule_rounds(4)
        )

    def test_offered_for_1v1_only(self):
        self.assertIn(
            RR, Tournament.selectable_pairing_logics([2], "Mtg1v1Ruleset")
        )
        self.assertNotIn(
            RR, Tournament.selectable_pairing_logics([4], "CommanderRuleset")
        )

    def test_same_players_and_seed_give_the_same_schedule(self):
        tour = make(7)
        data = json.loads(json.dumps(tour.serialize()))
        first = meetings([play(tour, seed=5) for _ in range(7)])
        again = Tournament.inflate(data)
        self.assertEqual(meetings([play(again, seed=5) for _ in range(7)]), first)

    def test_drop_gives_the_opponents_a_bye(self):
        tour = make(6)
        first = play(tour)
        gone = first.pods[0].players[0]
        tour.drop_player(gone)
        rounds = [first] + [play(tour) for _ in range(4)]
        for tour_round in rounds[1:]:
            self.assertEqual(len(tour_round.pods), 2)
            self.assertEqual(len(tour_round.byes), 1)
        met = meetings(rounds)
        self.assertEqual(len(met), len(set(met)))
        byed = [p.uid for r in rounds for p in r.byes]
        self.assertEqual(len(byed), len(set(byed)))

    def test_rounds_of_byes_only_are_complete(self):
        tour = make(4)
        first = play(tour)
        for p in [pod.players[0] for pod in first.pods]:
            tour.drop_player(p)
        rounds = [play(tour), play(tour)]
        self.assertTrue(all(r.done for r in rounds))
        self.assertEqual(len(tour.rounds), 3)
        self.assertEqual(len(meetings(rounds)), 1)
        self.assertEqual(sorted(len(r.byes) for r in rounds), [0, 2])

    def test_late_player_is_refused(self):
        tour = make(4)
        play(tour)
        with self.assertRaisesRegex(ValueError, "round robin"):
            tour.add_player("Late")
        self.assertEqual(len(tour.players), 4)

    def test_wrong_round_count_is_refused(self):
        tour = make(4, n_rounds=5)
        with self.assertRaisesRegex(ValueError, "3 rounds"):
            tour.create_pairings()
        tour.add_player("Fifth")  # round 1 is not paired yet
        self.assertTrue(tour.create_pairings())

    def test_repair_is_refused(self):
        tour = make(4)
        play(tour)
        tour.create_pairings()
        with self.assertRaisesRegex(ValueError, "do not depend"):
            tour.repair_pairings([], mode="open")

    def test_later_rounds_default_to_round_robin_and_survive_reload(self):
        tour = make(5)
        play(tour)
        second = play(tour)
        self.assertEqual(second.logic.name, RR)
        data = json.loads(json.dumps(tour.serialize()))
        self.assertEqual([r["logic"] for r in data["rounds"]], [RR, RR])
        rest = meetings([play(tour) for _ in range(3)])
        loaded = Tournament.inflate(data)
        self.assertEqual(meetings([play(loaded) for _ in range(3)]), rest)

    def test_table_and_seat_order_do_not_change_the_schedule(self):
        tour = make(6)
        first = play(tour)
        data = json.loads(json.dumps(tour.serialize()))
        rest = meetings([play(tour) for _ in range(4)])
        data["rounds"][0]["pods"].reverse()
        for pod in data["rounds"][0]["pods"]:
            pod["players"].reverse()
        del data["rounds"][0]["seed"]
        loaded = Tournament.inflate(data)
        self.assertEqual(meetings([play(loaded) for _ in range(4)]), rest)
        self.assertEqual(len(first.pods), 3)

    def test_top_cut_follows(self):
        tour = make(5, top_cut=4)
        for _ in range(5):
            play(tour)
        standings = tour.get_standings()
        semis = play(tour)
        self.assertEqual(semis.stage, Round.Stage.TOP_4)
        self.assertEqual(
            {frozenset(p.uid for p in pod.players) for pod in semis.pods},
            {
                frozenset({standings[0].uid, standings[3].uid}),
                frozenset({standings[1].uid, standings[2].uid}),
            },
        )
        self.assertEqual(play(tour).stage, Round.Stage.TOP_2)


if __name__ == "__main__":
    unittest.main()

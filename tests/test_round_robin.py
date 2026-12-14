import json
import os
import tempfile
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

    def test_every_field_size_from_2_to_16(self):
        for n in range(2, 17):
            with self.subTest(players=n):
                tour = make(n)
                everyone = sorted(p.uid for p in tour.players)
                rounds = [play(tour) for _ in range(n - 1 + n % 2)]
                for tour_round in rounds:
                    seated = [p.uid for pod in tour_round.pods for p in pod.players]
                    byes = [p.uid for p in tour_round.byes]
                    # Every player is in the round exactly once.
                    self.assertEqual(sorted(seated + byes), everyone)
                    self.assertEqual(len(byes), n % 2)
                    self.assertTrue(all(len(pod) == 2 for pod in tour_round.pods))
                met = meetings(rounds)
                self.assertEqual(len(met), n * (n - 1) // 2)
                self.assertEqual(
                    set(met), {frozenset(x) for x in combinations(everyone, 2)}
                )
                byes = sorted(p.uid for r in rounds for p in r.byes)
                self.assertEqual(byes, everyone if n % 2 else [])
                self.assertFalse(tour.create_pairings())

    def test_drops_in_several_rounds_and_two_at_once(self):
        # Rounds (from 0) before which that many players drop; a `live` drop
        # happens while the round is paired and unreported.
        for n in (6, 7, 8, 9, 12, 13):
            for live in (False, True):
                with self.subTest(players=n, live=live):
                    self._run_drops(n, {1: 1, 2: 2, n - 3: 1}, live)

    def _run_drops(self, n, drops, live):
        tour = make(n)
        everyone = {p.uid for p in tour.players}
        gone, rounds, expected = set(), [], set()
        for seq in range(n - 1 + n % 2):

            def drop():
                staying = sorted(
                    (p for p in tour.players if p.uid not in gone),
                    key=lambda p: p.uid,
                )
                for p in staying[: drops.get(seq, 0)]:
                    tour.drop_player(p)
                    gone.add(p.uid)

            if not live:
                drop()
            self.assertTrue(tour.create_pairings())
            tour_round = tour.tour_round
            paired = everyone - {p.uid for p in tour_round.dropped_players}
            if live:
                drop()
            for pod in tour_round.pods:
                tour.report_win(pod.players[0])
            seated = [p.uid for pod in tour_round.pods for p in pod.players]
            byes = [p.uid for p in tour_round.byes]
            self.assertEqual(sorted(seated + byes), sorted(paired))
            self.assertTrue(all(len(pod) == 2 for pod in tour_round.pods))
            self.assertTrue(tour_round.done)
            rounds.append(tour_round)
        met = meetings(rounds)
        self.assertEqual(len(met), len(set(met)))  # no rematch
        stayed = everyone - gone
        self.assertTrue(
            {frozenset(x) for x in combinations(stayed, 2)} <= set(met)
        )
        self.assertEqual(len(gone), sum(drops.values()))
        self.assertFalse(tour.create_pairings())

    def test_save_and_load_mid_event_through_the_log(self):
        for n in (7, 8):
            with self.subTest(players=n), tempfile.TemporaryDirectory() as tmp:
                self._run_logged(n, os.path.join(tmp, "event.json"))

    def _run_logged(self, n, path):
        def reload(tour):
            Tournament.CACHE.pop(tour.uid)  # as a fresh process would
            return TournamentAction.load(path)

        TournamentAction.LOGF = path
        self.addCleanup(setattr, TournamentAction, "LOGF", False)
        tour = make(n, top_cut=4)
        rounds = n - 1 + n % 2
        gone = None
        for seq in range(rounds):
            if seq == 2:
                gone = min(tour.players, key=lambda p: p.uid)
                tour.drop_player(gone)
                gone = gone.uid
                tour = reload(tour)
            self.assertTrue(tour.create_pairings())
            tour = reload(tour)  # paired, nothing reported
            for uid in [pod.players[0].uid for pod in tour.tour_round.pods]:
                pod = next(
                    pod
                    for pod in tour.tour_round.pods
                    if uid in {p.uid for p in pod.players}
                )
                tour.report_win(next(p for p in pod.players if p.uid == uid))
                tour = reload(tour)  # part of the round reported
            self.assertTrue(tour.tour_round.done)
        met = meetings(tour.rounds)
        self.assertEqual(len(met), len(set(met)))
        stayed = {p.uid for p in tour.players} - {gone}
        self.assertTrue({frozenset(x) for x in combinations(stayed, 2)} <= set(met))
        for stage in (Round.Stage.TOP_4, Round.Stage.TOP_2):
            self.assertEqual(play(tour).stage, stage)
            tour = reload(tour)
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
        for n_rounds in (2, 5):
            tour = make(4, n_rounds=n_rounds)
            with self.assertRaisesRegex(ValueError, "3 rounds"):
                tour.create_pairings()
            self.assertEqual(tour.tour_round.pods, [])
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

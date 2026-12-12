"""Pairing into a round under way never changes a table that has reported."""

import json
import random
import unittest
from unittest import mock

from src.core import Round, Tournament, TournamentAction, TournamentConfiguration
from src.logic.commander import rules

TournamentAction.LOGF = False  # type: ignore

COMMANDER_LOGICS = (
    "PairingRandom",
    "PairingSnake",
    "PairingDefault",
    "PairingMinimizeRematches",
)


def event(n, ruleset="CommanderRuleset", rounds=3, logic=None, **config):
    if logic:
        config["pairing_rounds"] = [{"logic": logic}] * rounds
    t = Tournament(
        TournamentConfiguration(
            auto_export=False, ruleset=ruleset, n_rounds=rounds, **config
        )
    )
    t.add_player([f"P{i}" for i in range(n)])
    return t


def live(t) -> Round:
    r = t.last_round
    assert r is not None
    return r


def play(t) -> Round:
    """Pairs and finishes one round, then pairs the live one."""
    t.create_pairings(1)
    t.random_results()
    t.create_pairings()
    return live(t)


def report(t, *pods):
    for pod in pods:
        t.report_match(pod, t.ruleset.random_report(pod))


def played(r):
    """Table number, players in seat order and report of each reported table."""
    return {p.uid: (p.table, list(p._players), p.games) for p in r.pods if p.done}


def tables(r):
    return [(p.uid, list(p._players), p.games) for p in r.pods], set(r._byes)


class LiveRoundTestCase(unittest.TestCase):
    def setUp(self):
        random.seed(0)

    def assertAllPlacedOnce(self, t, r):
        uids = [u for pod in r.pods for u in pod._players] + list(r._byes)
        self.assertCountEqual(uids, t._players)


class TestLatePlayers(LiveRoundTestCase):
    def test_reported_tables_keep_players_and_seats(self):
        for rule in ("average_seat", "seat_counts"):
            for logic in COMMANDER_LOGICS:
                for late in (3, 4, 8):
                    with self.subTest(rule=rule, logic=logic, late=late):
                        t = event(16, logic=logic, seat_rule=rule)
                        r = play(t)
                        for pod in r.pods:  # an order no seat rule would repeat
                            pod.reorder_players([3, 2, 1, 0])
                        # The last table too: it must not be renumbered.
                        report(t, r.pods[0], r.pods[3])
                        before = played(r)
                        t.add_player([f"L{i}" for i in range(late)])
                        self.assertTrue(t.create_pairings())
                        self.assertEqual(played(r), before)
                        self.assertAllPlacedOnce(t, r)
                        self.assertEqual(r.seat_rule, rule)

    def test_the_saved_log_keeps_them_too(self):
        t = event(12)
        r = play(t)
        r.pods[0].reorder_players([3, 2, 1, 0])
        report(t, r.pods[0])
        before = t.serialize()["rounds"][1]["pods"][0]
        t.add_player(["L0", "L1", "L2", "L3"])
        t.create_pairings()
        data = json.loads(json.dumps(t.serialize()))
        self.assertEqual(data["rounds"][1]["pods"][0], json.loads(json.dumps(before)))

    def test_other_games(self):
        for ruleset, late in (("Mtg1v1Ruleset", 2), ("CatanRuleset", 3)):
            with self.subTest(ruleset=ruleset):
                t = event(12, ruleset)
                r = play(t)
                report(t, r.pods[0], r.pods[-1])
                before = played(r)
                t.add_player([f"L{i}" for i in range(late)])
                self.assertTrue(t.create_pairings())
                self.assertEqual(played(r), before)
                self.assertAllPlacedOnce(t, r)

    def test_unplayed_tables_follow_the_rounds_recorded_rule(self):
        t = event(12, seat_rule="seat_counts")
        r = play(t)
        report(t, r.pods[0])
        data = t.config.serialize()
        data["seat_rule"] = "average_seat"
        t.config = TournamentConfiguration.inflate(data)
        t.add_player(["L0", "L1", "L2", "L3"])
        with mock.patch.object(
            rules, "assign_seats_by_count", wraps=rules.assign_seats_by_count
        ) as by_count:
            t.create_pairings()
        self.assertEqual(r.seat_rule, "seat_counts")
        self.assertCountEqual([c.args[0] for c in by_count.call_args_list], r.pods[1:])

    def test_refused_when_only_a_reported_table_could_make_room(self):
        for late in (1, 2, 5):
            with self.subTest(late=late):
                t = event(12, allow_bye=False)
                r = play(t)
                report(t, r.pods[0])
                t.add_player([f"L{i}" for i in range(late)])
                before = tables(r)
                with self.assertRaisesRegex(ValueError, "already reported"):
                    t.create_pairings()
                self.assertEqual(tables(r), before)

    def test_late_player_gets_a_bye_the_config_allows(self):
        t = event(12, allow_bye=True, max_byes=2)
        r = play(t)
        report(t, r.pods[0])
        before = played(r)
        t.add_player([f"L{i}" for i in range(5)])
        t.create_pairings()
        self.assertEqual(played(r), before)
        self.assertEqual(len(r.byes), 1)
        self.assertAllPlacedOnce(t, r)


class TestHandFilledTables(LiveRoundTestCase):
    def test_reported_hand_filled_table_stays(self):
        for logic in COMMANDER_LOGICS:
            with self.subTest(logic=logic):
                t = event(16, logic=logic)
                t.create_pairings(1)
                t.random_results()
                t.new_round()
                r = live(t)
                players = sorted(t.players, key=lambda p: p.name)
                t.manual_pod(players[:4])
                t.manual_pod(players[4:6])  # open: the pairing fills it
                report(t, r.pods[0])
                before = played(r)
                t.create_pairings()
                self.assertEqual(played(r), before)
                self.assertAllPlacedOnce(t, r)

    def test_late_table_by_hand_changes_no_other(self):
        t = event(12)
        r = play(t)
        report(t, r.pods[0])
        before = tables(r)[0]
        t.manual_pod(t.add_player(["L0", "L1", "L2"]))
        self.assertEqual(tables(r)[0][:3], before)

    def test_hand_moves_refuse_a_reported_table(self):
        t = event(12)
        r = play(t)
        report(t, r.pods[0])
        (late,) = t.add_player("L")
        seated, other = r.pods[0].players[0], r.pods[1].players[0]
        before = tables(r)
        for move in (
            lambda: t.manual_pod([late, seated]),
            lambda: t.move_player_to_pod(r.pods[0], [late], manual=True),
            lambda: t.move_player_to_pod(r.pods[1], [other, late, seated], manual=True),
        ):
            with self.assertRaisesRegex(ValueError, "already reported"):
                move()
            self.assertEqual(tables(r), before)
        t.move_player_to_pod(r.pods[1], [late], manual=True)
        self.assertIs(late.pod(r), r.pods[1])


class TestRepair(LiveRoundTestCase):
    def test_every_mode_keeps_reported_tables(self):
        for rule in ("average_seat", "seat_counts"):
            for mode in ("swap", "rank", "pods", "open"):
                with self.subTest(rule=rule, mode=mode):
                    t = event(16, logic="PairingDefault", seat_rule=rule)
                    r = play(t)
                    for pod in r.pods:
                        pod.reorder_players([3, 2, 1, 0])
                    report(t, r.pods[0], r.pods[3])
                    before = played(r)
                    moving = [r.pods[1].players[0], r.pods[2].players[0]]
                    t.repair_pairings(moving, mode, apply=True)
                    self.assertEqual(played(r), before)
                    self.assertAllPlacedOnce(t, r)


class TestPlayoffs(LiveRoundTestCase):
    def semifinal(self, ruleset):
        t = event(20, ruleset, rounds=2, top_cut=16, allow_bye=False)
        t.create_pairings(1)
        t.random_results()
        r = play(t)
        self.assertEqual(r.stage.value, 16)
        report(t, r.pods[0], r.pods[3])
        return t, r

    def test_late_player_is_below_the_cut(self):
        for ruleset in ("CommanderRuleset", "CatanRuleset"):
            with self.subTest(ruleset=ruleset):
                t, r = self.semifinal(ruleset)
                before = tables(r)
                (late,) = t.add_player("L")
                self.assertTrue(t.create_pairings())
                self.assertEqual(tables(r), before)
                self.assertIn(late, r.disabled_players)

    def test_late_player_who_ties_does_not_displace_a_finalist(self):
        t, r = self.semifinal("CommanderRuleset")
        (late,) = t.add_player("L")
        standings = t.get_standings(t.rounds[1])
        standings.remove(late)
        with mock.patch.object(t, "get_standings", return_value=[late, *standings]):
            self.assertTrue(t.create_pairings())
        self.assertFalse(r.disabled_players & {p for pod in r.pods for p in pod.players})
        self.assertIn(late, r.disabled_players)

    def test_open_seats_are_filled_from_the_benched_only(self):
        t, r = self.semifinal("CommanderRuleset")
        benched = [*r.pods[1].players[:3], r.pods[2].players[0]]
        t.bench_players(benched)
        before = played(r)
        t.create_pairings()
        self.assertEqual(played(r), before)
        self.assertEqual([len(p) for p in r.pods], [4] * 4)


if __name__ == "__main__":
    unittest.main()

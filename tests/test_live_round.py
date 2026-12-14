"""Pairing into a round under way never changes a table already in play."""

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

    def test_tables_in_play_keep_players_seats_and_number(self):
        for rule in ("average_seat", "seat_counts"):
            for logic in COMMANDER_LOGICS:
                for reported in (0, 1):
                    with self.subTest(rule=rule, logic=logic, reported=reported):
                        t = event(16, logic=logic, seat_rule=rule)
                        r = play(t)
                        for pod in r.pods:
                            pod.reorder_players([3, 2, 1, 0])
                        report(t, *r.pods[:reported])
                        before = tables(r)[0]
                        t.add_player([f"L{i}" for i in range(8)])
                        self.assertTrue(t.create_pairings())
                        self.assertEqual(tables(r)[0][:4], before)
                        self.assertAllPlacedOnce(t, r)

    def test_open_table_without_a_late_player_keeps_its_seats(self):
        for logic in COMMANDER_LOGICS:
            with self.subTest(logic=logic):
                t = event(16, logic=logic)
                r = play(t)
                for pod in r.pods:
                    pod.reorder_players([3, 2, 1, 0])
                t.toggle_bye([r.pods[1].players[0], r.pods[2].players[0]])
                before = tables(r)[0]
                (late,) = t.add_player("L")
                self.assertTrue(t.create_pairings())
                self.assertAllPlacedOnce(t, r)
                after = tables(r)[0]
                changed = [i for i in range(4) if after[i] != before[i]]
                self.assertEqual(changed, [r.pods.index(late.pod(r))])

    def test_open_catan_table_without_a_late_player_keeps_its_play_order(self):
        for order in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
            with self.subTest(order=order):
                t = event(16, "CatanRuleset")
                r = play(t)
                absent = [r.pods[0].players[0], r.pods[2].players[0]]
                t.bench_players(absent)
                t.toggle_game_loss(absent)
                for pod in (r.pods[0], r.pods[2]):
                    pod.reorder_players(order)
                before = tables(r)[0]
                (late,) = t.add_player("L")
                self.assertTrue(t.create_pairings())
                after = tables(r)[0]
                changed = [i for i in range(4) if after[i] != before[i]]
                self.assertEqual(changed, [r.pods.index(late.pod(r))])

    def test_new_tables_follow_the_rounds_recorded_rule(self):
        t = event(12, seat_rule="seat_counts")
        r = play(t)
        data = t.config.serialize()
        data["seat_rule"] = "average_seat"
        t.config = TournamentConfiguration.inflate(data)
        t.add_player(["L0", "L1", "L2", "L3"])
        with mock.patch.object(
            rules, "assign_seats_by_count", wraps=rules.assign_seats_by_count
        ) as by_count:
            t.create_pairings()
        self.assertEqual(r.seat_rule, "seat_counts")
        self.assertEqual([c.args[0] for c in by_count.call_args_list], r.pods[3:])


class TestLateByes(LiveRoundTestCase):
    def cases(self):
        for logic in COMMANDER_LOGICS:
            for late in (1, 2):
                for reported in (0, 1):
                    with self.subTest(logic=logic, late=late, reported=reported):
                        yield logic, late, reported

    def test_late_players_only_a_bye_can_place_get_it(self):
        for logic, late, reported in self.cases():
            t = event(12, logic=logic, allow_bye=True, max_byes=2)
            r = play(t)
            report(t, *r.pods[:reported])
            before = tables(r)[0]
            players = t.add_player([f"L{i}" for i in range(late)])
            self.assertTrue(t.create_pairings())
            self.assertEqual(tables(r), (before, {p.uid for p in players}))

    def test_refused_when_the_config_allows_no_byes(self):
        for logic, late, reported in self.cases():
            t = event(12, logic=logic, allow_bye=False)
            r = play(t)
            report(t, *r.pods[:reported])
            t.add_player([f"L{i}" for i in range(late)])
            before = tables(r)
            with self.assertRaisesRegex(
                ValueError, f"^{late} players cannot be seated .* with no byes"
            ):
                t.create_pairings()
            self.assertEqual(tables(r), before)

    def test_byes_already_given_count_towards_the_limit(self):
        # 14 players: 12 seated and 2 byes. 5 more fill one table of 4, which
        # leaves a third bye.
        for late in (1, 2, 5):
            for reported in (0, 1):
                with self.subTest(late=late, reported=reported):
                    t = event(14, allow_bye=True, max_byes=2)
                    r = play(t)
                    self.assertEqual(len(r.byes), 2)
                    report(t, *r.pods[:reported])
                    t.add_player([f"L{i}" for i in range(late)])
                    before = tables(r)
                    with self.assertRaisesRegex(
                        ValueError, r"up to 2 byes \(2 already given\)"
                    ):
                        t.create_pairings()
                    self.assertEqual(tables(r), before)

    def test_table_filled_past_its_size_adds_no_seats_for_late_players(self):
        for logic in COMMANDER_LOGICS:
            for allow_bye in (True, False):
                with self.subTest(logic=logic, allow_bye=allow_bye):
                    t = event(12, logic=logic, allow_bye=allow_bye, max_byes=2)
                    r = play(t)
                    (fifth,) = t.add_player("P12")
                    t.move_player_to_pod(r.pods[0], fifth, manual=True)
                    before = tables(r)
                    late = t.add_player(["L0", "L1"])
                    if allow_bye:
                        self.assertTrue(t.create_pairings())
                        self.assertEqual(
                            tables(r), (before[0], {p.uid for p in late})
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "no byes"):
                            t.create_pairings()
                        self.assertEqual(tables(r), before)

    def test_tables_of_three_replace_byes_past_the_limit(self):
        t = event(14, allow_bye=True, max_byes=2)
        r = play(t)
        t.add_player([f"L{i}" for i in range(6)])
        self.assertTrue(t.create_pairings())
        self.assertEqual([len(p) for p in r.pods], [4, 4, 4, 3, 3])
        self.assertEqual(len(r.byes), 2)

    def test_1v1(self):
        for reported in (0, 1):
            with self.subTest(reported=reported):
                t = event(8, "Mtg1v1Ruleset", max_byes=1)
                r = play(t)
                report(t, *r.pods[:reported])
                before = tables(r)[0]
                (late,) = t.add_player("L0")
                self.assertTrue(t.create_pairings())
                self.assertEqual(tables(r), (before, {late.uid}))
                t.add_player("L1")  # the round's only bye is taken
                with self.assertRaisesRegex(
                    ValueError, r"up to 1 byes \(1 already given\)"
                ):
                    t.create_pairings()
                self.assertEqual(tables(r), (before, {late.uid}))

    def test_1v1_late_player_joins_one_of_two_open_tables(self):
        t = event(8, "Mtg1v1Ruleset")
        r = play(t)
        t.toggle_bye([r.pods[0].players[0], r.pods[1].players[0]])
        t.add_player("L")
        self.assertTrue(t.create_pairings())
        self.assertCountEqual([len(p) for p in r.pods], [2, 2, 2, 1])
        self.assertAllPlacedOnce(t, r)

    def test_1v1_player_joins_the_open_table_without_a_rematch(self):
        t = event(8, "Mtg1v1Ruleset")
        r = play(t)
        met, absent = r.pods[0].players
        (returning,) = {*met.pod(t.rounds[0]).players} - {met}
        t.bench_players(absent)
        t.toggle_game_loss(absent)
        (new,) = {*returning.pod(r).players} - {returning}
        t.bench_players(returning)
        self.assertTrue(t.create_pairings())
        self.assertIs(returning.pod(r), new.pod(r))
        self.assertEqual(r.pods[0].players, [met])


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

    def test_game_loss_finalist_is_not_seated_again(self):
        for ruleset_stage in (16, 4):
            with self.subTest(stage=ruleset_stage):
                t = event(20, rounds=2, top_cut=ruleset_stage, allow_bye=False)
                t.create_pairings(1)
                t.random_results()
                r = play(t)
                self.assertEqual(r.stage.value, ruleset_stage)
                absent = r.pods[0].players[0]
                t.bench_players(absent)
                t.toggle_game_loss(absent)
                if ruleset_stage == 16:
                    report(t, *r.pods[:3])
                before = tables(r)
                t.add_player("L")
                self.assertTrue(t.create_pairings())
                self.assertEqual(tables(r), before)

    def test_finalist_without_an_open_seat_is_refused(self):
        t, r = self.semifinal("CommanderRuleset")
        benched = r.pods[1].players[0]
        t.bench_players(benched)
        report(t, r.pods[1])
        before = tables(r)
        with self.assertRaisesRegex(ValueError, "1 players cannot be seated"):
            t.create_pairings()
        self.assertEqual(tables(r), before)

    def bracket(self, n=20):
        t = event(n, "Mtg1v1Ruleset", rounds=2, top_cut=4)
        t.create_pairings(1)
        t.random_results()
        r = play(t)
        self.assertEqual(r.stage.value, 4)
        return t, r

    def test_bracket_game_loss_leaves_the_opponent_at_their_table(self):
        t, r = self.bracket()
        report(t, r.pods[1])
        absent = r.pods[0].players[0]
        t.bench_players(absent)
        t.toggle_game_loss(absent)
        before = tables(r)
        t.add_player("L")
        self.assertTrue(t.create_pairings())
        self.assertEqual(tables(r), before)

    def test_bracket_benched_finalists_return_to_their_opponents(self):
        for reported in (0, 1):
            with self.subTest(reported=reported):
                t, r = self.bracket()
                report(t, *r.pods[2 - reported:])
                benched = [pod.players[0] for pod in r.pods if not pod.done]
                before = [(pod.uid, set(pod._players)) for pod in r.pods]
                t.bench_players(benched)
                self.assertTrue(t.create_pairings())
                self.assertEqual(
                    [(pod.uid, set(pod._players)) for pod in r.pods], before
                )
                self.assertFalse(r.byes)

    def seven_player_bracket(self):
        """A quarterfinal of 7, not yet paired, and its seeds in order."""
        t = event(7, "Mtg1v1Ruleset", rounds=2, top_cut=8)
        t.create_pairings(1)
        t.random_results()
        t.create_pairings()
        t.random_results()
        t.new_round()
        r = live(t)
        self.assertEqual(r.stage.value, 8)
        return t, r, t.get_standings(t.rounds[1])

    def assertSevenPlayerBracket(self, r, seeds):
        # A bracket of 8 pairs 1-8, 4-5, 2-7 and 3-6; there is no seed 8.
        self.assertCountEqual(
            [set(pod.players) for pod in r.pods],
            [{seeds[a - 1], seeds[b - 1]} for a, b in ((4, 5), (2, 7), (3, 6))],
        )
        self.assertEqual(r.byes, {seeds[0]})

    def test_bracket_walkover_bye_next_to_a_hand_filled_table(self):
        t, r, seeds = self.seven_player_bracket()
        t.manual_pod(seeds[3:5])
        self.assertTrue(t.create_pairings())
        self.assertSevenPlayerBracket(r, seeds)

    def test_bracket_walkover_bye_is_given_again(self):
        t, r, seeds = self.seven_player_bracket()
        t.create_pairings()
        t.toggle_bye(seeds[0])
        self.assertTrue(t.create_pairings())
        self.assertSevenPlayerBracket(r, seeds)

    def test_late_player_does_not_join_a_cut_larger_than_the_field(self):
        for ruleset, n, cut in (("Mtg1v1Ruleset", 7, 8), ("CommanderRuleset", 15, 16)):
            with self.subTest(ruleset=ruleset):
                t = event(n, ruleset, rounds=2, top_cut=cut)
                t.create_pairings(1)
                t.random_results()
                r = play(t)
                self.assertEqual(r.stage.value, cut)
                before = tables(r)
                (late,) = t.add_player("L")
                self.assertTrue(t.create_pairings())
                self.assertEqual(tables(r), before)
                self.assertIn(late, r.disabled_players)

    def seeded_byes(self, cut):
        t = event(20, rounds=2, top_cut=cut)
        t.create_pairings(1)
        t.random_results()
        r = play(t)
        self.assertEqual(r.stage.value, cut)
        return t, r, t.get_standings(t.rounds[1])[0]

    def test_late_player_does_not_give_a_seed_their_bye_back(self):
        t, r, seed = self.seeded_byes(7)
        t.toggle_game_loss(seed)
        before = tables(r)
        t.add_player("L")
        self.assertTrue(t.create_pairings())
        self.assertEqual(tables(r), before)
        self.assertEqual(r.game_loss, [seed])

    def test_late_player_does_not_give_a_seated_seed_a_bye(self):
        t, r, seed = self.seeded_byes(10)
        pod, benched = r.pods[0], r.pods[0].players[0]
        t.bench_players(benched)
        t.move_player_to_pod(pod, seed)
        t.toggle_bye(benched)
        before = tables(r)
        t.add_player("L")
        self.assertTrue(t.create_pairings())
        self.assertEqual(tables(r), before)
        self.assertNotIn(seed, r.byes)

    def test_bracket_finalist_whose_seat_is_taken_is_refused(self):
        t, r = self.bracket()
        t.bench_players(r.pods[0].players[0])
        t.move_player_to_pod(r.pods[0], r.pods[1].players[0])
        before = tables(r)
        with self.assertRaisesRegex(ValueError, "no open seat"):
            t.create_pairings()
        self.assertEqual(tables(r), before)

    def test_dropped_finalist_keeps_their_place_in_the_cut(self):
        for ruleset, n, cut in (
            ("CommanderRuleset", 20, 16),
            ("CatanRuleset", 20, 16),
            ("Mtg1v1Ruleset", 8, 4),
        ):
            for benched, game_loss, reported in (
                (False, False, 1),
                (True, True, 1),
                (True, False, 1),
                (True, False, 0),
            ):
                with self.subTest(
                    ruleset=ruleset,
                    benched=benched,
                    game_loss=game_loss,
                    reported=reported,
                ):
                    t = event(n, ruleset, rounds=2, top_cut=cut)
                    t.create_pairings(1)
                    t.random_results()
                    r = play(t)
                    self.assertEqual(r.stage.value, cut)
                    report(t, *r.pods[1 : 1 + reported])
                    dropped = r.pods[0].players[0]
                    if benched:
                        t.bench_players(dropped)
                    if game_loss:
                        t.toggle_game_loss(dropped)
                    t.drop_player(dropped)
                    before = tables(r)
                    if r.done:  # 1v1: the opponent wins, which ends the round
                        self.assertEqual(ruleset, "Mtg1v1Ruleset")
                        continue
                    t.add_player("L")
                    self.assertTrue(t.create_pairings())
                    self.assertEqual(tables(r), before)
                    self.assertFalse(r.unassigned)

    def test_table_that_reported_without_a_dropped_finalist(self):
        for ruleset in ("CommanderRuleset", "CatanRuleset"):
            with self.subTest(ruleset=ruleset):
                t, r = self.semifinal(ruleset)
                dropped = r.pods[1].players[0]
                t.bench_players(dropped)
                t.drop_player(dropped)
                report(t, r.pods[1])
                before = tables(r)
                t.add_player("L")
                self.assertTrue(t.create_pairings())
                self.assertEqual(tables(r), before)

    def sat_out_the_last_swiss_round(self):
        """A top 16, not yet paired, whose rank 6 player missed round 3."""
        t = event(20, rounds=3, top_cut=16, allow_bye=False)
        t.create_pairings(1)
        t.random_results()
        t.create_pairings()
        t.random_results()
        t.create_pairings()
        absent = t.get_standings(t.rounds[1])[0]
        t.bench_players(absent)
        t.random_results()
        standings = t.get_standings(t.rounds[2])
        standings.remove(absent)
        standings.insert(5, absent)
        patch = mock.patch.object(t, "get_standings", return_value=standings)
        patch.start()
        self.addCleanup(patch.stop)
        t.new_round()
        r = live(t)
        self.assertEqual(r.stage.value, 16)
        return t, r, standings

    def test_finalist_who_sat_out_the_last_swiss_round_is_seated_again(self):
        t, r, standings = self.sat_out_the_last_swiss_round()
        t.create_pairings()
        self.assertEqual(r.seated, set(standings[:16]))
        t.bench_players(standings[5])
        self.assertTrue(t.create_pairings())
        self.assertEqual(r.seated, set(standings[:16]))

    def test_finalist_who_sat_out_joins_a_hand_started_round(self):
        t, r, standings = self.sat_out_the_last_swiss_round()
        t.manual_pod(standings[1:5])
        self.assertTrue(t.create_pairings())
        self.assertEqual(r.seated, set(standings[:16]))

    def test_refused_bracket_pairing_leaves_no_empty_table(self):
        t = event(20, "Mtg1v1Ruleset", rounds=2, top_cut=8)
        t.create_pairings(1)
        t.random_results()
        r = play(t)
        self.assertEqual(r.stage.value, 8)
        first, second, _, last = r.pods
        t.bench_players(last.players)
        t.bench_players(first.players[0])
        t.move_player_to_pod(first, second.players[0])
        before = tables(r)
        with self.assertRaisesRegex(ValueError, "no open seat"):
            t.create_pairings()
        self.assertEqual(tables(r), before)

    def test_dropped_bye_finalist_keeps_their_place_in_the_cut(self):
        t = event(20, rounds=2, top_cut=10)
        t.create_pairings(1)
        t.random_results()
        r = play(t)
        self.assertEqual(len(r.byes), 2)
        t.drop_player(next(iter(r.byes)))
        before = tables(r)
        t.add_player("L")
        self.assertTrue(t.create_pairings())
        self.assertEqual(tables(r), before)


if __name__ == "__main__":
    unittest.main()

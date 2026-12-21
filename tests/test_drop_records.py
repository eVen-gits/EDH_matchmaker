"""Each round's record of who had dropped or was disabled stays its own."""

import json
import random
import unittest
from uuid import UUID

from src.core import Tournament, TournamentAction, TournamentConfiguration

TournamentAction.LOGF = False


def event(ruleset, n, rounds, cut=0, fixed_uids=False):
    """An event with its Swiss rounds played, and its players in standings order.

    fixed_uids gives the players UUIDs 1 to n: the pairings and the ties they
    decide then come out the same on every run.
    """
    random.seed(0)
    t = Tournament(
        TournamentConfiguration(
            ruleset=ruleset,
            n_rounds=rounds,
            top_cut=TournamentConfiguration.TopCut(cut),
            allow_bye=True,
            auto_export=False,
        )
    )
    t.add_player(
        [(f"N{i}", UUID(int=i + 1)) if fixed_uids else f"N{i}" for i in range(n)]
    )
    for _ in range(rounds):
        t.create_pairings(1)
        t.random_results()
    return t, t.get_standings()


def bracket(cut):
    return event("Mtg1v1Ruleset", 16, 4, cut)


def win_higher_seeds(t, seeds):
    for pod in t.tour_round.pods:
        t.report_win(min(pod.players, key=seeds.index))


def tables(t):
    return {frozenset(p.name for p in pod.players) for pod in t.tour_round.pods}


def names(*players):
    return frozenset(p.name for p in players)


def without_cuts(data):
    """The log as a version before the saved cuts wrote it."""
    for r in data["rounds"]:
        r.pop("disabled_before_cut", None)
        r.pop("cut", None)


def reload(t):
    data = json.loads(json.dumps(t.serialize()))
    Tournament.CACHE.clear()
    return Tournament.inflate(data)


class TestRoundRecords(unittest.TestCase):
    def test_later_drop_leaves_earlier_rounds_alone(self):
        for ruleset in ("CommanderRuleset", "Mtg1v1Ruleset", "CatanRuleset"):
            with self.subTest(ruleset=ruleset):
                t, (a, b, c, *_) = event(ruleset, 16, 4)
                swiss = t.rounds[3]
                t.config.n_rounds = 6
                t.drop_player(a)  # before the next round: part of round 4's record
                t.disable_player(b)
                t.create_pairings()
                t.drop_player(c)
                self.assertEqual(
                    [r.dropped_players for r in t.rounds],
                    [set(), set(), set(), {a}, {a, c}],
                )
                self.assertEqual(swiss.disabled_players, {b})
                t.disable_player(b, set_disabled=False)
                self.assertEqual(swiss.disabled_players, {b})
                self.assertEqual(
                    [r["dropped"] for r in reload(t).serialize()["rounds"]][:4],
                    [[], [], [], [str(a.uid)]],
                )

    def test_round_created_while_an_earlier_one_is_selected(self):
        t, (a, *_) = event("CommanderRuleset", 16, 2)
        t.config.n_rounds = 3
        t.drop_player(a)
        t.tour_round = t.rounds[0]
        t.create_pairings()
        self.assertEqual(t.tour_round.dropped_players, {a})
        self.assertIsNone(a.pod(t.tour_round))

    def test_change_made_while_a_reopened_earlier_round_is_selected(self):
        for ruleset in ("CommanderRuleset", "Mtg1v1Ruleset"):
            for action in ("drop_player", "disable_player"):
                with self.subTest(ruleset=ruleset, action=action):
                    t, _ = event(ruleset, 16, 1)
                    t.config.n_rounds = 3
                    t.create_pairings()
                    first, live = t.rounds
                    pod = first.pods[0]
                    gone = pod.players[0]
                    t.reset_result(pod)
                    t.tour_round = first
                    getattr(t, action)(gone)
                    self.assertFalse(first.dropped_players | first.disabled_players)
                    t.random_results()
                    t.tour_round = live
                    t.random_results()
                    t.create_pairings()
                    self.assertEqual(len(t.rounds), 3)
                    self.assertNotIn(gone, t.tour_round.active_players)
                    self.assertIsNone(gone.pod(t.tour_round))

    def test_deleted_round_keeps_its_drops(self):
        t, (a, b, *_) = event("CommanderRuleset", 16, 2, 4)
        t.create_pairings()
        t.drop_player(a)
        t.disable_player(b)
        self.assertTrue(t.delete_round(t.tour_round))
        self.assertEqual(t.tour_round.dropped_players, {a})
        self.assertEqual(t.tour_round.disabled_players, {b})  # the cut went with it
        self.assertFalse(t.rounds[0].dropped_players)

    def test_deleted_swiss_round_keeps_players_disabled_by_hand(self):
        t, (a, *_) = event("CommanderRuleset", 16, 2)
        t.config.n_rounds = 3
        t.create_pairings()
        t.disable_player(a)
        self.assertTrue(t.delete_round(t.tour_round))
        self.assertEqual(t.tour_round.disabled_players, {a})


class TestDisabledByHand(unittest.TestCase):
    """A choice made between opening a round and its first pairing stands."""

    def correct_last_swiss_round(self, t, keep):
        """Turns Swiss results over, as reports of the previous round, until
        one pairs the playoff round again. Keeps the tables of `keep`."""
        live = t.tour_round
        pods = list(live._pods)
        for pod in t.previous_round(live).pods:
            if keep & set(pod.players):
                continue
            (loser,) = set(pod.players) - set(pod.result)
            t.report_match(
                pod, t.ruleset.report_from_winners(pod, frozenset({loser.uid}))
            )
            if live._pods != pods:
                return
        self.fail("no correction changed the field")

    def test_disabled_seed_stays_out_after_a_correction(self):
        for reloaded in (False, True):
            with self.subTest(reloaded=reloaded):
                t, s = bracket(4)
                t.new_round()
                t.disable_player(s[1])
                t.create_pairings()
                self.assertEqual(tables(t), {names(s[0], s[4]), names(s[2], s[3])})
                if reloaded:
                    t = reload(t)
                out = next(p for p in t.players if p.uid == s[1].uid)
                self.correct_last_swiss_round(t, {out})
                self.assertIn(out, t.tour_round.disabled_players)
                self.assertIsNone(out.pod(t.tour_round))
                self.assertEqual(len(t.tour_round.active_players), 4)

    def test_old_log_with_a_player_disabled_by_hand(self):
        """Older versions saved the choice in the previous round too."""
        t, s = bracket(4)
        t.disable_player(s[1])
        t.create_pairings()
        data = json.loads(json.dumps(t.serialize()))
        without_cuts(data)
        expected = {names(s[0], s[4]), names(s[2], s[3])}
        Tournament.CACHE.clear()
        t = Tournament.inflate(data)
        t.reset_pods()
        t.create_pairings()
        self.assertEqual(tables(t), expected)
        self.assertTrue(t.delete_round(t.tour_round))
        self.assertEqual({p.name for p in t.tour_round.disabled_players}, {s[1].name})

    def test_enabled_seed_stays_in_after_a_bench(self):
        t, s = bracket(4)
        t.disable_player(s[1])
        t.new_round()
        t.disable_player(s[1], set_disabled=False)
        t.create_pairings()
        t.bench_players([s[0]])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[3]), names(s[1], s[2])})
        self.assertNotIn(s[1], t.tour_round.disabled_players)
        win_higher_seeds(t, s)
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[1])})

    def test_enabling_leaves_a_paired_cut_alone(self):
        """Seed 2 sat out the cut, so 9 players in order give 1v9, 4v7, 3v8, 5v6."""

        def in_quarterfinals(t, s):
            t.disable_player(s[1], set_disabled=False)
            win_higher_seeds(t, s)

        def in_deleted_semifinals(t, s):
            win_higher_seeds(t, s)
            t.create_pairings()
            t.disable_player(s[1], set_disabled=False)
            self.assertTrue(t.delete_round(t.tour_round))

        for steps in (in_quarterfinals, in_deleted_semifinals):
            with self.subTest(steps=steps.__name__):
                t, s = bracket(8)
                t.disable_player(s[1])
                t.create_pairings()
                steps(t, s)
                t.create_pairings()
                self.assertEqual(tables(t), {names(s[0], s[4]), names(s[2], s[3])})

    def test_enabled_player_does_not_take_a_benched_finalists_place(self):
        for ruleset, n, cut in (("Mtg1v1Ruleset", 16, 4), ("CommanderRuleset", 20, 16)):
            with self.subTest(ruleset=ruleset):
                t, s = event(ruleset, n, 4, cut)
                t.disable_player(s[1])
                t.create_pairings()
                finalists = t.tour_round.active_players
                t.disable_player(s[1], set_disabled=False)
                t.bench_players([s[2]])
                t.create_pairings()
                self.assertIsNotNone(s[2].pod(t.tour_round))
                self.assertEqual(t.tour_round.active_players, finalists)

    def test_enabled_player_returns_when_the_cut_is_made_again(self):
        t, s = bracket(4)
        t.disable_player(s[1])
        t.create_pairings()
        t.disable_player(s[1], set_disabled=False)
        t.reset_pods()
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[3]), names(s[1], s[2])})

    def test_enabled_after_a_swiss_elimination_survives_deletion(self):
        t, _ = event("CatanRuleset", 16, 2)
        t.config.n_rounds = 4
        t.config.pairing_rounds = [
            {}, {}, {"ruleset_params": {"eliminate_below_wins": 1}}, {},
        ]
        t.create_pairings()
        out = min(t.tour_round.disabled_players, key=lambda p: p.name)
        t.random_results()
        t.new_round()
        t.disable_player(out, set_disabled=False)
        self.assertTrue(t.delete_round(t.tour_round))
        t.new_round()
        self.assertIn(out, t.tour_round.active_players)

    def test_deleted_paired_round_keeps_the_choice(self):
        for ruleset, cut in (("Mtg1v1Ruleset", 4), ("CatanRuleset", 0)):
            with self.subTest(ruleset=ruleset):
                t, s = event(ruleset, 16, 3, cut)
                if not cut:
                    t.config.n_rounds = 4
                t.new_round()
                t.disable_player(s[1])
                if not cut:
                    t.disable_player(s[2:5])  # 12 players left: full tables
                t.create_pairings()
                self.assertTrue(t.delete_round(t.tour_round))
                expected = {s[1]} if cut else set(s[1:5])
                self.assertEqual(t.tour_round.disabled_players, expected)

    def test_retry_after_a_failed_pairing_keeps_the_choice(self):
        t, s = event("CatanRuleset", 16, 2)
        t.config.n_rounds = 3
        t.config.allow_bye = False
        t.new_round()
        t.disable_player(s[:11])  # five players: tables of 3-4 cannot seat them
        with self.assertRaises(ValueError):
            t.create_pairings()
        t.disable_player(s[11])
        t.create_pairings()
        self.assertEqual(tables(t), {names(*s[12:])})

    def test_deleting_a_later_playoff_round_keeps_the_earlier_cut_apart(self):
        t, s = bracket(8)
        t.create_pairings()
        win_higher_seeds(t, s)
        t.create_pairings()
        t.delete_round(t.tour_round)
        t.tour_round.reset_pods()
        t.disable_player(s[1])
        t.create_pairings()
        self.assertEqual(t.tour_round.active_players, {s[0], *s[2:9]})


class TestPlayoffDrops(unittest.TestCase):
    def test_dropped_seed_keeps_the_slot_in_a_small_field(self):
        """Every player is in the cut; a drop leaves the other seeds in place."""

        def before(t, p):
            t.drop_player(p)

        def opened(t, p):
            t.new_round()
            t.drop_player(p)

        def paired_again(t, p):
            t.create_pairings()
            t.reset_pods()
            t.drop_player(p)

        # Indices into the standings, and who gets byes.
        cases = {
            4: ({(0, 3)}, {2}),
            8: ({(0, 7), (3, 4), (2, 5)}, {6}),
        }
        for n, (pairs, byes) in cases.items():
            for steps in (before, opened, paired_again):
                with self.subTest(n=n, steps=steps.__name__):
                    t, s = event("Mtg1v1Ruleset", n, 2, n)
                    steps(t, s[1])
                    t.create_pairings()
                    self.assertEqual(
                        tables(t), {names(s[a], s[b]) for a, b in pairs}
                    )
                    self.assertEqual(t.tour_round.byes, {s[i] for i in byes})

    def test_late_player_deleted_after_the_cut(self):
        t, s = bracket(8)
        (late,) = t.add_player("Late")
        t.create_pairings()
        win_higher_seeds(t, s)
        t.create_pairings()
        # Joined in an earlier round and never played: the player just goes.
        t.drop_player(late)
        self.assertNotIn(late, t.players)
        win_higher_seeds(t, s)
        expected = names(s[0], s[1])
        t = reload(t)
        for r in t.rounds:
            self.assertNotIn("Late", names(*r.disabled_players, *r.dropped_players))
        t.create_pairings()
        self.assertEqual(tables(t), {expected})

    def test_benched_finalist_who_is_disabled_keeps_the_slot(self):
        t, s = bracket(4)
        t.create_pairings()
        t.bench_players(s[:4])
        t.manual_pod([s[0]])
        t.disable_player(s[1])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[3])})
        self.assertEqual(t.tour_round.byes, {s[2]})

    def test_seed_drops_after_the_quarterfinals(self):
        t, s = bracket(8)
        t.create_pairings()
        win_higher_seeds(t, s)
        t.drop_player(s[1])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[3])})
        self.assertEqual(t.tour_round.byes, {s[2]})

    def test_old_log_with_the_drop_in_every_round(self):
        """Older versions saved a later drop in the earlier rounds too."""
        t, s = bracket(8)
        t.create_pairings()
        win_higher_seeds(t, s)
        t.drop_player(s[1])
        data = json.loads(json.dumps(t.serialize()))
        without_cuts(data)
        for r in data["rounds"]:
            r["dropped"] = [str(s[1].uid)]
        expected = names(s[0], s[3]), names(s[2])
        Tournament.CACHE.clear()
        t = Tournament.inflate(data)
        self.assertEqual(
            [r["dropped"] for r in t.serialize()["rounds"]],
            [r["dropped"] for r in data["rounds"]],
        )
        t.create_pairings()
        self.assertEqual((*tables(t), names(*t.tour_round.byes)), expected)

    def test_old_log_of_a_small_field_keeps_its_bracket(self):
        """Older versions did not list a player who had dropped in the cut."""
        t, s = event("Mtg1v1Ruleset", 8, 2, 8)
        gone = s.pop(2)
        # As the older version paired it: the seeds below the drop moved up.
        t.disable_player(gone)
        t.create_pairings()
        self.assertEqual(t.tour_round.byes, {s[0]})
        for winner in (s[4], s[5], s[1]):
            t.report_win(winner)
        data = json.loads(json.dumps(t.serialize()))
        without_cuts(data)
        for r in data["rounds"]:
            r["disabled"] = []
        data["rounds"][-1]["dropped"] = [str(gone.uid)]
        data["rounds"][-2]["dropped"] = [str(gone.uid)]
        Tournament.CACHE.clear()
        t = Tournament.inflate(data)
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[4]), names(s[1], s[5])})

    def test_old_log_without_seeds_makes_the_cut_again(self):
        t, _ = event("CommanderRuleset", 20, 2, 4)
        t.create_pairings()
        data = json.loads(json.dumps(t.serialize()))
        without_cuts(data)
        for r in data["rounds"]:
            del r["seed"]
        Tournament.CACHE.clear()
        t = Tournament.inflate(data)
        t.reset_pods()
        t.config.top_cut = TournamentConfiguration.TopCut.TOP_16
        t.create_pairings()
        self.assertEqual(len(t.tour_round.active_players), 16)

    def test_benched_seed_returns_after_another_seed_drops(self):
        t, s = bracket(4)
        t.create_pairings()
        t.drop_player(s[1])
        t.bench_players([s[3]])
        self.assertTrue(t.create_pairings())
        self.assertEqual(tables(t), {names(s[0], s[3]), names(s[1], s[2])})
        self.assertFalse(t.tour_round.unassigned)

    def test_next_player_advances_past_one_disabled_before_the_cut(self):
        t, s = bracket(4)
        t.new_round()
        t.disable_player(s[1])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[4]), names(s[2], s[3])})

    def test_disabled_by_hand_before_a_commander_cut(self):
        t, s = event("CommanderRuleset", 20, 2, 4)
        t.new_round()
        t.disable_player(s[1])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], *s[2:5])})

    def test_commander_bye_disabled_before_the_cut_goes_to_the_next_seed(self):
        t, s = event("CommanderRuleset", 20, 2, 10)
        t.new_round()
        t.disable_player(s[0])
        t.create_pairings()
        self.assertEqual(t.tour_round.byes, {s[1], s[2]})


class TestLockedCut(unittest.TestCase):
    """The top cut is locked when the last Swiss round ends (seeds s[0]..)."""

    def assert_seed_7_advances(self, t, s):
        """Seed 2 (s[1]) is out before the quarterfinals: 2v7 goes to 7."""
        self.assertEqual(
            tables(t),
            {names(s[0], s[7]), names(s[3], s[4]), names(s[2], s[5])},
        )
        self.assertEqual(t.tour_round.byes, {s[6]})
        self.assertNotIn(s[8], t.tour_round.active_players)
        win_higher_seeds(t, s)
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[3]), names(s[2], s[6])})

    def test_drop_before_the_quarterfinals_are_paired(self):
        def before_opening(t, p):
            t.drop_player(p)

        def opened(t, p):
            t.new_round()
            t.drop_player(p)

        def reset(t, p):
            t.create_pairings()
            t.drop_player(p)
            t.reset_pods()

        def paired_again(t, p):
            t.create_pairings()
            t.reset_pods()
            t.drop_player(p)

        for steps in (before_opening, opened, reset, paired_again):
            with self.subTest(steps=steps.__name__):
                t, s = bracket(8)
                steps(t, s[1])
                t.create_pairings()
                self.assert_seed_7_advances(t, s)

    def test_drop_during_the_last_swiss_round(self):
        t, _ = bracket(8)
        t.config.n_rounds = 5
        t.create_pairings()
        t.random_results()
        s = t.get_standings()
        t.drop_player(s[1])
        t.create_pairings()
        self.assert_seed_7_advances(t, s)

    def test_drop_before_the_last_swiss_round_gets_no_place(self):
        t, s = bracket(8)
        t.config.n_rounds = 5
        t.drop_player(s[1])
        t.create_pairings()
        t.random_results()
        t.create_pairings()
        self.assertNotIn(s[1], t.tour_round.active_players)
        self.assertEqual(len(t.tour_round.active_players), 8)

    def test_drop_without_playing_the_last_swiss_round_gets_no_place(self):
        # Three wins in three rounds: still in the top 8 after sitting out.
        t, (leader, *_) = event("Mtg1v1Ruleset", 16, 3, 8)
        t.config.n_rounds = 4
        t.create_pairings()
        t.drop_player(leader)
        t.reset_pods()
        t.create_pairings()
        t.random_results()
        s = t.get_standings()
        self.assertIn(leader, s[:8])
        for steps in (lambda: None, t.reset_pods):
            steps()
            t.create_pairings()
            self.assertEqual(
                t.tour_round.active_players, {p for p in s[:9] if p != leader}
            )
            self.assertFalse(t.tour_round.byes)

    def test_drop_after_the_quarterfinals_are_paired(self):
        t, s = bracket(8)
        t.create_pairings()
        t.drop_player(s[1])
        (pod,) = [p for p in t.tour_round.pods if s[1] in p.players]
        self.assertEqual(pod.result, {s[6]})
        for other in t.tour_round.pods:
            if other is not pod:
                t.report_win(min(other.players, key=s.index))
        t = reload(t)
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[3]), names(s[2], s[6])})

    def test_game_loss_in_a_paired_match(self):
        t, s = bracket(4)
        t.create_pairings()
        t.toggle_game_loss(s[1])
        (pod,) = [p for p in t.tour_round.pods if s[1] in p.players]
        self.assertEqual(pod.result, {s[2]})
        t.report_win(s[0])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[2])})

    def test_penalty_outside_the_cut_takes_no_slot(self):
        t, s = bracket(4)
        t.create_pairings()
        t.drop_player(s[1])
        t.toggle_game_loss(s[5])
        t.report_win(s[0])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[2])})

    def test_drop_after_the_semifinals_are_paired(self):
        t, s = bracket(8)
        t.create_pairings()
        win_higher_seeds(t, s)
        t.create_pairings()
        t.drop_player(s[1])
        (pod,) = [p for p in t.tour_round.pods if s[1] in p.players]
        self.assertEqual(pod.result, {s[2]})

    def test_eliminated_player_is_never_pulled_back(self):
        """Seed 8 beats seed 1, then seed 2 drops with the quarterfinals reported."""
        t, s = bracket(8)
        t.create_pairings()
        for pod in t.tour_round.pods:
            players = sorted(pod.players, key=s.index)
            t.report_win(players[-1] if s[0] in players else players[0])
        t.drop_player(s[1])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[7], s[3])})
        self.assertEqual(t.tour_round.byes, {s[2]})
        self.assertNotIn(s[0], t.tour_round.active_players)

    def test_dropped_winner_leaves_the_final_table_short(self):
        for ruleset in ("CommanderRuleset", "CatanRuleset"):
            with self.subTest(ruleset=ruleset):
                t, _ = event(ruleset, 20, 2, 16)
                t.create_pairings()
                winners = []
                for pod in t.tour_round.pods:
                    winners.append(pod.players[-1])
                    if ruleset == "CatanRuleset":
                        t.report_match(pod, t.ruleset.random_report(pod))
                        winners[-1] = next(iter(pod.result))
                    else:
                        t.report_win(winners[-1])
                t.drop_player(winners[0])
                t.create_pairings()
                self.assertEqual(tables(t), {names(*winners[1:])})
                self.assertEqual(t.tour_round.active_players, set(winners[1:]))

    def test_commander_drop_leaves_the_seat_empty(self):
        t, s = event("CommanderRuleset", 20, 2, 16)
        t.create_pairings()
        plan = tables(t)
        for steps in (lambda: None, t.reset_pods):
            t.drop_player(s[1])
            steps()
        t.create_pairings()
        self.assertEqual(tables(t), {table - names(s[1]) for table in plan})

    def test_uneven_tables_stay_when_a_finalist_is_out(self):
        # Snake order by hand, 0-based seeds: a full table's turn goes to the
        # first table with an open seat.
        plans = {
            10: [(0, 5, 6, 9), (1, 4, 7), (2, 3, 8)],
            13: [(0, 7, 8, 12), (1, 6, 9), (2, 5, 10), (3, 4, 11)],
        }
        for n, plan in plans.items():
            for gone in range(n):
                for action in ("drop_player", "toggle_game_loss"):
                    with self.subTest(n=n, gone=gone, action=action):
                        t, s = event("CommanderRuleset", n, 2, 16)
                        t.create_pairings()
                        getattr(t, action)(s[gone])
                        t.reset_pods()
                        t.create_pairings()
                        self.assertEqual(
                            tables(t),
                            {names(*(s[i] for i in table if i != gone)) for table in plan},
                        )

    def test_commander_dropped_bye_seed_is_not_replaced(self):
        t, s = event("CommanderRuleset", 20, 2, 10)
        t.drop_player(s[0])
        t.create_pairings()
        self.assertEqual(t.tour_round.byes, {s[0], s[1]})
        self.assertEqual(
            tables(t), {names(*(s[i] for i in (2, 5, 6, 9))),
                        names(*(s[i] for i in (3, 4, 7, 8)))},
        )
        t.random_results()
        t.create_pairings()
        self.assertEqual(len(t.tour_round.active_players), 3)
        self.assertEqual(len(tables(t)), 1)

    def test_last_player_at_a_multiplayer_table_wins_it(self):
        for ruleset in ("CommanderRuleset", "CatanRuleset"):
            with self.subTest(ruleset=ruleset):
                t, s = event(ruleset, 20, 2, 4)
                t.create_pairings()
                t.drop_player(s[0])
                t.toggle_game_loss(s[1])
                (pod,) = t.tour_round.pods
                self.assertFalse(pod.done)
                t.drop_player(s[2])
                self.assertEqual(pod.result, {s[3]})
                t = reload(t)
                self.assertEqual(t.get_standings()[0].uid, s[3].uid)

    def test_lone_finalist_gets_a_bye_and_the_event_ends(self):
        for ruleset, cut, gone in (
            ("Mtg1v1Ruleset", 2, 1),
            ("CommanderRuleset", 4, 3),
            ("CatanRuleset", 4, 3),
        ):
            with self.subTest(ruleset=ruleset):
                t, s = event(ruleset, 16, 4, cut)
                t.drop_player(s[:gone])
                t.create_pairings()
                self.assertEqual(t.tour_round.byes, {s[gone]})
                self.assertTrue(t.tour_round.done)
                self.assertFalse(t.create_pairings())
                self.assertEqual(t.get_standings()[0], s[gone])
                (late,) = t.add_player("Late")
                self.assertTrue(t.tour_round.done)
                self.assertFalse(t.create_pairings())
                self.assertNotIn(late, t.tour_round.byes)

    def test_disabled_then_dropped_in_the_last_swiss_round_gets_no_place(self):
        for reloaded in (False, True):
            for ruleset in ("Mtg1v1Ruleset", "CommanderRuleset"):
                with self.subTest(reloaded=reloaded, ruleset=ruleset):
                    t, s = event(ruleset, 16, 4, 4)
                    t.disable_player(s[1])
                    t.drop_player(s[1])
                    if reloaded:
                        t = reload(t)
                    t.create_pairings()
                    expected = (
                        {names(s[0], s[4]), names(s[2], s[3])}
                        if ruleset == "Mtg1v1Ruleset"
                        else {names(s[0], *s[2:5])}
                    )
                    self.assertEqual(tables(t), expected)

    def test_small_commander_field_is_seated_in_full(self):
        for n, cut in ((9, 16), (10, 16), (13, 16), (14, 16), (11, 13)):
            with self.subTest(n=n, cut=cut):
                t, s = event("CommanderRuleset", n, 2, cut)
                t.create_pairings()
                byes = {s[0]} if cut == 13 else set()
                self.assertEqual(t.tour_round.byes, byes)
                self.assertEqual(
                    frozenset().union(*tables(t)), names(*(set(s) - byes))
                )

    def test_bye_outside_the_cut_takes_no_seat(self):
        for ruleset, cut in (("Mtg1v1Ruleset", 8), ("CommanderRuleset", 4)):
            with self.subTest(ruleset=ruleset):
                t, s = event(ruleset, 16, 4, cut)
                t.create_pairings()
                plan = tables(t)
                t.reset_pods()
                t.toggle_bye(s[-1])
                t.create_pairings()
                self.assertEqual(tables(t), plan)


class TestRankedBelowTheCut(unittest.TestCase):
    """Prize places follow the top cut: after every playoff round, a player
    with no place in it ranks below everyone who held one, also from a Swiss
    rank inside the cut. Players with no place keep their Swiss order."""

    # ruleset, players, Swiss rounds, top cut
    EVENTS = (("Mtg1v1Ruleset", 16, 4, 8), ("CommanderRuleset", 20, 2, 16))

    @staticmethod
    def old_log(t):
        data = json.loads(json.dumps(t.serialize()))
        without_cuts(data)
        Tournament.CACHE.clear()
        return Tournament.inflate(data)

    def each_way(self, play):
        """Runs play(ruleset, n, rounds, cut, saved) for every event, with the
        standings read live, from a reloaded log and from an older log."""
        for ruleset, n, rounds, cut in self.EVENTS:
            for way, saved in (
                ("live", lambda t: t),
                ("reloaded", reload),
                ("old log", self.old_log),
            ):
                with self.subTest(ruleset=ruleset, way=way):
                    play(ruleset, n, rounds, cut, saved)

    def assert_below_the_cut(self, t, leaver, saved):
        """Plays out the top cut; after each round, the players who held a
        place in its first round come first and leaver leads the rest."""
        swiss = [p.name for p in t.get_standings()]
        t.create_pairings()
        r = t.tour_round
        held = names(*(p for pod in r.pods for p in pod.players), *r.byes)
        self.assertNotIn(leaver.name, held)
        self.assertLess(swiss.index(leaver.name), len(held), "ranked inside the cut")
        rest = [leaver.name] + [x for x in swiss if x not in held | {leaver.name}]
        while True:
            t.random_results()
            t = saved(t)
            order = [p.name for p in t.get_standings()]
            self.assertEqual(set(order[: len(held)]), held)
            self.assertEqual(order[len(held) :], rest)
            if not t.create_pairings():
                return

    def test_drop_before_the_last_swiss_round(self):
        def play(ruleset, n, rounds, cut, saved):
            t, s = event(ruleset, n, rounds - 1, cut, fixed_uids=True)
            t.config.n_rounds = rounds
            t.drop_player(s[0])
            t.create_pairings()
            t.random_results()
            self.assert_below_the_cut(t, s[0], saved)

        self.each_way(play)

    def test_disabled_before_the_cut(self):
        def play(ruleset, n, rounds, cut, saved):
            t, s = event(ruleset, n, rounds, cut, fixed_uids=True)
            t.disable_player(s[0])
            self.assert_below_the_cut(t, s[0], saved)

        self.each_way(play)

    def test_finalist_who_drops_keeps_a_place(self):
        """The official rules: a finalist who leaves keeps their place and
        prize, ranked by Swiss rank among the players who did not advance."""
        t, s = bracket(8)
        t.create_pairings()
        t.drop_player(s[1])  # 2v7 goes to 7 as a walkover
        for pod in t.rounds[-1].pods:
            if not pod.done:
                t.report_win(min(pod.players, key=s.index))
        self.assertEqual(
            t.get_standings(),
            [s[0], s[2], s[3], s[6], s[1], s[4], s[5], s[7], *s[8:]],
        )

        t, s = event("CommanderRuleset", 16, 3, 4)
        t.drop_player(s[1])  # after the last Swiss round: the seat stays empty
        t.create_pairings()
        t.report_win(s[0])
        self.assertEqual(t.get_standings(), s)


class TestDrawnTable(unittest.TestCase):
    """Project owner's ruling: seat 1 wins a drawn playoff table."""

    def top_16(self):
        """A top 16 with its first table drawn by everyone, the lowest seed
        in seat 1, and the others won by seat 2. Returns the drawn table."""
        t, s = event("CommanderRuleset", 20, 2, 16)
        t.create_pairings()
        drawn, *others = t.tour_round.pods
        order = sorted(range(4), key=lambda i: -s.index(drawn.players[i]))
        drawn.reorder_players(order)
        t.report_draw(drawn.players)
        winners = [pod.players[1] for pod in others]
        for winner in winners:
            t.report_win(winner)
        return t, drawn, winners

    def test_drawn_stage_then_drawn_final(self):
        for order in ([0, 1, 2, 3], [3, 1, 0, 2]):
            with self.subTest(order=order):
                t, drawn, winners = self.top_16()
                first = drawn.players[0]
                t.create_pairings()
                (final,) = t.tour_round.pods
                self.assertEqual(set(final.players[:3]), set(winners))
                self.assertEqual(final.players[3], first)
                final.reorder_players(order)
                champion = final.players[0]
                t.report_draw(final.players)
                self.assertEqual(t.get_standings()[0], champion)

    def test_only_the_drawn_players_count(self):
        t, _ = event("CommanderRuleset", 16, 2, 4)
        t.create_pairings()
        (final,) = t.tour_round.pods
        t.report_draw(final.players[2:])
        self.assertEqual(t.get_standings()[0], final.players[2])

    def test_game_loss_passes_the_place_on(self):
        t, drawn, winners = self.top_16()
        a, b, c, d = drawn.players
        t.toggle_game_loss(a)
        t.create_pairings()
        self.assertEqual(tables(t), {names(b, *winners)})
        # In the round before: the final follows.
        final = t.tour_round
        t.tour_round = drawn.tour_round
        t.toggle_game_loss(b)
        t.tour_round = final
        self.assertEqual(tables(t), {names(c, *winners)})
        t.tour_round = drawn.tour_round
        t.toggle_game_loss([c, d])
        t.tour_round = final
        self.assertEqual(tables(t), {names(*winners)})

    def test_drop_never_passes_the_place_on(self):
        def before(t, p):
            t.drop_player(p)
            t.create_pairings()

        def opened(t, p):
            t.new_round()
            t.drop_player(p)
            t.create_pairings()

        def paired_again(t, p):
            t.create_pairings()
            t.drop_player(p)
            t.reset_pods()
            t.create_pairings()

        for steps in (before, opened, paired_again):
            with self.subTest(steps=steps.__name__):
                t, drawn, winners = self.top_16()
                steps(t, drawn.players[0])
                self.assertEqual(tables(t), {names(*winners)})

    def test_seat_one_drops_after_a_drawn_final(self):
        t, _ = event("CommanderRuleset", 16, 2, 4)
        t.create_pairings()
        (final,) = t.tour_round.pods
        t.report_draw(final.players)
        t.drop_player(final.players[0])
        self.assertEqual(t.get_standings()[0], final.players[0])


class TestEveryoneAtATableHasAGameLoss(unittest.TestCase):
    def test_1v1_semifinal(self):
        for order in (1, -1):
            for together in (True, False):
                with self.subTest(order=order, together=together):
                    t, s = bracket(4)
                    t.create_pairings()
                    pair = s[1:3][::order]
                    for step in [pair] if together else pair:
                        t.toggle_game_loss(step)
                    pod = s[1].pod(t.tour_round)
                    self.assertFalse(pod.result)
                    t.report_win(s[0])
                    self.assertFalse(t.tour_round.done)
                    t.toggle_game_loss(pair[0])  # taken back: that player wins
                    self.assertEqual(pod.result, {pair[0]})

    def test_multiplayer_final(self):
        for ruleset in ("CommanderRuleset", "CatanRuleset"):
            for order in (1, -1):
                with self.subTest(ruleset=ruleset, order=order):
                    t, s = event(ruleset, 16, 2, 4)
                    t.create_pairings()
                    t.drop_player(s[2:4])
                    t.toggle_game_loss(s[:2][::order])
                    (pod,) = t.tour_round.pods
                    self.assertFalse(pod.result)
                    self.assertFalse(t.tour_round.done)

    def test_walkover_winner_who_drops_keeps_the_place(self):
        t, s = bracket(4)
        t.create_pairings()
        t.drop_player(s[1])
        t.drop_player(s[2])
        t.toggle_game_loss(s[1])
        t.toggle_game_loss(s[1])
        self.assertEqual(s[2].pod(t.tour_round).result, {s[2]})


class TestTablePlan(unittest.TestCase):
    def test_game_loss_for_a_bye_seed_leaves_the_tables_alone(self):
        for cut in (7, 10, 13, 40):
            with self.subTest(cut=cut):
                t, s = event("CommanderRuleset", 48, 2, cut)
                t.create_pairings()
                plan, byes = tables(t), t.tour_round.byes
                t.toggle_game_loss(s[0])
                t.reset_pods()
                t.create_pairings()
                self.assertEqual(tables(t), plan)
                self.assertEqual(t.tour_round.byes, byes - {s[0]})

    def test_later_stage_is_planned_for_the_players_who_advanced(self):
        # 8 byes plus one winner per first-stage table.
        for n, sizes in ((20, [3, 4, 4]), (24, [4, 4, 4])):
            with self.subTest(n=n):
                t, _ = event("CommanderRuleset", n, 2, 40)
                t.create_pairings()
                t.random_results()
                t.create_pairings()
                self.assertEqual(sorted(len(p) for p in t.tour_round.pods), sizes)

    def test_lone_winner_of_a_tiny_field_ends_the_event(self):
        t, _ = event("CommanderRuleset", 4, 2, 16)
        t.create_pairings()
        (pod,) = t.tour_round.pods
        t.report_win(pod.players[2])
        t.create_pairings()
        self.assertEqual(t.tour_round.byes, pod.result)
        self.assertTrue(t.tour_round.done)


class TestByeOnlyRound(unittest.TestCase):
    """A playoff round with only byes follows corrections, as one with tables."""

    def semifinals(self):
        """Seeds 1 and 2 won their semifinals; returns seed 1's table too."""
        t, s = bracket(4)
        t.create_pairings()
        win_higher_seeds(t, s)
        (pod,) = [p for p in t.tour_round.pods if s[0] in p.players]
        return t, s, pod

    def test_reset_and_reported_semifinal_pairs_the_final_again(self):
        for winner in (0, 3):
            with self.subTest(winner=winner):
                t, s, pod = self.semifinals()
                t.create_pairings()
                t.reset_result(pod)
                self.assertFalse(t.last_round.done)
                self.assertFalse(t.create_pairings())
                t.report_match(
                    pod, t.ruleset.report_from_winners(pod, {s[winner].uid})
                )
                self.assertEqual(tables(t), {names(s[winner], s[1])})
                self.assertFalse(t.last_round.byes)

    def test_corrected_semifinal_moves_the_bye(self):
        t, s, pod = self.semifinals()
        t.drop_player(s[1])
        t.create_pairings()
        self.assertEqual(t.last_round.byes, {s[0]})
        t.report_match(pod, t.ruleset.report_from_winners(pod, {s[3].uid}))
        self.assertEqual(t.last_round.byes, {s[3]})
        self.assertTrue(t.last_round.done)

    def test_corrected_semifinal_replaces_a_walkover_final(self):
        t, s, pod = self.semifinals()
        t.create_pairings()
        t.drop_player(s[1])
        self.assertTrue(t.last_round.done)
        t.report_match(pod, t.ruleset.report_from_winners(pod, {s[3].uid}))
        self.assertEqual(t.last_round.byes, {s[3]})

    def test_both_finalists_out_then_a_correction(self):
        t, s, pod = self.semifinals()
        t.drop_player(s[:2])
        t.create_pairings()
        self.assertFalse(t.last_round.done)
        t.report_match(pod, t.ruleset.report_from_winners(pod, {s[3].uid}))
        self.assertEqual(t.last_round.byes, {s[3]})

    def test_can_be_reset_and_deleted(self):
        t, s, _ = self.semifinals()
        t.drop_player(s[1])
        t.create_pairings()
        final = t.last_round
        self.assertTrue(t.reset_pods())
        self.assertFalse(final.byes)
        t.create_pairings()
        self.assertEqual(final.byes, {s[0]})
        self.assertTrue(t.delete_round(final))
        self.assertNotIn(final, t.rounds)


class TestGameLossTakenBack(unittest.TestCase):
    def final_of_two(self):
        """A Commander final with seeds 3 and 4 gone."""
        t, s = event("CommanderRuleset", 16, 2, 4)
        t.create_pairings()
        t.drop_player(s[2:4])
        return t, s

    def test_walkover_goes_with_the_game_loss(self):
        for reloaded in (False, True):
            with self.subTest(reloaded=reloaded):
                t, s = self.final_of_two()
                t.toggle_game_loss(s[0])
                if reloaded:
                    t = reload(t)
                (pod,) = t.tour_round.pods
                self.assertEqual(names(*pod.result), names(s[1]))
                (wrong,) = t.tour_round.game_loss
                t.toggle_game_loss(wrong)
                self.assertFalse(pod.result)
                self.assertFalse(t.tour_round.done)

    def test_reported_result_stays(self):
        t, s = self.final_of_two()
        t.toggle_game_loss(s[0])
        t.report_win(s[1])
        t.toggle_game_loss(s[0])
        (pod,) = t.tour_round.pods
        self.assertEqual(pod.result, {s[1]})

    def test_walkover_stays_if_the_player_dropped_too(self):
        t, s = self.final_of_two()
        t.toggle_game_loss(s[0])
        t.drop_player(s[0])
        t.toggle_game_loss(s[0])
        (pod,) = t.tour_round.pods
        self.assertEqual(pod.result, {s[1]})

    def test_in_the_round_before_moves_the_final(self):
        t, s = bracket(4)
        t.create_pairings()
        semifinals = t.tour_round
        t.toggle_game_loss(s[0])
        t.report_win(s[1])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[3], s[1])})
        t.tour_round = semifinals
        t.toggle_game_loss(s[0])
        self.assertEqual(t.last_round.byes, {s[1]})
        self.assertFalse(t.last_round.done)
        t.toggle_game_loss(s[3])
        self.assertEqual(
            {p for pod in t.last_round.pods for p in pod.players}, {s[0], s[1]}
        )


class TestDropBeforeAnyGame(unittest.TestCase):
    def test_player_added_before_the_current_round(self):
        for ruleset in ("CommanderRuleset", "Mtg1v1Ruleset", "CatanRuleset"):
            with self.subTest(ruleset=ruleset):
                t, _ = event(ruleset, 16, 1)
                t.config.n_rounds = 3
                (late,) = t.add_player("Late")
                t.new_round()
                self.assertTrue(t.drop_player(late))
                self.assertNotIn(late, t.players)

    def test_drop_while_an_earlier_round_is_selected(self):
        t, _ = event("CommanderRuleset", 16, 1)
        t.config.n_rounds = 3
        t.create_pairings()
        late = t.add_player(["Late", "Later"])
        t.tour_round = t.rounds[0]
        self.assertTrue(t.drop_player(late))
        self.assertFalse(t.players & set(late))

    def test_player_dropped_before_round_1(self):
        t = Tournament(TournamentConfiguration(auto_export=False))
        (p,) = t.add_player("A")
        self.assertTrue(t.drop_player(p))
        self.assertFalse(t.players)


class TestEveryFinalistRemoved(unittest.TestCase):
    def test_refused_without_a_change(self):
        for ruleset in ("CommanderRuleset", "CatanRuleset"):
            with self.subTest(ruleset=ruleset):
                t, s = event(ruleset, 16, 2, 4)
                t.create_pairings()
                t.toggle_bye(s[:2])
                t.bench_players(s[2])
                t.toggle_game_loss(s[2])
                t.bench_players(s[3])
                saved = json.dumps(t.tour_round.serialize(), sort_keys=True)
                with self.assertRaisesRegex(ValueError, "cannot be seated|no table"):
                    t.create_pairings()
                self.assertEqual(
                    json.dumps(t.tour_round.serialize(), sort_keys=True), saved
                )


if __name__ == "__main__":
    unittest.main()

"""Each round's record of who had dropped or was disabled stays its own."""

import json
import random
import unittest

from src.core import Tournament, TournamentAction, TournamentConfiguration

TournamentAction.LOGF = False


def event(ruleset, n, rounds, cut=0):
    """An event with its Swiss rounds played, and its players in standings order."""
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
    t.add_player([f"N{i}" for i in range(n)])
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
    def test_dropped_seed_gets_no_slot_in_a_small_field(self):
        """Same bracket as when the player drops before the round is opened."""

        def before(t, p):
            t.drop_player(p)

        def opened(t, p):
            t.new_round()
            t.drop_player(p)

        def paired_again(t, p):
            t.create_pairings()
            t.reset_pods()
            t.drop_player(p)

        # Indices into the standings: the seeds below the dropped one move up.
        cases = {
            4: {(2, 3)},
            8: {(4, 5), (3, 6), (2, 7)},
        }
        for n, pairs in cases.items():
            for steps in (before, opened, paired_again):
                with self.subTest(n=n, steps=steps.__name__):
                    t, s = event("Mtg1v1Ruleset", n, 2, n)
                    steps(t, s[1])
                    t.create_pairings()
                    self.assertEqual(
                        tables(t), {names(s[a], s[b]) for a, b in pairs}
                    )
                    self.assertEqual(t.tour_round.byes, {s[0]})
                    if n == 8:
                        left = [s[0], *s[2:]]
                        win_higher_seeds(t, s)
                        t = reload(t)
                        t.create_pairings()
                        self.assertEqual(
                            tables(t),
                            {names(left[0], left[3]), names(left[1], left[2])},
                        )

    def test_late_player_deleted_after_the_cut(self):
        t, s = bracket(8)
        (late,) = t.add_player("Late")
        t.create_pairings()
        win_higher_seeds(t, s)
        t.create_pairings()
        # Joined in an earlier round: the player goes, then the list lookup fails.
        with self.assertRaises(ValueError):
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

    def test_seed_drops_while_seated_in_the_first_playoff_round(self):
        t, s = bracket(4)
        t.create_pairings()
        t.drop_player(s[1])
        t.bench_players([s[0], s[3]])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], s[3]), names(s[1], s[2])})

    def test_benched_seed_returns_after_another_seed_drops(self):
        t, s = bracket(4)
        t.create_pairings()
        t.drop_player(s[1])
        t.bench_players([s[3]])
        self.assertTrue(t.create_pairings())
        self.assertEqual(tables(t), {names(s[0], s[3]), names(s[1], s[2])})
        self.assertFalse(t.tour_round.unassigned)

    def test_next_player_advances_before_the_cut_is_paired(self):
        """Out once the round is open but not paired, or paired again in full."""

        def opened(t, remove):
            t.new_round()
            remove()

        def paired_again(t, remove):
            t.create_pairings()
            remove()
            t.reset_pods()

        cases = (
            (opened, "drop_player"),
            (opened, "disable_player"),
            (paired_again, "drop_player"),
        )
        for steps, action in cases:
            with self.subTest(steps=steps.__name__, action=action):
                t, s = bracket(4)
                steps(t, lambda: getattr(t, action)(s[1]))
                t.create_pairings()
                self.assertEqual(tables(t), {names(s[0], s[4]), names(s[2], s[3])})

    def test_disabled_by_hand_before_a_commander_cut(self):
        t, s = event("CommanderRuleset", 20, 2, 4)
        t.new_round()
        t.disable_player(s[1])
        t.create_pairings()
        self.assertEqual(tables(t), {names(s[0], *s[2:5])})


if __name__ == "__main__":
    unittest.main()

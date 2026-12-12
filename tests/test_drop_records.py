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

    def test_deleted_round_keeps_its_drops(self):
        t, (a, b, *_) = event("CommanderRuleset", 16, 2, 4)
        t.create_pairings()
        t.drop_player(a)
        t.disable_player(b)
        self.assertTrue(t.delete_round(t.tour_round))
        self.assertEqual(t.tour_round.dropped_players, {a})
        self.assertFalse(t.tour_round.disabled_players)  # the cut went with it
        self.assertFalse(t.rounds[0].dropped_players)

    def test_deleted_swiss_round_keeps_players_disabled_by_hand(self):
        t, (a, *_) = event("CommanderRuleset", 16, 2)
        t.config.n_rounds = 3
        t.create_pairings()
        t.disable_player(a)
        self.assertTrue(t.delete_round(t.tour_round))
        self.assertEqual(t.tour_round.disabled_players, {a})


class TestPlayoffDrops(unittest.TestCase):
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

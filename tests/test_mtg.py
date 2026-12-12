import json
import random
import unittest
from uuid import UUID
from fractions import Fraction
from unittest import mock

from src.core import Pod, StandingsExport, Tournament, TournamentAction, TournamentConfiguration
from src.interface import IGameResult
from src.logic.mtg.matching import bracket_seed_order
from src.logic.mtg.rules import Mtg1v1Configuration, Mtg1v1Ruleset, games_from_score
from src.logic.mtg.scoring import FLOOR, mean_pct, mtr_stats, pct

TournamentAction.LOGF = False  # type: ignore


def _games(*groups):
    """Builds a games list from UID-set groups, e.g. _games({a}, {a}, {b})."""
    return [IGameResult(frozenset(g)) for g in groups]


class Mtg1v1TestCase(unittest.TestCase):
    """Base class: a 2-player Mtg1v1Ruleset tournament with one manual pod."""

    def _tournament(self, **kwargs) -> Tournament:
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=3, **kwargs
        )
        t = Tournament(cfg)
        t.add_player(["Alice", "Bob"])
        t.new_round()
        t.manual_pod(list(t.players))
        return t

    def setUp(self) -> None:
        self.t = self._tournament()
        self.pod = self.t.tour_round.pods[0]
        self.a, self.b = (p.uid for p in self.pod.players)
        self.ruleset = self.t.ruleset
        assert isinstance(self.ruleset, Mtg1v1Ruleset)


class TestValidateReport(Mtg1v1TestCase):
    """games_to_win defaults to 2 (best of 3) for these cases."""

    def test_valid_reports(self):
        a, b = self.a, self.b
        cases = {
            "2-0": _games({a}, {a}),
            "2-1": _games({a}, {a}, {b}),
            "1-0": _games({a}),
            "1-1": _games({a}, {b}),
            "0-0-3": _games({a, b}, {a, b}, {a, b}),
            "2-0-1": _games({a}, {a}, {a, b}),
        }
        for label, games in cases.items():
            with self.subTest(label=label):
                self.ruleset.validate_report(self.pod, games)  # must not raise

    def test_empty_report_rejected(self):
        with self.assertRaises(ValueError):
            self.ruleset.validate_report(self.pod, [])

    def test_3_0_in_bo3_rejected(self):
        a = self.a
        with self.assertRaises(ValueError):
            self.ruleset.validate_report(self.pod, _games({a}, {a}, {a}))

    def test_2_2_tie_rejected(self):
        a, b = self.a, self.b
        with self.assertRaises(ValueError):
            self.ruleset.validate_report(self.pod, _games({a}, {a}, {b}, {b}))

    def test_unseated_winner_rejected(self):
        other = self.t.add_player("Carl")[0]
        with self.assertRaises(ValueError):
            self.ruleset.validate_report(self.pod, _games({other.uid}))

    def test_wrong_pod_size_rejected(self):
        cfg = TournamentConfiguration(
            ruleset="CommanderRuleset", pod_sizes=[3], auto_export=False
        )
        t = Tournament(cfg)
        t.add_player(["X", "Y", "Z"])
        t.new_round()
        t.manual_pod(list(t.players))
        pod3 = t.tour_round.pods[0]
        with self.assertRaises(ValueError):
            self.ruleset.validate_report(pod3, _games({next(iter(pod3.players)).uid}))

    def test_zero_winner_game_rejected_at_construction(self):
        # A game with nobody in it is nonsensical and rejected up front by
        # IGameResult itself, before any ruleset sees it.
        with self.assertRaises(ValueError):
            IGameResult(frozenset())


class TestMatchWinners(Mtg1v1TestCase):
    def test_table(self):
        a, b = self.a, self.b
        cases = {
            "2-0": (_games({a}, {a}), {a}),
            "2-1": (_games({a}, {a}, {b}), {a}),
            "1-0": (_games({a}), {a}),
            "1-1": (_games({a}, {b}), {a, b}),
            "0-0-3": (_games({a, b}, {a, b}, {a, b}), {a, b}),
            "2-0-1": (_games({a}, {a}, {a, b}), {a}),
        }
        for label, (games, expected) in cases.items():
            with self.subTest(label=label):
                self.pod.record_result(games)
                self.assertEqual(self.ruleset.match_winners(self.pod), expected)
                self.pod.reset_result()


class TestShorthand(Mtg1v1TestCase):
    def test_report_win_records_games_to_win_sweep(self):
        winner = self.pod.players[0]
        self.t.report_win(winner)
        self.assertEqual(len(self.pod.games), 2)  # default games_to_win
        self.assertTrue(all(g.winners == {winner.uid} for g in self.pod.games))

    def test_report_draw_records_one_drawn_game(self):
        self.t.report_draw(list(self.pod.players))
        self.assertEqual(len(self.pod.games), 1)
        self.assertEqual(self.pod.games[0].winners, {self.a, self.b})

    def test_report_replaces_previous_report(self):
        winner, loser = self.pod.players
        self.t.report_win(winner)
        self.t.report_win(loser)
        self.assertEqual(len(self.pod.games), 2)
        self.assertTrue(all(g.winners == {loser.uid} for g in self.pod.games))

    def test_games_from_score(self):
        alice, bob = self.pod.players
        games = games_from_score(self.pod, {alice: 2, bob: 1})
        self.assertEqual(
            [g.winners for g in games],
            [{alice.uid}, {alice.uid}, {bob.uid}],
        )
        self.t.report_match(self.pod, games)
        self.assertEqual(self.ruleset.match_winners(self.pod), {alice.uid})

    def test_games_from_score_draws(self):
        games = games_from_score(self.pod, {}, draws=3)
        self.assertEqual(len(games), 3)
        self.assertTrue(all(g.winners == {self.a, self.b} for g in games))
        self.t.report_match(self.pod, games)
        self.assertEqual(self.ruleset.match_winners(self.pod), {self.a, self.b})


class TestRulesetParams(Mtg1v1TestCase):
    def test_games_to_win_per_round_override(self):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset",
            auto_export=False,
            n_rounds=3,
            pairing_rounds=[{}, {"ruleset_params": {"games_to_win": 1}}],
        )
        t = Tournament(cfg)
        t.add_player(["Alice", "Bob"])
        ruleset = t.ruleset

        t.new_round()
        t.manual_pod(list(t.players))
        self.assertEqual(ruleset._param(t.tour_round, "games_to_win"), 2)
        t.report_win(t.tour_round.pods[0].players[0])

        t.new_round()
        t.manual_pod(list(t.players))
        self.assertEqual(ruleset._param(t.tour_round, "games_to_win"), 1)
        pod1 = t.tour_round.pods[0]
        t.report_win(pod1.players[0])
        self.assertEqual(len(pod1.games), 1)

    def test_invalid_overrides_rejected(self):
        for bad in (0, 5, "2"):
            with self.subTest(bad=bad):
                cfg = TournamentConfiguration(
                    ruleset="Mtg1v1Ruleset",
                    auto_export=False,
                    pairing_rounds=[{"ruleset_params": {"games_to_win": bad}}],
                )
                with self.assertRaises(ValueError):
                    Tournament(cfg)


class TestRandomReport(Mtg1v1TestCase):
    def test_1000_samples_always_valid(self):
        random.seed(0)
        for _ in range(1000):
            self.pod.reset_result()
            games = self.ruleset.random_report(self.pod)
            self.ruleset.validate_report(self.pod, games)  # must not raise
            self.assertGreaterEqual(len(games), 1)

    def test_rates_follow_config(self):
        random.seed(0)
        n, draws, a_wins = 2000, 0, 0
        for _ in range(n):
            games = self.ruleset.random_report(self.pod)
            a = sum(g.winners == {self.a} for g in games)
            b = sum(g.winners == {self.b} for g in games)
            draws += a == b
            a_wins += a > b
        self.assertAlmostEqual(draws / n, 0.1, delta=0.02)
        self.assertAlmostEqual(a_wins / (n - draws), 0.5, delta=0.04)


class TestConfigDefaults(unittest.TestCase):
    def test_defaults(self):
        cfg = TournamentConfiguration(ruleset="Mtg1v1Ruleset", auto_export=False)
        assert isinstance(cfg, Mtg1v1Configuration)
        self.assertEqual((cfg.match_wr_seats, cfg.match_draw_rate), ([0.5, 0.5], 0.1))
        self.assertNotIn("global_wr_seats", cfg.serialize())
        self.assertEqual(list(cfg.pod_sizes), [2])
        self.assertEqual(cfg.scoring_logic, "Scoring1v1")
        self.assertEqual(
            cfg.standings_export.fields,
            [
                StandingsExport.Field[f]
                for f in Mtg1v1Ruleset.DEFAULT_STANDINGS_FIELDS
            ],
        )

    def test_pod_sizes_4_rejected(self):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", pod_sizes=[4], auto_export=False
        )
        with self.assertRaises(ValueError):
            Tournament(cfg)


class TestEndToEnd(unittest.TestCase):
    def test_8_players_3_rounds(self):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=3
        )
        t = Tournament(cfg)
        t.add_player([f"P{i}" for i in range(8)])
        for _ in range(3):
            ok = t.create_pairings()
            self.assertTrue(ok)
            self.assertEqual(len(t.tour_round.pods), 4)
            for pod in t.tour_round.pods:
                self.assertEqual(len(pod.players), 2)
            t.random_results()
            for pod in t.tour_round.pods:
                self.assertTrue(pod.done)
            t.new_round()

    def test_no_seat_balancing(self):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=2
        )
        t = Tournament(cfg)
        t.add_player(["Alice", "Bob"])
        with mock.patch.object(
            Pod, "auto_assign_seats", autospec=True
        ) as mocked:
            t.create_pairings()
        mocked.assert_not_called()


class TestMtrHelpers(unittest.TestCase):
    """Spec section 8's verification cases, word for word, against the pure
    helpers (no tournament needed)."""

    def test_mw_floor_and_denominator(self):
        # 5-2-1 over 8 rounds
        self.assertAlmostEqual(float(pct(Fraction(16), 8 * 3)), 0.667, places=3)
        # 1-3-0 then drops -> 0.25 raised to the floor
        self.assertEqual(pct(Fraction(3), 4 * 3), FLOOR)
        # 3-2-0 incl. a bye, then drops
        self.assertEqual(float(pct(Fraction(9), 5 * 3)), 0.60)

    def test_gw(self):
        self.assertEqual(float(pct(Fraction(21), 3 * 10)), 0.70)
        # 1-2, 1-2, 0-2, 1-2 -> 0.27 raised to the floor
        self.assertEqual(pct(Fraction(9), 3 * 11), FLOOR)

    def test_omw_with_and_without_a_bye_opponent(self):
        def mw(pts, rounds):
            return pct(Fraction(pts), 3 * rounds)

        opps = [
            mw(12, 8), mw(21, 8), mw(4, 5), mw(10, 7),
            mw(18, 8), mw(16, 8), mw(13, 8), mw(19, 8),
        ]
        self.assertAlmostEqual(float(mean_pct(opps)), 0.62, places=2)
        # Round 1 was a bye for one opponent - dropped from the mean.
        self.assertAlmostEqual(float(mean_pct(opps[1:])), 0.63, places=2)

    def test_no_opponents_or_rounds_floors(self):
        self.assertEqual(mean_pct([]), FLOOR)
        self.assertEqual(pct(Fraction(0), 0), FLOOR)


class TestMtrStatsVectorA(unittest.TestCase):
    """Spec section 7's vector A, replayed through a real tournament.

    R1: A beats B 2-0, C beats D 2-1. R2: A beats C 2-1, B and D draw 1-1.
    Expected order: A, C, B, D (B ahead of D on OMW - both tied at 1 point).
    """

    def setUp(self) -> None:
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=2
        )
        self.t = t = Tournament(cfg)
        self.a, self.b, self.c, self.d = t.add_player(["A", "B", "C", "D"])

        t.new_round()
        t.manual_pod([self.a, self.b])
        t.manual_pod([self.c, self.d])
        pod_ab, pod_cd = t.tour_round.pods
        t.report_match(pod_ab, games_from_score(pod_ab, {self.a: 2, self.b: 0}))
        t.report_match(pod_cd, games_from_score(pod_cd, {self.c: 2, self.d: 1}))

        t.new_round()
        t.manual_pod([self.a, self.c])
        t.manual_pod([self.b, self.d])
        pod_ac, pod_bd = t.tour_round.pods
        t.report_match(pod_ac, games_from_score(pod_ac, {self.a: 2, self.c: 1}))
        t.report_match(pod_bd, games_from_score(pod_bd, {self.b: 1, self.d: 1}))

        self.r2 = t.tour_round

    def _mw_gw(self, player):
        s = mtr_stats(self.t, player, self.r2)
        mw = pct(s.match_points, 3 * s.rounds_played)
        gw = pct(s.game_points, 3 * s.games_played)
        return s, mw, gw

    def test_table(self):
        expected = {
            "a": (6, 1.0, 0.8, 0.415, 0.415),
            "c": (3, 0.5, 0.5, 0.665, 0.6),
            "b": (1, FLOOR, FLOOR, 0.665, 0.6),
            "d": (1, FLOOR, 0.4, 0.415, 0.415),
        }
        by_uid = {p.uid: p for p in [self.a, self.b, self.c, self.d]}
        by_name = {p.name.lower(): p for p in by_uid.values()}
        stats = {p.uid: mtr_stats(self.t, p, self.r2) for p in by_uid.values()}
        mw = {uid: pct(s.match_points, 3 * s.rounds_played) for uid, s in stats.items()}
        gw = {uid: pct(s.game_points, 3 * s.games_played) for uid, s in stats.items()}
        for name, (mp, exp_mw, exp_gw, exp_omw, exp_ogw) in expected.items():
            with self.subTest(player=name):
                p = by_name[name]
                s = stats[p.uid]
                self.assertEqual(s.match_points, Fraction(mp))
                self.assertEqual(mw[p.uid], exp_mw if exp_mw is FLOOR else Fraction(exp_mw))
                self.assertAlmostEqual(float(gw[p.uid]), float(exp_gw), places=3)
                omw = mean_pct([mw[o] for o in s.opponents])
                ogw = mean_pct([gw[o] for o in s.opponents])
                self.assertAlmostEqual(float(omw), exp_omw, places=3)
                self.assertAlmostEqual(float(ogw), exp_ogw, places=3)

    def test_standings_order(self):
        standings = self.t.get_standings(self.r2)
        self.assertEqual([p.name for p in standings], ["A", "C", "B", "D"])


class TestMtrDropAndBye(unittest.TestCase):
    def test_drop_denominator_uses_rounds_actually_played(self):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=3
        )
        t = Tournament(cfg)
        a, b, c, d = t.add_player(["A", "B", "C", "D"])

        t.new_round()
        t.manual_pod([a, b])
        t.manual_pod([c, d])
        pod_ab, pod_cd = t.tour_round.pods
        t.report_match(pod_ab, games_from_score(pod_ab, {a: 2}))
        t.report_match(pod_cd, games_from_score(pod_cd, {c: 2}))

        t.new_round()
        t.manual_pod([a, c])
        t.manual_pod([b, d])
        pod_ac, pod_bd = t.tour_round.pods
        t.report_match(pod_ac, games_from_score(pod_ac, {a: 2}))
        t.report_match(pod_bd, games_from_score(pod_bd, {b: 2}))

        t.drop_player(a)
        t.new_round()
        t.manual_pod([b, c])
        pod_bc = t.tour_round.pods[0]
        t.report_match(pod_bc, games_from_score(pod_bc, {b: 2}))
        r3 = t.tour_round

        # a played exactly 2 rounds before dropping; the denominator must
        # use that, not the tournament's configured n_rounds (3) or the
        # 3rd round they didn't play.
        s = mtr_stats(t, a, r3)
        self.assertEqual(s.rounds_played, 2)
        self.assertEqual(s.match_points, Fraction(6))
        self.assertEqual(pct(s.match_points, 3 * s.rounds_played), Fraction(1))

    def test_bye_counts_in_own_mw_gw_but_is_not_an_opponent(self):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=1, allow_bye=True
        )
        t = Tournament(cfg)
        a, b, c = t.add_player(["A", "B", "C"])
        t.new_round()
        t.manual_pod([a, b])
        pod_ab = t.tour_round.pods[0]
        t.report_match(pod_ab, games_from_score(pod_ab, {a: 2}))
        t.toggle_bye(c)
        r1 = t.tour_round

        s_c = mtr_stats(t, c, r1)
        self.assertEqual(s_c.rounds_played, 1)
        self.assertEqual(s_c.match_points, Fraction(3))  # bye = win_points
        self.assertEqual(s_c.games_played, 2)
        self.assertEqual(s_c.game_points, Fraction(6))
        self.assertEqual(s_c.opponents, ())  # a bye is not an opponent

        # Nobody has the byed player as an opponent either.
        s_a = mtr_stats(t, a, r1)
        self.assertNotIn(c.uid, s_a.opponents)


class TestNonDefaultWinPoints(unittest.TestCase):
    """MW divides by the configured win_points, not the MTR's fixed 3.

    6/2/6 is 3/1/3 doubled, so it must give the same standings and the same
    OMW. With a fixed 3, A and G (tied on points) swapped and OMW went above 1.
    """

    # (left, right, left game wins, right game wins, drawn games) per pod.
    HISTORY = [
        [("D", "G", 1, 2, 0), ("B", "F", 1, 1, 1), ("H", "A", 1, 2, 0), ("E", "C", 2, 1, 0)],
        [("C", "A", 1, 1, 1), ("B", "H", 1, 2, 0), ("E", "D", 0, 2, 0), ("F", "G", 1, 1, 1)],
        [("A", "F", 1, 1, 1), ("G", "D", 0, 0, 1), ("B", "C", 2, 0, 0), ("E", "H", 1, 2, 0)],
    ]

    def _standings(self, win, draw, bye):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=3,
            scoring_params={"win_points": win, "draw_points": draw, "bye_points": bye},
        )
        t = Tournament(cfg)
        by_name = {p.name: p for p in t.add_player(list("ABCDEFGH"))}
        for pods in self.HISTORY:
            t.new_round()
            for left, right, *_ in pods:  # a round with no open pod counts as done
                t.manual_pod([by_name[left], by_name[right]])
            for pod, (left, right, lw, rw, draws) in zip(list(t.tour_round.pods), pods):
                wins = {by_name[left]: lw, by_name[right]: rw}
                t.report_match(pod, games_from_score(pod, wins, draws=draws))
        r3 = t.tour_round
        columns = dict(t.get_scoring_logic(cfg.scoring_logic).standings_columns(t, r3))
        cols = {
            key: {p.name: columns[key][p.uid] for p in t.players}
            for key in ("OMW", "GW", "OGW")
        }
        return [p.name for p in t.get_standings(r3)], cols

    def test_doubled_points_rank_like_default(self):
        order_313, cols_313 = self._standings(3, 1, 3)
        order_626, cols_626 = self._standings(6, 2, 6)
        self.assertEqual(order_313, ["H", "A", "G", "D", "B", "F", "E", "C"])
        self.assertEqual(order_626, order_313)
        self.assertEqual(cols_626, cols_313)
        self.assertTrue(all(float(v) <= 1 for v in cols_626["OMW"].values()), cols_626)

    def test_default_columns_unchanged(self):
        """Values recorded before game tiebreakers followed the configured points."""
        _, cols = self._standings(3, 1, 3)
        self.assertEqual(cols["GW"], {
            "A": "0.5185", "B": "0.5417", "C": "0.3300", "D": "0.5556",
            "E": "0.3750", "F": "0.4444", "G": "0.5238", "H": "0.5556",
        })
        self.assertEqual(cols["OGW"], {
            "A": "0.4433", "B": "0.4433", "C": "0.4784", "D": "0.4742",
            "E": "0.4804", "F": "0.5280", "G": "0.5185", "H": "0.4784",
        })

    def test_game_draw_worth_follows_points(self):
        """7/1/7: drawn games are worth less, so A (draws) falls behind G."""
        _, cols_313 = self._standings(3, 1, 3)
        _, cols_717 = self._standings(7, 1, 7)
        self.assertNotEqual(cols_717["GW"], cols_313["GW"])
        self.assertNotEqual(cols_717["OGW"], cols_313["OGW"])
        # A and G tie on match points; draws flip their GW order.
        self.assertLess(cols_313["GW"]["A"], cols_313["GW"]["G"])
        self.assertGreater(cols_717["GW"]["A"], cols_717["GW"]["G"])

    def test_zero_draw_points_count_drawn_games_as_nothing(self):
        _, cols = self._standings(3, 0, 3)
        # Drawn games add no points but still count as games played.
        self.assertEqual(cols["GW"]["A"], "0.4444")
        self.assertEqual(cols["GW"]["F"], "0.3333")

    def test_zero_win_points_floor(self):
        order, cols = self._standings(0, 1, 0)
        self.assertEqual(len(order), 8)
        for key in ("OMW", "GW", "OGW"):
            self.assertEqual(set(cols[key].values()), {"0.3300"}, key)


class TestStandingsStr(unittest.TestCase):
    def test_mtg_headers_include_omw_gw_ogw_commander_does_not(self):
        mtg_cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=1
        )
        mtg_t = Tournament(mtg_cfg)
        mtg_t.add_player(["A", "B"])
        mtg_t.create_pairings()
        mtg_t.random_results()
        mtg_str = mtg_t.get_standings_str(tour_round=mtg_t.tour_round)
        self.assertIn("OMW", mtg_str)
        self.assertIn("GW", mtg_str)
        self.assertIn("OGW", mtg_str)

        commander_cfg = TournamentConfiguration(auto_export=False, n_rounds=1)
        commander_t = Tournament(commander_cfg)
        commander_t.add_player(["A", "B", "C", "D"])
        commander_t.create_pairings()
        commander_t.random_results()
        commander_str = commander_t.get_standings_str(tour_round=commander_t.tour_round)
        self.assertNotIn("OMW", commander_str)

    def test_configured_export_fields_are_honoured(self):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset",
            auto_export=False,
            n_rounds=1,
            standings_export=StandingsExport(
                fields=[StandingsExport.Field.NAME, StandingsExport.Field.RATING]
            ),
        )
        t = Tournament(cfg)
        t.add_player(["A", "B"])
        t.create_pairings()
        t.random_results()
        out = t.get_standings_str(tour_round=t.tour_round)
        header = out.splitlines()[0]
        self.assertIn("name", header)
        self.assertIn("pts", header)
        self.assertNotIn("record", header)


class TestPairing1v1(unittest.TestCase):
    """Pairing1v1's networkx max-weight-matching Swiss algorithm (spec 4.1)."""

    def _tournament(self, n_players, n_rounds):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset", auto_export=False, n_rounds=n_rounds
        )
        t = Tournament(cfg)
        # Given uids: pairing orders players by uid, so random uids would make
        # these seeded tests nondeterministic.
        t.add_player([(f"P{i}", UUID(int=i + 1)) for i in range(n_players)])
        return t

    def test_round_1_seats_everyone_no_bye_with_even_count(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                random.seed(seed)
                t = self._tournament(8, 3)
                t.create_pairings()
                seated = sum(len(pod.players) for pod in t.tour_round.pods)
                self.assertEqual(seated, 8)
                self.assertEqual(len(t.tour_round.byes), 0)

    def _play_and_check_no_rematches(self, n_players, n_rounds):
        t = self._tournament(n_players, n_rounds)
        seen_pairs: set[frozenset] = set()
        for _ in range(n_rounds):
            t.create_pairings()
            for pod in t.tour_round.pods:
                pair = frozenset(p.uid for p in pod.players)
                self.assertNotIn(pair, seen_pairs, "rematch occurred")
                seen_pairs.add(pair)
            t.random_results()
            t.new_round()

    def test_8_players_3_rounds_no_rematches(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                random.seed(seed)
                self._play_and_check_no_rematches(8, 3)

    def test_16_players_5_rounds_no_rematches(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                random.seed(seed)
                self._play_and_check_no_rematches(16, 5)

    def test_4_players_3_rounds_perfect_round_robin(self):
        random.seed(1)
        t = self._tournament(4, 3)
        seen_pairs: set[frozenset] = set()
        for _ in range(3):
            t.create_pairings()
            for pod in t.tour_round.pods:
                seen_pairs.add(frozenset(p.uid for p in pod.players))
            t.random_results()
            t.new_round()
        players = list(t.players)
        all_pairs = {
            frozenset({players[i].uid, players[j].uid})
            for i in range(4)
            for j in range(i + 1, 4)
        }
        self.assertEqual(seen_pairs, all_pairs)

    def test_4_players_4_rounds_fewest_possible_rematches(self):
        random.seed(2)
        t = self._tournament(4, 4)
        pair_counts: dict[frozenset, int] = {}
        for _ in range(4):
            t.create_pairings()
            for pod in t.tour_round.pods:
                pair = frozenset(p.uid for p in pod.players)
                pair_counts[pair] = pair_counts.get(pair, 0) + 1
            t.random_results()
            t.new_round()
        # 4 rounds x 2 pods = 8 pairings over only 6 distinct possible pairs
        # among 4 players - at least 2 must repeat, and no repeat should
        # exceed that unavoidable minimum.
        extra = sum(c - 1 for c in pair_counts.values())
        self.assertEqual(extra, 2)
        self.assertLessEqual(max(pair_counts.values()), 2)

    def test_round_2_stays_within_score_group_after_split(self):
        random.seed(3)
        t = self._tournament(8, 3)
        t.create_pairings()
        winner_uids = set()
        for pod in t.tour_round.pods:
            winner, _ = pod.players
            t.report_win(winner)
            winner_uids.add(winner.uid)
        t.new_round()
        t.create_pairings()
        for pod in t.tour_round.pods:
            a, b = pod.players
            self.assertEqual(a.uid in winner_uids, b.uid in winner_uids)

    def test_6_players_odd_score_group_gives_one_pair_down(self):
        random.seed(4)
        t = self._tournament(6, 3)
        t.create_pairings()
        winner_uids = set()
        for pod in t.tour_round.pods:
            winner, _ = pod.players
            t.report_win(winner)
            winner_uids.add(winner.uid)
        t.new_round()
        t.create_pairings()
        cross_group = sum(
            1
            for pod in t.tour_round.pods
            for a, b in [pod.players]
            if (a.uid in winner_uids) != (b.uid in winner_uids)
        )
        self.assertEqual(cross_group, 1)

    def test_5_players_bye_goes_to_fewest_byes_then_fewest_points(self):
        for seed in range(200):
            with self.subTest(seed=seed):
                random.seed(seed)
                t = self._tournament(5, 5)
                for i in range(5):
                    rnd = t.tour_round  # None before round 1 (all equal)
                    if rnd is not None:
                        ratings = t.field_ratings(rnd)
                        byes = {p: p.byes(rnd) for p in t.players}
                        fewest = min(byes.values())
                        low = min(
                            p.rating(rnd, ratings)  # pyright: ignore[reportCallIssue]
                            for p in t.players
                            if byes[p] == fewest
                        )
                    t.create_pairings()
                    if rnd is not None:
                        (bye,) = rnd.byes
                        self.assertEqual(byes[bye], fewest)
                        self.assertEqual(bye.rating(rnd, ratings), low)  # pyright: ignore[reportCallIssue]
                    t.random_results()
                    t.new_round()

    def test_odd_group_pairs_down_where_later_groups_need_it(self):
        # 9 pts {A,B,C}, 6 pts {D,E}, 3 pts {H,I}, 0 pts {F,G,J}. C has
        # already beaten D and E, so if C pairs down it cannot be paired
        # in the 6-point group and would drop two groups. A-D, B-C, E-I,
        # H-F/G, F/G-J keeps every pairing within one group of each other.
        rounds = [
            ["CD", "AF", "BG", "EH", "IJ"],
            ["CE", "AG", "BF", "DI", "HJ"],
            ["CF", "AH", "BI", "DJ", "EG"],
        ]
        for seed in range(30):
            with self.subTest(seed=seed):
                random.seed(seed)
                t = self._tournament(10, 4)
                by_name = dict(zip("ABCDEFGHIJ", sorted(t.players, key=lambda p: p.uid.int)))
                for pairs in rounds:
                    t.new_round()
                    for winner, loser in pairs:
                        t.manual_pod([by_name[winner], by_name[loser]])
                    for winner, _ in pairs:
                        t.report_win(by_name[winner])
                t.new_round()
                t.create_pairings()
                pts = {p: p.rating(t.tour_round) for p in t.players}  # pyright: ignore[reportCallIssue]
                levels = sorted(set(pts.values()), reverse=True)
                for pod in t.tour_round.pods:
                    a, b = pod.players
                    gap = abs(levels.index(pts[a]) - levels.index(pts[b]))
                    self.assertLessEqual(gap, 1, f"{a.name} vs {b.name}")

    def test_anchored_pod_gets_filled(self):
        random.seed(6)
        t = self._tournament(6, 2)
        anchor = next(iter(t.players))
        t.manual_pod([anchor])
        self.assertEqual(len(t.tour_round.pods[0].players), 1)
        t.create_pairings()
        pod = t.tour_round.pods[0]
        self.assertEqual(len(pod.players), 2)
        self.assertIn(anchor, pod.players)

    def test_adaptive_default_uses_pairing1v1_every_swiss_round(self):
        random.seed(7)
        t = self._tournament(8, 3)
        for _ in range(3):
            t.create_pairings()
            self.assertEqual(t.tour_round.logic.name, "Pairing1v1")
            t.random_results()
            t.new_round()


class TestBracketSeedOrder(unittest.TestCase):
    def test_8(self):
        self.assertEqual(bracket_seed_order(8), [1, 8, 4, 5, 2, 7, 3, 6])

    def test_4(self):
        self.assertEqual(bracket_seed_order(4), [1, 4, 2, 3])

    def test_2(self):
        self.assertEqual(bracket_seed_order(2), [1, 2])

    def test_16_is_a_permutation_of_1_to_16(self):
        order = bracket_seed_order(16)
        self.assertEqual(len(order), 16)
        self.assertEqual(set(order), set(range(1, 17)))


class TestPairingBracket(unittest.TestCase):
    """The single-elimination playoff bracket (spec 4, MTR 10.4)."""

    def _tournament(self, n_players, n_rounds, top_cut, playoff_rounds=None):
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset",
            auto_export=False,
            n_rounds=n_rounds,
            top_cut=top_cut,
            playoff_rounds=playoff_rounds or {},
        )
        t = Tournament(cfg)
        t.add_player([f"P{i}" for i in range(n_players)])
        return t

    def _finish_swiss(self, t, n_rounds):
        for _ in range(n_rounds):
            t.create_pairings()
            t.random_results()

    def _quarterfinals(self):
        random.seed(1)
        t = self._tournament(12, 3, 8)
        self._finish_swiss(t, 3)
        t.create_pairings()
        return t, [list(pod.players) for pod in t.tour_round.pods]

    def _assert_tables(self, t, expected):
        self.assertCountEqual(
            [{p.uid for p in pod.players} for pod in t.tour_round.pods],
            [{p.uid for p in table} for table in expected],
        )
        self.assertEqual(t.tour_round.byes, set())

    def test_benched_table_gets_new_table_beside_lone_player(self):
        t, qf = self._quarterfinals()
        a, b = qf[0]
        c, d = qf[1]
        t.toggle_game_loss(a)
        t.bench_players([a, c, d])
        t.create_pairings()
        self._assert_tables(t, [[b], [c, d], *qf[2:]])

    def test_benched_players_return_to_their_opponents(self):
        t, qf = self._quarterfinals()
        t.bench_players([qf[0][0], qf[1][1], *qf[2]])
        t.create_pairings()
        self._assert_tables(t, qf)

    def test_single_benched_player_returns_to_opponent(self):
        t, qf = self._quarterfinals()
        t.bench_players(qf[0][0])
        t.create_pairings()
        self._assert_tables(t, qf)

    def test_stage_sequence_8_4_2_then_completes(self):
        random.seed(11)
        t = self._tournament(16, 4, 8)
        self._finish_swiss(t, 4)

        t.create_pairings()
        self.assertEqual(t.tour_round.stage.value, 8)
        t.random_results()

        t.create_pairings()
        self.assertEqual(t.tour_round.stage.value, 4)
        t.random_results()

        t.create_pairings()
        self.assertEqual(t.tour_round.stage.value, 2)
        t.random_results()

        self.assertFalse(t.create_pairings())

    def test_qf_pods_match_bracket_seed_order_higher_seed_first(self):
        random.seed(10)
        t = self._tournament(16, 4, 8)
        self._finish_swiss(t, 4)
        seeds = t.get_standings(t.tour_round)[:8]
        seed_index = {p: i for i, p in enumerate(seeds)}

        t.create_pairings()

        expected_pairs = {
            frozenset({seeds[0].uid, seeds[7].uid}),
            frozenset({seeds[3].uid, seeds[4].uid}),
            frozenset({seeds[1].uid, seeds[6].uid}),
            frozenset({seeds[2].uid, seeds[5].uid}),
        }
        actual_pairs = {
            frozenset(p.uid for p in pod.players) for pod in t.tour_round.pods
        }
        self.assertEqual(actual_pairs, expected_pairs)
        for pod in t.tour_round.pods:
            a, b = pod.players
            self.assertLess(seed_index[a], seed_index[b])

    def test_forced_upset_no_reseeding_in_sf(self):
        random.seed(12)
        t = self._tournament(16, 4, 8)
        self._finish_swiss(t, 4)
        seeds = t.get_standings(t.tour_round)[:8]
        seed_index = {p: i for i, p in enumerate(seeds)}

        t.create_pairings()  # QF
        for pod in t.tour_round.pods:
            a, b = pod.players
            ia, ib = seed_index[a], seed_index[b]
            if {ia, ib} == {0, 7}:
                t.report_win(a if ia == 7 else b)  # seed 8 upsets seed 1
            else:
                t.report_win(a if ia < ib else b)  # higher seed advances

        t.create_pairings()  # SF - not reseeded
        sf_pairs = {
            frozenset(p.uid for p in pod.players) for pod in t.tour_round.pods
        }
        expected = {
            frozenset({seeds[7].uid, seeds[3].uid}),  # s8, s4
            frozenset({seeds[1].uid, seeds[2].uid}),  # s2, s3
        }
        self.assertEqual(sf_pairs, expected)

    def test_report_draw_and_tied_report_match_raise_in_playoffs(self):
        random.seed(13)
        t = self._tournament(16, 4, 2)
        self._finish_swiss(t, 4)
        t.create_pairings()  # the final (TOP_2)
        pod = t.tour_round.pods[0]
        with self.assertRaises(ValueError):
            t.report_draw(list(pod.players))
        a, b = pod.players
        with self.assertRaises(ValueError):
            t.report_match(pod, games_from_score(pod, {a: 1, b: 1}))

    def test_bo5_final_via_playoff_rounds_override(self):
        random.seed(14)
        t = self._tournament(
            16, 4, 8, playoff_rounds={2: {"ruleset_params": {"games_to_win": 3}}}
        )
        self._finish_swiss(t, 4)

        t.create_pairings()  # QF, default games_to_win (2)
        for pod in t.tour_round.pods:
            t.report_win(pod.players[0])
        t.create_pairings()  # SF
        for pod in t.tour_round.pods:
            t.report_win(pod.players[0])

        t.create_pairings()  # final, stage TOP_2 -> playoff_rounds[2]
        self.assertEqual(t.ruleset._param(t.tour_round, "games_to_win"), 3)
        pod = t.tour_round.pods[0]
        a, b = pod.players
        t.report_win(a)
        self.assertEqual(len(pod.games), 3)  # a clean 3-0 sweep
        self.assertTrue(all(g.winners == {a.uid} for g in pod.games))

        # A time-called 2-1 is also a valid (non-tied) Bo5 report.
        t.report_match(pod, games_from_score(pod, {a: 2, b: 1}))
        self.assertEqual(len(pod.games), 3)

    def test_drop_after_qf_paired_gives_sf_opponent_a_bye(self):
        random.seed(15)
        t = self._tournament(16, 4, 8)
        self._finish_swiss(t, 4)
        t.create_pairings()  # QF
        winners = []
        for pod in t.tour_round.pods:
            t.report_win(pod.players[0])
            winners.append(pod.players[0])

        t.drop_player(winners[0])
        t.create_pairings()  # SF: one semifinalist just dropped

        byes = list(t.tour_round.byes)
        self.assertEqual(len(byes), 1)
        self.assertNotEqual(byes[0].uid, winners[0].uid)
        seated = sum(len(pod.players) for pod in t.tour_round.pods)
        # 4 QF winners - 1 dropped = 3 active semifinalists: 2 seated + 1 bye.
        self.assertEqual(seated + len(byes), 3)

    def test_final_standings_champion_then_finalist(self):
        random.seed(16)
        t = self._tournament(16, 4, 2)
        self._finish_swiss(t, 4)
        t.create_pairings()  # the final
        pod = t.tour_round.pods[0]
        champion = pod.players[0]
        finalist = pod.players[1]
        t.report_win(champion)

        standings = t.get_standings(t.tour_round)
        self.assertEqual(standings[0], champion)
        self.assertEqual(standings[1], finalist)

    def test_save_and_load_between_playoff_rounds(self):
        random.seed(17)
        t = self._tournament(16, 4, 4)
        self._finish_swiss(t, 4)
        t.create_pairings()  # SF (top_cut=4's first stage)
        t.random_results()

        # Read before inflating: t and t2 share uids, so once t2 is in
        # Tournament.CACHE, t's own lookups resolve to t2's objects.
        expected = [p.uid for p in t.get_standings(t.rounds[-1])]
        serialized = t.serialize()
        Tournament.CACHE.clear()
        t2 = Tournament.inflate(serialized)

        self.assertEqual(
            expected, [p.uid for p in t2.get_standings(t2.rounds[-1])]
        )
        self.assertTrue(t2.create_pairings())  # the final pairs cleanly

    def test_top_cut_2_and_16_run_to_completion(self):
        cases = {2: (16, 1), 16: (32, 4)}
        for cut, (n_players, n_playoff_rounds) in cases.items():
            with self.subTest(cut=cut):
                random.seed(20 + cut)
                t = self._tournament(n_players, 4, cut)
                self._finish_swiss(t, 4)
                played = 0
                while t.create_pairings():
                    t.random_results()
                    played += 1
                self.assertEqual(played, n_playoff_rounds)

    def test_top_cut_8_seeds_byes_when_fewer_players_than_cut(self):
        """Issue #29: 5 players, 1 Swiss round, top_cut=8 - the field is
        smaller than the cut, so seeds 6-8 don't exist. Top seeds should get
        byes into the next round instead of PairingBracket indexing past the
        seed list."""
        random.seed(29)
        t = self._tournament(5, 1, 8)
        self._finish_swiss(t, 1)
        seeds = t.get_standings(t.tour_round)[:8]

        t.create_pairings()

        # Only seeds 4 and 5 (indices 3, 4) form an actual pod; 1, 2, 3 bye.
        actual_pairs = {
            frozenset(p.uid for p in pod.players) for pod in t.tour_round.pods
        }
        self.assertEqual(actual_pairs, {frozenset({seeds[3].uid, seeds[4].uid})})
        for seed in seeds[:3]:
            self.assertEqual(seed.result(t.tour_round), seed.EResult.BYE)

    def test_commander_rejects_top_cut_8_mtg_rejects_top_cut_7(self):
        with self.assertRaises(ValueError):
            Tournament(
                TournamentConfiguration(pod_sizes=[4], top_cut=8, auto_export=False)
            )
        with self.assertRaises(ValueError):
            Tournament(
                TournamentConfiguration(
                    ruleset="Mtg1v1Ruleset", top_cut=7, auto_export=False
                )
            )


class TestEndToEnd(unittest.TestCase):
    """13 players, 4 Swiss rounds, top_cut=8, a Bo5 final - exercises the
    whole Mtg1v1Ruleset stack together rather than one piece at a time."""

    def test_13_players_top_cut_8_bo5_final(self):
        random.seed(99)
        cfg = TournamentConfiguration(
            ruleset="Mtg1v1Ruleset",
            auto_export=False,
            n_rounds=4,
            top_cut=8,
            playoff_rounds={2: {"ruleset_params": {"games_to_win": 3}}},
        )
        t = Tournament(cfg)
        t.add_player([f"P{i}" for i in range(13)])

        seen_pairs: set[frozenset] = set()
        byes_seen: list = []
        for i in range(4):
            t.create_pairings()
            for pod in t.tour_round.pods:
                pair = frozenset(p.uid for p in pod.players)
                self.assertNotIn(pair, seen_pairs, "rematch occurred")
                seen_pairs.add(pair)
            byes = list(t.tour_round.byes)
            self.assertEqual(len(byes), 1)
            byes_seen.append(byes[0].uid)
            t.random_results()

            if i == 1:  # save/load after round 2
                serialized = t.serialize()
                Tournament.CACHE.clear()
                t2 = Tournament.inflate(serialized)
                self.assertEqual(
                    [p.uid for p in t.get_standings(t.tour_round)],
                    [p.uid for p in t2.get_standings(t2.tour_round)],
                )
                t = t2  # keep going on the reloaded tournament

        self.assertEqual(len(set(byes_seen)), len(byes_seen))  # no repeat bye

        ruleset = t.ruleset
        for r in t.rounds:
            for pod in r.pods:
                if pod.games:
                    ruleset.validate_report(pod, list(pod.games))  # must not raise

        # Playoffs: force the first-seated player to win every match.
        playoff_rounds_played = 0
        while t.create_pairings():
            for pod in t.tour_round.pods:
                t.report_win(pod.players[0])
            playoff_rounds_played += 1
        self.assertEqual(playoff_rounds_played, 3)  # QF, SF, final for top_cut=8

        final_round = t.rounds[-1]
        self.assertEqual(t.ruleset._param(final_round, "games_to_win"), 3)
        champion, finalist = final_round.pods[0].players
        standings = t.get_standings(final_round)
        self.assertEqual(standings[0], champion)
        self.assertEqual(standings[1], finalist)

        # Save after the final: schema-valid and reloads to the same standings.
        from jsonschema import Draft202012Validator

        with open("docs/tournament-log.schema.json") as f:
            schema = json.load(f)
        serialized = t.serialize()
        Draft202012Validator(schema).validate(serialized)

        Tournament.CACHE.clear()
        t3 = Tournament.inflate(serialized)
        self.assertEqual(
            [p.uid for p in t.get_standings(final_round)],
            [p.uid for p in t3.get_standings(t3.rounds[-1])],
        )


if __name__ == "__main__":
    unittest.main()

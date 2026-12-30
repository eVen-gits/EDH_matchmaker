import math
import statistics
import unittest

from experiments.seat_fairness import metrics, render, rematch_pct, simulate

RATES = [0.4, 0.3, 0.2, 0.1]


class TestSeatMetrics(unittest.TestCase):
    def test_one_of_each_seat(self):
        m = metrics([[(0, 4), (1, 4), (2, 4), (3, 4)]], RATES)
        self.assertEqual(m["even_seats_pct"], 100)
        self.assertEqual(m["never_first_pct"], 0)

    def test_never_first(self):
        m = metrics([[(1, 4), (1, 4)], [(0, 4), (1, 4)]], RATES)
        self.assertEqual(m["never_first_pct"], 50)
        # (0, 2, 0, 0) is uneven, (1, 1, 0, 0) is even.
        self.assertEqual(m["even_seats_pct"], 50)

    def test_three_player_table(self):
        # Edges in a 3-pod: seats' share of 0.9, minus 1/3 -> +1/9 and -1/9.
        m = metrics([[(0, 3)], [(2, 3)]], RATES)
        self.assertAlmostEqual(m["win_chance_spread_pp"], 100 / 9, places=3)
        # Seat 4 counts for a 3-pod player: two seat-1 games are uneven.
        self.assertEqual(metrics([[(0, 3), (0, 3)]], RATES)["even_seats_pct"], 0)


class TestRematchPct(unittest.TestCase):
    def test_counts_players_who_met_someone_twice(self):
        # Of 8 players, 3 have an opponent met in two or more rounds.
        meetings = [{"a": 1, "b": 1}] * 5 + [{"a": 2}, {"a": 1, "b": 3}, {"c": 2}]
        self.assertEqual(rematch_pct(meetings), 37.5)
        self.assertEqual(rematch_pct([{"a": 1}]), 0)


class TestSimulation(unittest.TestCase):
    def test_same_seed_same_result_and_page(self):
        a = simulate(1, range(3, 5), 7)
        self.assertEqual(a, simulate(1, range(3, 5), 7))
        self.assertEqual(list(a["rounds"]), ["3", "4"])
        page = render({"commit": "0" * 40, "date": "2026-01-01", **a})
        self.assertIn("## Win-chance spread", page)
        self.assertIn("## Rematches", page)

    def test_each_setup_has_its_own_key_and_settings(self):
        # Pins the JSON layout the page reads: one key per setup in rounds[r],
        # the random baseline beside them, each setup's config in settings.
        result = simulate(2, range(3, 5), 7)
        self.assertEqual(
            list(result["settings"]["setups"]),
            ["default", "seat_counts", "minimize_rematches"],
        )
        self.assertEqual(
            result["settings"]["setups"]["seat_counts"], {"seat_rule": "seat_counts"}
        )
        for r in ("3", "4"):
            self.assertEqual(
                set(result["rounds"][r]),
                {"default", "seat_counts", "minimize_rematches", "random"},
            )
            self.assertNotIn("rematch_players_pct", result["rounds"][r]["random"])
            for setup in ("default", "seat_counts", "minimize_rematches"):
                self.assertEqual(
                    result["rounds"][r][setup]["players"],
                    result["rounds"][r]["random"]["players"],
                )

    def test_minimize_rematches_avoids_rematches(self):
        # Pins this seed's result (not a guarantee, see the pairing docs): no
        # rematches in 3 rounds under minimize rematches, some under default.
        rounds = simulate(10, range(3, 4), 7)["rounds"]["3"]
        self.assertEqual(rounds["minimize_rematches"]["rematch_players_pct"], 0)
        self.assertGreater(rounds["default"]["rematch_players_pct"], 0)

    def test_random_baseline_matches_chance(self):
        # Chance values for three games at tables of 4, each seat equally likely.
        # The tolerances cover sampling error and the few tables of 3.
        result = simulate(20, range(3, 4), 7)
        rates = result["settings"]["seat_win_rates"]
        random_seating = result["rounds"]["3"]["random"]
        self.assertAlmostEqual(
            random_seating["never_first_pct"], 100 * (3 / 4) ** 3, delta=6
        )
        # Even after three games means three different seats.
        self.assertAlmostEqual(
            random_seating["even_seats_pct"], 100 * (3 / 4) * (2 / 4), delta=6
        )
        one_game_spread = 100 * statistics.pstdev(rates) / sum(rates)
        self.assertAlmostEqual(
            random_seating["win_chance_spread_pp"],
            one_game_spread / math.sqrt(3),
            delta=0.3,
        )


if __name__ == "__main__":
    unittest.main()

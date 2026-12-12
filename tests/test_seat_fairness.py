import unittest

from experiments.seat_fairness import metrics, render, simulate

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


class TestSimulation(unittest.TestCase):
    def test_same_seed_same_result_and_page(self):
        a = simulate(1, range(3, 5), 7)
        self.assertEqual(a, simulate(1, range(3, 5), 7))
        self.assertEqual(list(a["rounds"]), ["3", "4"])
        page = render({"commit": "0" * 40, "date": "2026-01-01", **a})
        self.assertIn("## Win-chance spread", page)


if __name__ == "__main__":
    unittest.main()

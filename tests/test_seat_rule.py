"""The Commander seat rule as a per-round choice, recorded on each round."""

import json
import random
import unittest

from src.core import Tournament, TournamentAction, TournamentConfiguration
from src.param_catalog import catalog
from tests.test_minimize_rematches import event, layout, pair, report

TournamentAction.LOGF = False  # type: ignore

PLAIN = {"logic": "PairingDefault"}
COUNTS = {"logic": "PairingDefault", "ruleset_params": {"seat_rule": "seat_counts"}}
AVERAGE = {"logic": "PairingDefault", "ruleset_params": {"seat_rule": "average_seat"}}


def play(rounds, change_after_2=None, **config):
    """Plays 3 seeded rounds of 16, optionally swapping the config after 2."""
    tour = event(16, rounds=3, logic="PairingDefault", **config)
    if rounds:
        tour.config = _with_rounds(tour, rounds)
    rng = random.Random(0)
    for seq in range(3):
        if seq == 2 and change_after_2:
            tour.config = _with_rounds(tour, change_after_2)
        pair(tour)
        report(tour, rng)
    return tour


def _with_rounds(tour, rounds):
    data = tour.config.serialize()
    data["pairing_rounds"] = rounds
    return TournamentConfiguration.inflate(data)


def recorded(tour):
    return [r.seat_rule for r in tour.rounds]


class TestPerRoundSeatRule(unittest.TestCase):
    def test_round_value_beats_the_tournament_value(self):
        tour = play([COUNTS, PLAIN, AVERAGE])
        self.assertEqual(recorded(tour), ["seat_counts", "average_seat", "average_seat"])
        tour = play([PLAIN, AVERAGE, PLAIN], seat_rule="seat_counts")
        self.assertEqual(recorded(tour), ["seat_counts", "average_seat", "seat_counts"])

    def test_change_after_round_2(self):
        before = play([PLAIN] * 3)
        changed = play([PLAIN] * 3, change_after_2=[PLAIN, PLAIN, COUNTS])
        planned = play([PLAIN, PLAIN, COUNTS])
        for seq in (0, 1):
            self.assertEqual(layout(changed.rounds[seq]), layout(before.rounds[seq]))
        self.assertEqual(recorded(changed), ["average_seat", "average_seat", "seat_counts"])
        self.assertEqual(layout(changed.rounds[2]), layout(planned.rounds[2]))
        self.assertNotEqual(layout(changed.rounds[2]), layout(before.rounds[2]))

    def test_log_without_round_values_replays_identically(self):
        tour = play(None, seat_rule="seat_counts")
        data = json.loads(json.dumps(tour.serialize()))
        for r in data["rounds"]:
            del r["seat_rule"]
        last = data["rounds"][-1]
        for pod in last["pods"]:
            pod["games"] = []
        loaded = Tournament.inflate(data)
        self.assertEqual(recorded(loaded), [None] * 3)
        expected = layout(loaded.rounds[2])
        loaded.reset_pods()
        loaded.create_pairings()
        self.assertEqual(layout(loaded.rounds[2]), expected)
        self.assertEqual(recorded(loaded), [None, None, "seat_counts"])

    def test_record_survives_reload_and_config_change(self):
        tour = play([COUNTS] * 3)
        tour.config = _with_rounds(tour, [AVERAGE] * 3)
        data = json.loads(json.dumps(tour.serialize()))
        self.assertEqual(recorded(Tournament.inflate(data)), ["seat_counts"] * 3)

    def test_repair_keeps_the_rule_the_round_was_seated_by(self):
        tour = event(16, rounds=3, logic="PairingDefault", seat_rule="seat_counts")
        rng = random.Random(0)
        pair(tour)
        report(tour, rng)
        pair(tour)
        tour.config = _with_rounds(tour, [PLAIN, AVERAGE, PLAIN])
        players = [pod.players[0] for pod in tour.tour_round.pods[:2]]
        tour.repair_pairings(players, mode="open", apply=True)
        self.assertEqual(recorded(tour), ["seat_counts"] * 2)

    def test_repair_leaves_an_unrecorded_round_unrecorded(self):
        tour = event(16, rounds=3, logic="PairingDefault")
        pair(tour)
        report(tour, random.Random(0))
        pair(tour)
        data = json.loads(json.dumps(tour.serialize()))
        for r in data["rounds"]:
            del r["seat_rule"]
        for mode in ("pods", "open"):
            with self.subTest(mode=mode):
                loaded = Tournament.inflate(data)
                loaded.config = _with_rounds(loaded, [PLAIN, COUNTS, PLAIN])
                players = [pod.players[0] for pod in loaded.tour_round.pods[:2]]
                loaded.repair_pairings(players, mode=mode, apply=True)
                self.assertEqual(recorded(loaded), [None, None])

    def test_reset_clears_the_record(self):
        tour = event(8)
        pair(tour)
        tour.reset_pods()
        self.assertIsNone(tour.tour_round.seat_rule)

    def test_other_rulesets_record_nothing(self):
        tour = Tournament(
            TournamentConfiguration(ruleset="Mtg1v1Ruleset", auto_export=False)
        )
        tour.add_player(["a", "b", "c", "d"])
        tour.create_pairings(1)
        self.assertNotIn("seat_rule", tour.serialize()["rounds"][0])

    def test_unknown_round_value_is_refused(self):
        with self.assertRaises(ValueError):
            event(8, seat_rule="average_seat").config = TournamentConfiguration(
                pairing_rounds=[{"ruleset_params": {"seat_rule": "fair"}}]
            )

    def test_catalog_offers_it_per_round(self):
        ruleset = catalog()["games"]["commander"]["rulesets"]["CommanderRuleset"]
        spec = ruleset["params"]["seat_rule"]
        self.assertEqual(spec["audience"], "organizer")
        self.assertTrue(spec["swiss_only"])
        self.assertEqual(spec["choices"], ["average_seat", "seat_counts"])
        self.assertIn("seat_rule", ruleset["config_fields"])


if __name__ == "__main__":
    unittest.main()

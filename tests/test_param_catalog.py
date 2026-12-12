import json
import unittest

from src.core import StandingsExport, Tournament, TournamentAction, TournamentConfiguration
from src.param_catalog import catalog
from src.param_spec import validate_values

TournamentAction.LOGF = False


class TestConfigSidecars(unittest.TestCase):
    """Tournament config and per-game fields come from their sidecars."""

    def test_config_defaults_from_sidecar(self):
        spec = TournamentConfiguration.PARAM_SPEC
        config = TournamentConfiguration()
        for name in ("ruleset", "n_rounds", "max_byes", "auto_export"):
            self.assertEqual(getattr(config, name), spec[name].default)
        self.assertEqual(config.allow_bye, Tournament.get_ruleset(config.ruleset).DEFAULT_ALLOW_BYE)
        self.assertEqual(config.top_cut, TournamentConfiguration.TopCut.NONE)
        self.assertEqual(spec["max_byes"].visible_when, ("allow_bye", True))
        self.assertEqual(spec["standings_export"].visible_when, ("auto_export", True))

    def test_static_choices_match_enums(self):
        spec = TournamentConfiguration.PARAM_SPEC
        self.assertEqual(
            list(spec["top_cut"].choices or ()),
            [c.value for c in TournamentConfiguration.TopCut],
        )
        self.assertEqual(
            list(spec["standings_export"].choices or ()),
            [f.name for f in StandingsExport.Field],
        )

    def test_game_fields_from_sidecar(self):
        commander = TournamentConfiguration()
        self.assertEqual(
            commander.GAME_FIELDS,
            {
                "global_wr_seats": [0.2470, 0.1928, 0.1672, 0.1458],
                "seat_rule": "average_seat",
            },
        )
        mtg = TournamentConfiguration(ruleset="Mtg1v1Ruleset")
        self.assertEqual(
            mtg.GAME_FIELDS, {"match_wr_seats": [0.5, 0.5], "match_draw_rate": 0.1}
        )

    def test_validate_list_values(self):
        spec = TournamentConfiguration.PARAM_SPEC
        validate_values(spec, {"pod_sizes": [4, 3]}, "t")
        with self.assertRaises(ValueError):
            validate_values(spec, {"pod_sizes": [4, "3"]}, "t")
        with self.assertRaises(ValueError):
            validate_values(spec, {"standings_export": ["NOPE"]}, "t")


class TestParamCatalog(unittest.TestCase):
    def test_catalog_covers_everything_as_json(self):
        data = json.loads(json.dumps(catalog()))
        self.assertIn("pod_sizes", data["tournament"])
        self.assertEqual(data["tournament"]["max_byes"]["visible_when"], {"allow_bye": True})
        commander = data["games"]["commander"]
        ruleset = commander["rulesets"]["CommanderRuleset"]
        self.assertEqual(ruleset["defaults"]["pod_sizes"], [4, 3])
        self.assertEqual(ruleset["choices"]["pod_sizes"], [3, 4, 5, 6])
        self.assertIn("global_wr_seats", ruleset["config_fields"])
        self.assertIn("wager_percent", commander["scoring"]["ScoringHareruya"])
        self.assertIn("PairingDefault", commander["pairing"])
        mtg = data["games"]["mtg"]
        self.assertIn("games_to_win", mtg["rulesets"]["Mtg1v1Ruleset"]["params"])
        self.assertEqual(mtg["rulesets"]["Mtg1v1Ruleset"]["defaults"]["scoring_logic"], "Scoring1v1")
        self.assertIn("Scoring1v1", mtg["scoring"])
        mtg_choices = mtg["rulesets"]["Mtg1v1Ruleset"]["choices"]
        self.assertEqual(mtg_choices["pod_sizes"], [2])
        self.assertEqual(mtg_choices["top_cut"], [0, 2, 4, 8, 16])

    def test_pairing_logics_are_the_selectable_ones(self):
        games = json.loads(json.dumps(catalog()))["games"]
        for game in games.values():
            for name, ruleset in game["rulesets"].items():
                self.assertEqual(
                    sorted(ruleset["pairing_logics"]),
                    Tournament.selectable_pairing_logics(ruleset=name),
                )
        commander = games["commander"]["rulesets"]["CommanderRuleset"]["pairing_logics"]
        self.assertEqual(commander["PairingMinimizeRematches"], {"pod_sizes": [3, 4]})
        self.assertEqual(commander["PairingDefault"], {"pod_sizes": [3, 4, 5]})
        self.assertEqual(commander["PairingRandom"], {"pod_sizes": None})
        self.assertNotIn("PairingTopCut", commander)
        self.assertNotIn("PairingCatanPrelim", commander)

    def test_audience_marks_organizer_settings(self):
        data = catalog()
        games = data["games"]
        marked = {
            field
            for game in games.values()
            for ruleset in game["rulesets"].values()
            for field, spec in ruleset["config_fields"].items()
            if spec["audience"] == "organizer"
        }
        self.assertEqual(marked, set())
        seat_rule = games["commander"]["rulesets"]["CommanderRuleset"]["params"]["seat_rule"]
        self.assertEqual(seat_rule["audience"], "organizer")
        mode = games["commander"]["pairing"]["PairingMinimizeRematches"]["mode"]
        self.assertEqual(mode["audience"], "organizer")
        self.assertEqual(data["tournament"]["n_rounds"]["audience"], "organizer")
        self.assertIsNone(games["catan"]["scoring"]["ScoringCatan"]["draw_points"]["audience"])

    def test_swiss_only_marks_params_playoffs_ignore(self):
        marked = {
            (name, param)
            for game in catalog()["games"].values()
            for name, ruleset in game["rulesets"].items()
            for param, spec in ruleset["params"].items()
            if spec["swiss_only"]
        }
        self.assertEqual(
            marked,
            {("CommanderRuleset", "seat_rule"), ("CatanRuleset", "eliminate_below_wins")},
        )


if __name__ == "__main__":
    unittest.main()

"""An organizer can redo the top cut without a player who goes home as it
starts, until a table of the cut's first round reports.

Intent: the organizer explicitly redoes a frozen top cut so the next-ranked
player can take the place of one who left (Catan, and the same in Commander and
1v1), and an integrity warning must be confirmed first; in Commander and 1v1 it
says the redo breaks the official rules and quotes the rule.
"""

import json
import unittest

from src.core import Tournament, TournamentAction
from src.interface import IntegrityWarningUnconfirmed
from tests.test_drop_records import event, reload

TournamentAction.LOGF = False

GAMES = ("CatanRuleset", "CommanderRuleset", "Mtg1v1Ruleset")
MTG = ("CommanderRuleset", "Mtg1v1Ruleset")
CONFIRMED = ["top_cut_redo"]


def paired_cut(ruleset):
    """32 players, top 16 paired, and the final Swiss standings."""
    t, s = event(ruleset, 32, 4, 16, fixed_uids=True)
    t.create_pairings()
    return t, s


class TestRedoTopCut(unittest.TestCase):
    def test_next_ranked_player_comes_in_and_tables_are_drawn_again(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                self.assertEqual(t.tour_round.active_players, set(s[:16]))
                t.redo_top_cut(s[4], confirmed=CONFIRMED)
                self.assertEqual(t.tour_round.active_players, set(s[:17]) - {s[4]})
                seated = {p for pod in t.tour_round.pods for p in pod.players}
                self.assertEqual(seated | t.tour_round.byes, set(s[:17]) - {s[4]})

    def test_leaver_finishes_first_below_the_cut(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.redo_top_cut(s[4], confirmed=CONFIRMED)
                t.random_results()
                after = t.get_standings()
                self.assertEqual(set(after[:16]), set(s[:17]) - {s[4]})
                self.assertEqual(after[16], s[4])

    def test_log_holds_the_leaver_as_dropped_and_disabled_only(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.redo_top_cut(s[4], confirmed=CONFIRMED)
                data = json.loads(json.dumps(t.serialize()))
                self.assertEqual(data["format_version"], "1.4")
                cut_round = data["rounds"][-1]
                self.assertIn(str(s[4].uid), cut_round["dropped"])
                self.assertIn(str(s[4].uid), cut_round["disabled_before_cut"])
                self.assertNotIn(str(s[16].uid), cut_round["cut"])
                self.assertNotIn("integrity_warnings", cut_round)
                active = {p.name for p in t.tour_round.active_players}
                pods = {frozenset(p.name for p in pod.players) for pod in t.tour_round.pods}
                loaded = reload(t)
                self.assertEqual({p.name for p in loaded.tour_round.active_players}, active)
                self.assertEqual(
                    {frozenset(p.name for p in pod.players) for pod in loaded.tour_round.pods},
                    pods,
                )

    def test_redo_after_reset_pods_and_drop(self):
        # The organizer's flow: pair the cut, Reset pods, Drop, then redo.
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.reset_pods()
                t.drop_player(s[4])
                self.assertFalse(t.tour_round.pods)
                t.redo_top_cut(s[4], confirmed=CONFIRMED)
                self.assertEqual(t.tour_round.active_players, set(s[:17]) - {s[4]})
                self.assertTrue(t.tour_round.pods)

    def test_a_player_below_the_cut_who_dropped_is_passed_over(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.drop_player(s[16])
                self.assertIn(
                    f"{s[17].display_name} (18th) comes in",
                    t.preview_redo_top_cut(s[4])[0].summary,
                )
                t.redo_top_cut(s[4], confirmed=CONFIRMED)
                self.assertEqual(
                    t.tour_round.active_players, (set(s[:16]) - {s[4]}) | {s[17]}
                )

    def test_redo_after_a_plain_drop(self):
        t, s = paired_cut("Mtg1v1Ruleset")
        t.drop_player(s[4])
        # The cut stays locked: the opponent advances on a walkover.
        self.assertNotIn(s[16], t.tour_round.active_players)
        t.redo_top_cut(s[4], confirmed=CONFIRMED)
        self.assertIn(s[16], t.tour_round.active_players)
        self.assertNotIn(s[4], t.tour_round.active_players)
        self.assertEqual(
            len(t.tour_round.active_players), 16
        )

    def test_redo_before_the_cut_is_paired(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = event(ruleset, 32, 4, 16, fixed_uids=True)
                rounds = len(t.rounds)
                t.redo_top_cut(s[4], confirmed=CONFIRMED)
                self.assertEqual(len(t.rounds), rounds + 1)
                t.create_pairings()
                self.assertEqual(t.tour_round.active_players, set(s[:17]) - {s[4]})

    def test_redo_of_several_players_brings_in_as_many(self):
        t, s = paired_cut("CatanRuleset")
        t.redo_top_cut([s[0], s[9]], confirmed=CONFIRMED)
        self.assertEqual(t.tour_round.active_players, set(s[:18]) - {s[0], s[9]})

    def test_nothing_changes_for_a_refused_redo(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                pod = t.tour_round.pods[0]
                t.report_match(pod, t.ruleset.random_report(pod))
                pods = [list(pod.players) for pod in t.tour_round.pods]
                with self.assertRaisesRegex(ValueError, "already reported"):
                    t.redo_top_cut(s[4], confirmed=CONFIRMED)
                self.assertEqual([list(pod.players) for pod in t.tour_round.pods], pods)
                self.assertNotIn(s[4].uid, t.tour_round._dropped)

    def test_refused_without_a_place_in_the_cut(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                with self.assertRaisesRegex(ValueError, "no place in the top cut"):
                    t.redo_top_cut(s[20], confirmed=CONFIRMED)
                self.assertEqual(t.tour_round.active_players, set(s[:16]))

    def test_refused_in_a_later_playoff_round(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.random_results()
                t.create_pairings()
                with self.assertRaisesRegex(ValueError, "Only the first round"):
                    t.redo_top_cut(t.tour_round.active_players.pop(), confirmed=CONFIRMED)

    def test_no_stray_log_lines_in_an_event_without_a_top_cut(self):
        from src.core import Log

        t, s = event("CommanderRuleset", 16, 3, 0)
        Log.output.clear()
        with self.assertRaisesRegex(ValueError, "Swiss is over"):
            t.preview_redo_top_cut(s[0])
        self.assertEqual([str(e) for e in Log.output], [])

    def test_refused_while_the_swiss_is_still_going(self):
        t, s = event("CatanRuleset", 32, 3, 16, fixed_uids=True)
        t.config.n_rounds = 4
        with self.assertRaisesRegex(ValueError, "Swiss is over"):
            t.redo_top_cut(s[4], confirmed=CONFIRMED)
        self.assertEqual(len(t.rounds), 3)


class TestRedoWarning(unittest.TestCase):
    def test_mtg_warns_it_breaks_mtr_2_10_and_quotes_it(self):
        for ruleset in MTG:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                (warning,) = t.preview_redo_top_cut(s[4])
                text = warning.summary + " " + warning.reason
                self.assertIn("MTR 2.10", text)
                self.assertIn(
                    '"If a player drops from a tournament after a cut has been made, '
                    'no other player is advanced as a replacement."',
                    text,
                )
                self.assertIn("breaks the official rules", text)
                self.assertIn(f"{s[4].display_name} (5th) leaves", text)
                self.assertIn(f"{s[16].display_name} (17th) comes in", text)

    def test_catan_names_who_leaves_and_comes_in_without_a_rule_claim(self):
        t, s = paired_cut("CatanRuleset")
        (warning,) = t.preview_redo_top_cut(s[4])
        text = warning.summary + " " + warning.reason
        self.assertNotIn("official rules", text)
        self.assertIn(f"{s[4].display_name} (5th) leaves", text)
        self.assertIn(f"{s[16].display_name} (17th) comes in", text)

    def test_the_warning_changes_nothing(self):
        t, s = paired_cut("CommanderRuleset")
        rounds = len(t.rounds)
        t.preview_redo_top_cut(s[4])
        self.assertEqual(len(t.rounds), rounds)
        self.assertEqual(t.tour_round.active_players, set(s[:16]))

    def test_warning_is_one_standard_record_with_a_json_form(self):
        t, s = paired_cut("Mtg1v1Ruleset")
        (warning,) = t.preview_redo_top_cut(s[4])
        self.assertEqual(warning.code, "top_cut_redo")
        self.assertEqual(warning.rule.id, "MTR 2.10")
        self.assertEqual(
            warning.to_dict(),
            {
                "code": "top_cut_redo",
                "title": "Tournament integrity warning",
                "summary": warning.summary,
                "reason": warning.reason,
                "rule": {
                    "id": "MTR 2.10",
                    "text": "If a player drops from a tournament after a cut has "
                    "been made, no other player is advanced as a replacement.",
                },
            },
        )
        self.assertIn(f"{s[4].display_name} (5th) leaves", warning.summary)
        self.assertIn('MTR 2.10: "If a player drops', warning.reason)
        self.assertEqual(json.loads(json.dumps(warning.to_dict())), warning.to_dict())
        catan, players = paired_cut("CatanRuleset")
        self.assertIsNone(catan.preview_redo_top_cut(players[4])[0].to_dict()["rule"])

    def test_redo_without_confirming_its_warning_changes_nothing(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                with self.assertRaises(IntegrityWarningUnconfirmed) as caught:
                    t.redo_top_cut(s[4])
                self.assertEqual([w.code for w in caught.exception.warnings], ["top_cut_redo"])
                with self.assertRaises(IntegrityWarningUnconfirmed):
                    t.redo_top_cut(s[4], confirmed=["something_else"])
                self.assertEqual(t.tour_round.active_players, set(s[:16]))
                self.assertNotIn(s[4].uid, t.tour_round._dropped)

    def test_redo_logs_a_tournament_integrity_warning(self):
        from src.core import Log

        t, s = paired_cut("CatanRuleset")
        Log.output.clear()
        t.redo_top_cut(s[4], confirmed=CONFIRMED)
        lines = [str(e) for e in Log.output]
        self.assertTrue(
            any(
                "Tournament integrity warning" in x and "leaves" in x and "comes in" in x
                for x in lines
            ),
            lines,
        )


if __name__ == "__main__":
    unittest.main()

"""An organizer can redo the top cut without a player who goes home as it
starts, until a table of the cut's first round reports.

Intent: "explicitly allow organizer to redo the top cut ... you cannot bring the
16th player into the top cut" (Catan), and a warning before the redo in Commander
and 1v1 that says the redo breaks the official rules and quotes the rule.
"""

import json
import unittest

from src.core import Tournament, TournamentAction
from tests.test_drop_records import event, reload

TournamentAction.LOGF = False

GAMES = ("CatanRuleset", "CommanderRuleset", "Mtg1v1Ruleset")
MTG = ("CommanderRuleset", "Mtg1v1Ruleset")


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
                t.redo_top_cut(s[4])
                self.assertEqual(t.tour_round.active_players, set(s[:17]) - {s[4]})
                seated = {p for pod in t.tour_round.pods for p in pod.players}
                self.assertEqual(seated | t.tour_round.byes, set(s[:17]) - {s[4]})

    def test_leaver_finishes_first_below_the_cut(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.redo_top_cut(s[4])
                t.random_results()
                after = t.get_standings()
                self.assertEqual(set(after[:16]), set(s[:17]) - {s[4]})
                self.assertEqual(after[16], s[4])

    def test_log_holds_the_leaver_as_dropped_and_disabled_only(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.redo_top_cut(s[4])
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
                t.redo_top_cut(s[4])
                self.assertEqual(t.tour_round.active_players, set(s[:17]) - {s[4]})
                self.assertTrue(t.tour_round.pods)

    def test_a_player_below_the_cut_who_dropped_is_passed_over(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.drop_player(s[16])
                self.assertIn(
                    f"{s[17].display_name} (18th) comes in",
                    t.top_cut_redo_warning(s[4]),
                )
                t.redo_top_cut(s[4])
                self.assertEqual(
                    t.tour_round.active_players, (set(s[:16]) - {s[4]}) | {s[17]}
                )

    def test_redo_after_a_plain_drop(self):
        t, s = paired_cut("Mtg1v1Ruleset")
        t.drop_player(s[4])
        # The cut stays locked: the opponent advances on a walkover.
        self.assertNotIn(s[16], t.tour_round.active_players)
        t.redo_top_cut(s[4])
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
                t.redo_top_cut(s[4])
                self.assertEqual(len(t.rounds), rounds + 1)
                t.create_pairings()
                self.assertEqual(t.tour_round.active_players, set(s[:17]) - {s[4]})

    def test_redo_of_several_players_brings_in_as_many(self):
        t, s = paired_cut("CatanRuleset")
        t.redo_top_cut([s[0], s[9]])
        self.assertEqual(t.tour_round.active_players, set(s[:18]) - {s[0], s[9]})

    def test_nothing_changes_for_a_refused_redo(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                pod = t.tour_round.pods[0]
                t.report_match(pod, t.ruleset.random_report(pod))
                pods = [list(pod.players) for pod in t.tour_round.pods]
                with self.assertRaisesRegex(ValueError, "already reported"):
                    t.redo_top_cut(s[4])
                self.assertEqual([list(pod.players) for pod in t.tour_round.pods], pods)
                self.assertNotIn(s[4].uid, t.tour_round._dropped)

    def test_refused_without_a_place_in_the_cut(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                with self.assertRaisesRegex(ValueError, "no place in the top cut"):
                    t.redo_top_cut(s[20])
                self.assertEqual(t.tour_round.active_players, set(s[:16]))

    def test_refused_in_a_later_playoff_round(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                t.random_results()
                t.create_pairings()
                with self.assertRaisesRegex(ValueError, "Only the first round"):
                    t.redo_top_cut(t.tour_round.active_players.pop())

    def test_no_stray_log_lines_in_an_event_without_a_top_cut(self):
        from src.core import Log

        t, s = event("CommanderRuleset", 16, 3, 0)
        Log.output.clear()
        with self.assertRaisesRegex(ValueError, "Swiss is over"):
            t.top_cut_redo_warning(s[0])
        self.assertEqual([str(e) for e in Log.output], [])

    def test_refused_while_the_swiss_is_still_going(self):
        t, s = event("CatanRuleset", 32, 3, 16, fixed_uids=True)
        t.config.n_rounds = 4
        with self.assertRaisesRegex(ValueError, "Swiss is over"):
            t.redo_top_cut(s[4])
        self.assertEqual(len(t.rounds), 3)


class TestRedoWarning(unittest.TestCase):
    def test_mtg_warns_it_breaks_mtr_2_10_and_quotes_it(self):
        for ruleset in MTG:
            with self.subTest(ruleset=ruleset):
                t, s = paired_cut(ruleset)
                text = t.top_cut_redo_warning(s[4])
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
        text = t.top_cut_redo_warning(s[4])
        self.assertNotIn("official rules", text)
        self.assertIn(f"{s[4].display_name} (5th) leaves", text)
        self.assertIn(f"{s[16].display_name} (17th) comes in", text)

    def test_the_warning_changes_nothing(self):
        t, s = paired_cut("CommanderRuleset")
        rounds = len(t.rounds)
        t.top_cut_redo_warning(s[4])
        self.assertEqual(len(t.rounds), rounds)
        self.assertEqual(t.tour_round.active_players, set(s[:16]))

    def test_redo_logs_a_tournament_integrity_warning(self):
        from src.core import Log

        t, s = paired_cut("CatanRuleset")
        Log.output.clear()
        t.redo_top_cut(s[4])
        lines = [str(e) for e in Log.output]
        self.assertTrue(
            any(
                "Tournament integrity warning" in x and "left" in x and "came in" in x
                for x in lines
            ),
            lines,
        )


if __name__ == "__main__":
    unittest.main()

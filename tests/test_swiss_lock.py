"""Swiss results are locked while a top cut round exists.

Intent: the owner ruled that once the top cut is made, the results of earlier
rounds can no longer be edited, in Catan, Commander and 1v1 alike; deleting the
cut round unlocks them again, and a refused edit changes nothing.
"""

import unittest

from src.core import Tournament, TournamentAction
from tests.test_drop_records import event

TournamentAction.LOGF = False

GAMES = ("CatanRuleset", "CommanderRuleset", "Mtg1v1Ruleset")


def paired_cut(ruleset, players=32):
    """Their Swiss played and the top 16 paired."""
    t, _ = event(ruleset, players, 4, 16, fixed_uids=True)
    t.create_pairings()
    cut = t.tour_round
    swiss = t.rounds[3]
    assert cut is not None and cut is not swiss
    return t, swiss, cut


def snapshot(t):
    """Everything an edit to the last Swiss round could change."""
    swiss = t.rounds[3]
    return (
        [(pod.uid, [p.uid for p in pod.result], list(pod._games)) for pod in swiss.pods],
        set(swiss._game_loss),
        set(swiss._byes),
        [[p.uid for p in pod.players] for pod in t.rounds[-1].pods],
        [p.uid for p in t.get_standings()],
    )


class TestSwissLock(unittest.TestCase):
    def refused(self, t, edit):
        before = snapshot(t)
        with self.assertRaisesRegex(ValueError, "top cut"):
            edit()
        self.assertEqual(snapshot(t), before)

    def test_correction_is_refused_and_changes_nothing(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, swiss, _ = paired_cut(ruleset)
                pod = swiss.pods[0]
                report = t.ruleset.random_report(pod)
                self.refused(t, lambda: t.report_match(pod, report))

    def test_result_reset_is_refused_and_changes_nothing(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, swiss, _ = paired_cut(ruleset)
                pod = swiss.pods[0]
                self.refused(t, lambda: t.reset_result(pod))

    def test_game_loss_is_refused_with_and_without_a_table(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, swiss, _ = paired_cut(ruleset, 33)
                t.tour_round = swiss
                seated = swiss.pods[0].players[0]
                self.refused(t, lambda: t.toggle_game_loss(seated))
                benched = next(p for p in t.players if p.pod(swiss) is None)
                self.refused(t, lambda: t.toggle_game_loss(benched))

    def test_edits_to_the_selected_swiss_round_are_refused(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, swiss, _ = paired_cut(ruleset)
                pod = swiss.pods[0]
                player = pod.players[0]
                t.tour_round = swiss
                self.refused(t, lambda: t.report_win(player))
                self.refused(t, lambda: t.report_draw([player]))
                self.refused(t, lambda: t.toggle_bye(player))
                self.refused(t, t.random_results)
                self.refused(t, lambda: t.delete_pod(pod))
                self.refused(t, lambda: t.move_player_to_pod(swiss.pods[1], player))
                self.refused(t, lambda: t.bench_players(player))
                self.assertIn(pod, swiss.pods)

    def test_the_cut_round_itself_stays_editable(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, _, cut = paired_cut(ruleset)
                pod = cut.pods[0]
                t.report_match(pod, t.ruleset.random_report(pod))
                self.assertTrue(pod.done)
                t.reset_result(pod)
                self.assertFalse(pod.done)

    def test_deleting_the_cut_round_unlocks_the_swiss(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, swiss, cut = paired_cut(ruleset)
                self.assertTrue(t.delete_round(cut))
                self.assertIs(t.tour_round, swiss)
                pod = swiss.pods[0]
                report = t.ruleset.random_report(pod)
                t.report_match(pod, report)
                self.assertEqual(pod._games, report)
                t.reset_result(pod)
                self.assertFalse(pod.done)
                seated = swiss.pods[1].players[0]
                t.toggle_game_loss(seated)
                self.assertIn(seated.uid, swiss._game_loss)
                t.random_results()
                self.assertTrue(pod.done)

    def test_resetting_the_cut_round_unlocks_the_swiss_and_remakes_the_cut(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, swiss, cut = paired_cut(ruleset)
                t.tour_round = cut
                self.assertTrue(t.reset_pods())
                old_top = set(t.get_standings(swiss)[:16])
                for pod in swiss.pods:
                    for _ in range(5):
                        t.report_match(pod, t.ruleset.random_report(pod))
                        if set(t.get_standings(swiss)[:16]) != old_top:
                            break
                    if set(t.get_standings(swiss)[:16]) != old_top:
                        break
                new_top = set(t.get_standings(swiss)[:16])
                self.assertNotEqual(new_top, old_top)
                t.tour_round = cut
                t.create_pairings()
                seated = {p for pod in cut.pods for p in pod.players} | cut.byes
                self.assertEqual(seated, new_top)

    def test_an_older_swiss_round_is_refused_for_its_age_first(self):
        for ruleset in GAMES:
            with self.subTest(ruleset=ruleset):
                t, _, _ = paired_cut(ruleset)
                pod = t.rounds[1].pods[0]
                with self.assertRaisesRegex(ValueError, "last two rounds"):
                    t.reset_result(pod)

    def test_swiss_without_a_top_cut_is_not_locked(self):
        t, _ = event("Mtg1v1Ruleset", 16, 4, 0)
        pod = t.rounds[3].pods[0]
        t.reset_result(pod)
        self.assertFalse(pod.done)


if __name__ == "__main__":
    unittest.main()

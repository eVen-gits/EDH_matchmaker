"""GUI test for redoing the top cut from a player's right-click menu (offscreen Qt).

Intent: an organizer can redo the top cut when a player goes home as it starts,
with a "Tournament integrity warning" first; in Commander and 1v1 it says the
redo is not in accordance with the official rules.
"""

import os
import unittest
from typing import Any, cast
from unittest import mock
from uuid import UUID

from src.core import Tournament, TournamentAction, TournamentConfiguration

TournamentAction.LOGF = False  # type: ignore

import pytest

pytestmark = pytest.mark.gui


class RedoTopCutUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PyQt6.QtWidgets import QApplication

            import run_ui
        except ImportError as exc:  # pragma: no cover - env without PyQt6
            raise unittest.SkipTest(f"PyQt6 unavailable: {exc}")
        cls.app = QApplication.instance() or QApplication([])
        cls.run_ui = run_ui

    def paired_cut(self, ruleset):
        t = Tournament(
            TournamentConfiguration(
                ruleset=ruleset,
                n_rounds=4,
                top_cut=TournamentConfiguration.TopCut(16),
                auto_export=False,
            )
        )
        t.add_player([(f"P{i}", UUID(int=i + 1)) for i in range(32)])
        for _ in range(4):
            t.create_pairings(1)
            t.random_results()
        standings = t.get_standings()
        t.create_pairings()
        return t, standings

    def right_click(self, window, player):
        """The labels of the menu a right-click on player opens."""
        ui = cast(Any, window.ui)
        item = next(
            ui.lv_players.item(i)
            for i in range(ui.lv_players.count())
            if ui.lv_players.item(i).player == player
        )
        ui.lv_players.setCurrentItem(item)
        position = ui.lv_players.visualItemRect(item).center()
        labels: list[str] = []
        with mock.patch.object(
            self.run_ui.QMenu,
            "exec",
            new=lambda menu, *_: labels.extend(a.text() for a in menu.actions()),
        ):
            window.lv_players_rightclick_menu(position)
        return labels

    def test_menu_offers_the_redo_and_the_warning_is_confirmed_first(self):
        for ruleset, official in (
            ("CatanRuleset", False),
            ("CommanderRuleset", True),
            ("Mtg1v1Ruleset", True),
        ):
            with self.subTest(ruleset=ruleset):
                t, s = self.paired_cut(ruleset)
                window = self.run_ui.MainWindow(t)
                leaver = s[4]
                self.assertIn(
                    f"Redo top cut without {leaver.display_name}...",
                    self.right_click(window, leaver),
                )
                shown: list[tuple[str, str]] = []
                with mock.patch.object(
                    window, "confirm", side_effect=lambda m, title="": shown.append((m, title)) or True
                ):
                    window.lva_redo_top_cut([leaver])
                (message, title), = shown
                self.assertEqual(title, "Tournament integrity warning")
                self.assertIn(f"{leaver.display_name} (5th) leaves", message)
                self.assertIn(f"{s[16].display_name} (17th) comes in", message)
                self.assertEqual(
                    "not in accordance with the official rules (MTR 2.10)" in message,
                    official,
                )
                self.assertIn(s[16], t.tour_round.active_players)
                self.assertNotIn(leaver, t.tour_round.active_players)

    def test_declined_confirmation_changes_nothing(self):
        t, s = self.paired_cut("Mtg1v1Ruleset")
        window = self.run_ui.MainWindow(t)
        with mock.patch.object(window, "confirm", return_value=False):
            window.lva_redo_top_cut([s[4]])
        self.assertEqual(t.tour_round.active_players, set(s[:16]))

    def test_menu_has_no_redo_once_a_table_has_reported(self):
        t, s = self.paired_cut("CommanderRuleset")
        pod = t.tour_round.pods[0]
        t.report_match(pod, t.ruleset.random_report(pod))
        window = self.run_ui.MainWindow(t)
        labels = self.right_click(window, s[4])
        self.assertFalse([x for x in labels if x.startswith("Redo top cut")], labels)

    def test_a_dropped_player_can_still_be_redone(self):
        t, s = self.paired_cut("Mtg1v1Ruleset")
        t.drop_player(s[4])
        window = self.run_ui.MainWindow(t)
        self.assertEqual(
            self.right_click(window, s[4]),
            [f"Redo top cut without {s[4].display_name}..."],
        )


if __name__ == "__main__":
    unittest.main()

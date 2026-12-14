"""GUI regression tests for the player list: loading a file with blank lines
(#26) and dropping a player who never played. Qt runs offscreen."""

import os
import sys
import tempfile
import unittest
from unittest import mock

from src.core import Tournament, TournamentAction, TournamentConfiguration

TournamentAction.LOGF = False  # type: ignore


class LoadPlayersTest(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PyQt6.QtWidgets import QApplication

            import run_ui
        except ImportError as exc:  # pragma: no cover - env without PyQt6
            raise unittest.SkipTest(f"PyQt6 unavailable: {exc}")
        self.run_ui = run_ui
        self.app = QApplication.instance() or QApplication([])
        self.addCleanup(setattr, TournamentAction, "LOGF", False)

    def test_load_players_skips_blank_lines(self):
        t = Tournament(TournamentConfiguration(auto_export=False))
        window = self.run_ui.MainWindow(t)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "players.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("Alice\nBob\n\nCarol\n\n")
            with mock.patch.object(
                self.run_ui.QFileDialog,
                "getOpenFileName",
                return_value=(path, "*.txt"),
            ):
                # Must not raise / abort the process (issue #26).
                window.ui.actionLoad_players.trigger()  # pyright: ignore[reportOptionalMemberAccess]
            self.assertEqual(
                sorted(p.name for p in t.players), ["Alice", "Bob", "Carol"]
            )
            window.grab().save(os.path.join(d, "load_players_ok.png"))

    def test_drop_player_who_never_played(self):
        t = Tournament(TournamentConfiguration(auto_export=False, n_rounds=3))
        t.add_player([f"N{i}" for i in range(8)])
        t.create_pairings(1)
        t.random_results()
        (late,) = t.add_player("Late")
        t.new_round()
        window = self.run_ui.MainWindow(t)
        rows = window.ui.lv_players  # pyright: ignore[reportOptionalMemberAccess]
        for i in range(rows.count()):
            rows.item(i).setSelected(rows.item(i).player == late)
        with (
            mock.patch.object(window, "confirm", return_value=True),
            mock.patch.object(self.run_ui.QMessageBox, "warning") as warning,
            # An error in a Qt callback, such as a row comparison, ends up here.
            mock.patch.object(sys, "excepthook") as unhandled,
        ):
            window.lva_remove_player()
        warning.assert_not_called()
        unhandled.assert_not_called()
        self.assertEqual(
            {rows.item(i).player.name for i in range(rows.count())},
            {f"N{i}" for i in range(8)},
        )


if __name__ == "__main__":
    unittest.main()

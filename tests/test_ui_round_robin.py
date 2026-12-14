"""A whole 1v1 round robin played through the GUI: configure it in the dialog,
pair and report round by round, drop a player, reopen the log mid-event and
finish the top cut. Qt runs offscreen - see CLAUDE.md.
"""

import os
import tempfile
import unittest
from itertools import combinations
from unittest import mock

from src.core import Round, Tournament, TournamentAction, TournamentConfiguration

TournamentAction.LOGF = False  # type: ignore

RR = "PairingRoundRobin"


class TestRoundRobinThroughTheGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PyQt6.QtWidgets import QApplication

            import run_ui
        except ImportError as exc:  # pragma: no cover - env without PyQt6
            raise unittest.SkipTest(f"PyQt6 unavailable: {exc}")
        cls.run_ui = run_ui
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = os.path.join(tmp.name, "event.json")
        self.addCleanup(setattr, TournamentAction, "LOGF", False)
        patcher = mock.patch("run_ui.QMessageBox.warning")
        self.warning = patcher.start()
        self.addCleanup(patcher.stop)
        self.window = self.run_ui.MainWindow(
            Tournament(TournamentConfiguration(auto_export=False))
        )

    def _dialog(self, n_rounds):
        dlg = self.run_ui.TournamentConfigDialog(self.window)
        ui = dlg.ui
        ui.cb_ruleset.setCurrentIndex(ui.cb_ruleset.findData("Mtg1v1Ruleset"))
        ui.sb_nRounds.setValue(n_rounds)
        ui.cb_auto_export.setChecked(False)
        ui.le_log_location.setText(self.log)
        return dlg

    def _pick(self, dlg, seq, name):
        combo = dlg._pairing_combos[seq]
        combo.setCurrentIndex(combo.findData(name))

    def _logics(self, dlg):
        return [c.currentData() for c in dlg._pairing_combos]

    def test_round_one_pick_applies_to_every_round(self):
        dlg = self._dialog(3)
        self._pick(dlg, 0, RR)
        self.assertEqual(self._logics(dlg), [RR] * 3)
        dlg.ui.sb_nRounds.setValue(5)  # added rounds follow
        self.assertEqual(self._logics(dlg), [RR] * 5)
        self._pick(dlg, 0, "Pairing1v1")
        self.assertEqual(self._logics(dlg), ["Pairing1v1"] * 5)
        self._pick(dlg, 2, "PairingRandom")  # ordinary picks stay per round
        self._pick(dlg, 0, "Pairing1v1")
        self.assertEqual(self._logics(dlg)[2], "PairingRandom")

    def test_full_event(self):
        dlg = self._dialog(5)
        dlg.ui.cb_topCut.setCurrentIndex(
            dlg.ui.cb_topCut.findData(TournamentConfiguration.TopCut.TOP_4)
        )
        self._pick(dlg, 0, RR)
        dlg.apply_choices()
        window = self.window
        for name in ("Ann", "Ben", "Cat", "Dan", "Eve", "Fay", "Gus"):
            window.add_player(name)

        # 7 players need 7 rounds: the dialog's 5 are refused at round 1.
        window.create_pods()
        self.assertIn("7 rounds", self.warning.call_args.args[2])
        edit = self.run_ui.TournamentConfigDialog(window, reset=False)
        edit.ui.sb_nRounds.setValue(7)
        self.assertEqual(self._logics(edit), [RR] * 7)
        edit.apply_choices()
        self.warning.reset_mock()

        for seq in range(7):
            if seq == 3:
                gone = min(window.core.players, key=lambda p: p.uid)
                gone_uid = gone.uid
                window.drop_player(gone)
            window.create_pods()
            tour_round = window.core.tour_round
            self.assertEqual(tour_round.seq, seq)
            self.assertEqual(tour_round.logic.name, RR)
            if seq == 1:
                window.add_player("Late")
                self.assertIn("cannot be added", self.warning.call_args.args[2])
                self.assertEqual(len(window.core.players), 7)
                self.warning.reset_mock()
            if seq == 4:  # reopen the log with the round still unreported
                Tournament.CACHE.pop(window.core.uid)
                with mock.patch(
                    "run_ui.QFileDialog.getOpenFileName",
                    return_value=(self.log, "*.json"),
                ):
                    window.load_tour()
            for pod in list(window.core.tour_round.pods):
                window.report_win(pod.players[0])
            self.assertTrue(window.core.tour_round.done)

        core = window.core
        met = [
            frozenset(p.uid for p in pod.players)
            for r in core.rounds
            for pod in r.pods
        ]
        self.assertEqual(len(met), len(set(met)))
        stayed = {p.uid for p in core.players} - {gone_uid}
        self.assertEqual(len(stayed), 6)
        self.assertTrue({frozenset(x) for x in combinations(stayed, 2)} <= set(met))

        for stage in (Round.Stage.TOP_4, Round.Stage.TOP_2):
            window.create_pods()
            self.assertEqual(window.core.tour_round.stage, stage)
            for pod in list(window.core.tour_round.pods):
                window.report_win(pod.players[0])
        self.warning.assert_not_called()
        self.assertTrue(window.core.tour_round.done)
        Tournament.CACHE.pop(window.core.uid)
        loaded = TournamentAction.load(self.log)
        self.assertEqual(len(loaded.rounds), 9)
        self.assertEqual([r.logic.name for r in loaded.rounds[:7]], [RR] * 7)


if __name__ == "__main__":
    unittest.main()

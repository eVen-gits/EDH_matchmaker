from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import traceback


# import names
from faker import Faker
from PyQt6 import uic
from PyQt6.QtCore import *
from PyQt6.QtGui import *

# QMainWindow, QDialog, QGraphicsScene, QListWidget, QListWidgetItem, QApplication, QSizePolicy
from PyQt6.QtWidgets import *
from PyQt6.QtWidgets import QListWidgetItem

from src.interface import *
from src.core import (
    SortMethod,
    SortOrder,
    StandingsExport,
    Log,
    Player,
    Pod,
    Tournament,
    TournamentAction,
    TournamentConfiguration,
)
from src.core import (
    StandingsExport,
    Log,
    Player,
    Pod,
    Round,
    Tournament,
    TournamentConfiguration,
    TournamentAction,
    TournamentContext,
)
from src.misc import generate_player_names
from src.logic.mtg.rules import games_from_score


# from PySide2 import QtWidgets
# from PyQt5 import QtWidgets
# from qt_material import apply_stylesheet


def _decimals_for(step: float) -> int:
    """Decimal places needed to display `step`, for a QDoubleSpinBox."""
    text = repr(float(step))
    if "." not in text:
        return 0
    return len(text.split(".")[1].rstrip("0"))


def _clear_layout(layout) -> None:
    """Remove and delete every widget in a layout.

    setParent(None) detaches immediately; takeAt alone leaves the widget
    parented and floating until deleteLater runs, so a rapid rebuild would
    stack ghost widgets on top of the new ones.
    """
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget() if item is not None else None
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()


class PodSizeEditor(QWidget):
    """Reorderable tournament pod-size list.

    Order encodes preference (top row = most preferred). A spin box adds any
    size; drag to reorder; Remove drops the selection. ``values()`` reads the
    list top to bottom. Emits ``changed`` when the set of sizes changes, so the
    per-round pairing dropdowns can be re-filtered (see supports_pod_sizes).
    """

    changed = pyqtSignal()

    def __init__(self, sizes, parent=None):
        super().__init__(parent)
        # None = any size allowed (see set_allowed); the Add button and
        # set_allowed's single-size lock both key off this.
        self._allowed: tuple[int, ...] | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._list = QListWidget()
        self._list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._list.setMaximumHeight(120)
        for size in sizes:
            self._add_item(size)
        # Reorder changes preference order (not the set), but re-emit anyway.
        model = self._list.model()
        if model is not None:
            model.rowsMoved.connect(lambda *_: self.changed.emit())
        layout.addWidget(self._list)

        side = QVBoxLayout()
        self._spin = QSpinBox()
        self._spin.setRange(2, 12)
        self._spin.setValue(4)
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._add_selected)
        rm_btn = QPushButton("Remove")
        rm_btn.clicked.connect(self._remove_selected)
        side.addWidget(self._spin)
        side.addWidget(add_btn)
        side.addWidget(rm_btn)
        side.addStretch(1)
        layout.addLayout(side)

    def _add_item(self, size: int):
        item = QListWidgetItem(str(size))
        item.setData(Qt.ItemDataRole.UserRole, int(size))
        self._list.addItem(item)

    def _add_selected(self, *_):
        size = self._spin.value()
        if size in self.values():  # no duplicate sizes
            return
        if self._allowed is not None and size not in self._allowed:
            return
        self._add_item(size)
        self.changed.emit()

    def set_allowed(self, allowed: tuple[int, ...] | None) -> None:
        """Restricts which sizes the Add button accepts (None = any).

        Disables the whole editor when exactly one size is allowed (e.g.
        MTG's [2]) - there is nothing to choose.
        """
        self._allowed = allowed
        self.setEnabled(allowed is None or len(allowed) != 1)

    def reset(self, sizes) -> None:
        """Replaces the list wholesale (e.g. a new ruleset's default sizes)."""
        self._list.clear()
        for size in sizes:
            self._add_item(size)
        self.changed.emit()

    def _remove_selected(self, *_):
        row = self._list.currentRow()
        if row >= 0:
            self._list.takeItem(row)
            self.changed.emit()

    def values(self) -> list[int]:
        out = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item is not None:
                out.append(item.data(Qt.ItemDataRole.UserRole))
        return out


class ParamForm(QWidget):
    """Editable widgets generated from a ``dict[str, ParamSpec]``.

    Each parameter's widget kind, range, label, tooltip, and display transform
    come from its sidecar spec (see src/param_spec.py). ``values()`` reads the
    widgets back into a ``{name: value}`` dict, undoing any display scale and
    casting to the parameter's type. This is the single renderer for every
    algorithm's parameters - no per-parameter GUI code.
    """

    def __init__(self, spec, values, parent=None):
        super().__init__(parent)
        self._spec = spec
        self._fields: dict[str, QWidget] = {}
        self._rows: dict[str, tuple] = {}  # name -> (label_or_None, field)
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for name, ps in spec.items():
            seed = values.get(name, ps.default)
            field = self._make_field(ps, seed)
            field.setToolTip(ps.description)
            self._fields[name] = field
            if ps.widget == "checkbox":
                field.setText(ps.label)  # checkbox carries its own label
                layout.addRow(field)
                self._rows[name] = (None, field)
            else:
                label = QLabel(ps.label)
                label.setToolTip(ps.description)
                layout.addRow(label, field)
                self._rows[name] = (label, field)
        self._wire_visibility()

    def _make_field(self, ps, value):
        if ps.widget == "checkbox":
            box = QCheckBox()
            box.setChecked(bool(value))
            return box
        if ps.widget == "combobox":
            combo = QComboBox()
            for choice in ps.choices or ():
                combo.addItem(str(choice), choice)
            idx = combo.findData(value)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            return combo
        if ps.widget == "lineedit":
            return QLineEdit(str(value))
        scale = ps.scale or 1
        if ps.widget == "spinbox":
            box = QSpinBox()
            box.setMinimum(int((ps.min if ps.min is not None else 0) * scale))
            box.setMaximum(int((ps.max if ps.max is not None else 10**9) * scale))
            if ps.step is not None:
                box.setSingleStep(int(ps.step * scale))
            if ps.suffix:
                box.setSuffix(ps.suffix)
            box.setValue(int(round(value * scale)))
            return box
        # doublespinbox (and any unhandled numeric widget) as a float spinner.
        box = QDoubleSpinBox()
        step = (ps.step if ps.step is not None else 0.01) * scale
        box.setDecimals(_decimals_for(step))
        box.setMinimum((ps.min if ps.min is not None else 0.0) * scale)
        box.setMaximum((ps.max if ps.max is not None else 10.0**9) * scale)
        box.setSingleStep(step)
        if ps.suffix:
            box.setSuffix(ps.suffix)
        box.setValue(float(value) * scale)
        return box

    def _field_value(self, name):
        ps = self._spec[name]
        field = self._fields[name]
        if ps.widget == "checkbox":
            return field.isChecked()
        if ps.widget == "combobox":
            return field.currentData()
        if ps.widget == "lineedit":
            return field.text()
        raw = field.value() / (ps.scale or 1)
        return int(round(raw)) if ps.type == "int" else float(raw)

    def values(self) -> dict:
        """Reads every field back into a ``{name: value}`` dict."""
        return {name: self._field_value(name) for name in self._spec}

    def _wire_visibility(self):
        # Connect each controlling widget's change signal so dependent rows
        # show/hide live (e.g. pod-fraction only while reclaim is checked).
        controllers = {
            ps.visible_when[0] for ps in self._spec.values() if ps.visible_when
        }
        for ctrl in controllers:
            field = self._fields.get(ctrl)
            if field is None:
                continue
            for signal_name in ("stateChanged", "currentIndexChanged", "valueChanged"):
                signal = getattr(field, signal_name, None)
                if signal is not None:
                    signal.connect(self._apply_visibility)
                    break
        self._apply_visibility()

    def _apply_visibility(self, *_):
        for name, ps in self._spec.items():
            if ps.visible_when is None:
                continue
            ctrl, want = ps.visible_when
            visible = ctrl in self._fields and self._field_value(ctrl) == want
            label, field = self._rows[name]
            field.setVisible(visible)
            if label is not None:
                label.setVisible(visible)


class UILog:
    backlog = 0

    @classmethod
    def with_status(cls, func_to_decorate):
        def wrapper(self, *original_args, **original_kwargs):
            try:
                ret = func_to_decorate(self, *original_args, **original_kwargs)
            except ValueError as e:
                QMessageBox.warning(self, "Not allowed", str(e))
                Log.log(str(e), level=Log.Level.WARNING)
                ret = None
            if cls.backlog < len(Log.output):
                for i in range(cls.backlog, len(Log.output)):
                    self.ui.lw_status.addItem(str(Log.output[i]))
                cls.backlog = len(Log.output)
                # TODO: Scroll
                self.ui.lw_status.scrollToBottom()
                self.ui.lw_status.setCurrentRow(self.ui.lw_status.count() - 1)
            # Log.log()
            return ret

        return wrapper


class PlayerListItem(QListWidgetItem):
    class Color:
        SEATED = QColor(58, 170, 186)
        UNSEATED = QColor(12, 89, 100)

        WIN = QColor(24, 165, 85)
        BYE = QColor(121, 196, 140)
        DRAW = QColor(186, 84, 207)
        DEFEAT = QColor(241, 118, 120)
        GAMELOSS = QColor(219, 7, 61)

        DROP = QColor(128, 128, 128)

    # Class-level temporary context for sorting (set before sort, cleared after)
    _sort_context: TournamentContext | None = None

    def __init__(
        self,
        player: Player,
        p_fmt=None,
        parent=None,
        context: TournamentContext | None = None,
    ):
        if p_fmt is None:
            p_fmt = "-n -p -l".split()
        QListWidgetItem.__init__(
            self, player.__repr__(tokens=p_fmt, context=context), parent=parent
        )

        monospace_font = QFont("Monospace")  # Use the generic "Monospace" font family
        self.setFont(monospace_font)
        self.player = player

    def __lt__(self, other: PlayerListItem):
        # Use class-level sort context if available (set during sorting)
        # Falls back to None if not set (shouldn't happen during normal sorting)
        context = PlayerListItem._sort_context
        return bool(self.player.__lt__(other.player, context=context))

    def __gt__(self, other: PlayerListItem):
        # Use class-level sort context if available (set during sorting)
        context = PlayerListItem._sort_context
        return bool(self.player.__gt__(other.player, context=context))

    @classmethod
    def sort_with_context(cls, list_widget: QListWidget, context: TournamentContext):
        """Sort the list widget with the given context. Context is temporary and cleared after sorting."""
        cls._sort_context = context
        try:
            list_widget.sortItems(order=cls.sort_order())
        finally:
            cls._sort_context = None

    @staticmethod
    def sort_order():
        if Player.SORT_ORDER == SortOrder.ASCENDING:
            return Qt.SortOrder.AscendingOrder
        return Qt.SortOrder.DescendingOrder

    # overwrite
    def text(self, tokens=["-i", "-p"]):
        return self.player.__repr__(tokens)


class GeneratePlayersDialog(QDialog):
    def __init__(self, parent=None):
        # simple dialog containing a spinbox and confirm/cancel buttons
        QDialog.__init__(self, parent)

        # Generate elements with code
        self.setWindowTitle("Generate players")
        self.m_layout = QVBoxLayout()
        self.setLayout(self.m_layout)

        self.sb_nPlayers = QSpinBox()
        self.sb_nPlayers.setRange(1, 1024)
        self.sb_nPlayers.setValue(16)
        self.m_layout.addWidget(self.sb_nPlayers)

        self.pb_confirm = QPushButton("Generate")
        self.pb_cancel = QPushButton("Cancel")
        self.m_layout.addWidget(self.pb_confirm)
        self.m_layout.addWidget(self.pb_cancel)

        self.pb_confirm.clicked.connect(self.generate)
        self.pb_cancel.clicked.connect(self.close)

    def generate(self):
        N = self.sb_nPlayers.value()
        new_names = generate_player_names(N)

        self.parent().core.add_player(list(new_names))  # pyright: ignore
        self.close()

    @staticmethod
    def show_dialog(parent):
        dlg = GeneratePlayersDialog(parent=parent)
        dlg.show()
        _ = dlg.exec()
        parent.restore_ui()
        return None


def _player_text(player: Player, p_fmt, context: TournamentContext, cols) -> str:
    """A player list item's display text: the usual repr tokens, plus one
    " | HEADER value" per scoring standings column (e.g. MTG's OMW/GW/OGW;
    ScoringDefault's standings_columns is empty, so this is a no-op there)."""
    text = player.__repr__(p_fmt, context=context)
    for header, cells in cols:
        text += f" | {header} {cells.get(player.uid, '')}"
    return text


def round_label(r) -> str:
    """A round's display label: "Round N" (1-based) for Swiss, "Top K" for
    a playoff stage."""
    if r.stage == Round.Stage.SWISS:
        return f"Round {r.seq + 1}"
    return f"Top {r.stage.value}"


def _scored(pod: Pod) -> bool:
    """Whether pod takes a whole-match score report (a Bo3-style "2-1") via
    MatchReportDialog, rather than Commander's single winner/draw.

    Capability check: true for a 2-player pod under a ruleset whose params
    include games_to_win (today, only Mtg1v1Ruleset).
    """
    ruleset = pod.tour_round.tour.ruleset
    return "games_to_win" in ruleset.PARAM_SPEC and len(pod.players) == 2


def _vp_scored(pod: Pod) -> bool:
    """Whether pod takes a victory-point report via CatanReportDialog.

    Capability check: true under a ruleset whose params include
    victory_points (today, only CatanRuleset).
    """
    return "victory_points" in pod.tour_round.tour.ruleset.PARAM_SPEC


def _game_loss_target(players: list, tour_round) -> Pod | None:
    """The scored pod a lone seated player's game-loss penalty routes into
    (Bo3 opponent gets a game win), or None when the ordinary
    toggle_game_loss applies (Commander, an unseated player, or a
    multi-select)."""
    if tour_round is None or len(players) != 1:
        return None
    player = players[0]
    if player.uid in tour_round._game_loss:
        return None
    pod = player.pod(tour_round)
    if pod is None or not _scored(pod):
        return None
    return pod


def _game_loss_confirm_text(players: list, tour_round) -> str:
    names = ", ".join(p.display_name for p in players)
    if _game_loss_target(players, tour_round) is not None:
        return (
            f"Assign game loss for {names}? The penalty game goes into the "
            "match score."
        )
    return "Toggle game loss for: {}?".format(names)


class MatchReportDialog(QDialog):
    """Whole-match score entry (e.g. 2-1, a time-called 1-0, an ID 0-0-3).

    One spin box per seated player plus a Draws spin box; live validation
    against the tournament's ruleset disables OK until the score is a valid
    report. Built in code, like GeneratePlayersDialog, with no .ui file.
    """

    def __init__(
        self,
        app: MainWindow,
        pod: Pod,
        preset: dict[Player, int] | None = None,
        parent=None,
    ):
        QDialog.__init__(self, parent)
        self.app = app
        self.pod = pod
        self.ruleset = pod.tour_round.tour.ruleset
        g = self.ruleset.params(pod.tour_round)["games_to_win"]
        self.g = g
        self.setWindowTitle(f"{pod.name} - Best of {2 * g - 1}")

        layout = QVBoxLayout(self)
        self.setLayout(layout)
        form = QFormLayout()
        layout.addLayout(form)

        wins, draws = self._prefill(preset)
        self._spins: dict[Player, QSpinBox] = {}
        for p in pod.players:
            spin = QSpinBox()
            spin.setRange(0, g)
            spin.setValue(wins.get(p, 0))
            spin.valueChanged.connect(self._update_status)
            form.addRow(p.display_name, spin)
            self._spins[p] = spin

        self.sb_draws = QSpinBox()
        self.sb_draws.setRange(0, 9)
        self.sb_draws.setValue(draws)
        self.sb_draws.valueChanged.connect(self._update_status)
        form.addRow("Draws", self.sb_draws)

        self.lbl_status = QLabel()
        layout.addWidget(self.lbl_status)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.pb_ok = QPushButton("OK")
        self.pb_cancel = QPushButton("Cancel")
        buttons.addWidget(self.pb_ok)
        buttons.addWidget(self.pb_cancel)
        self.pb_ok.clicked.connect(self.accept)
        self.pb_cancel.clicked.connect(self.reject)

        self._update_status()

    def _prefill(self, preset: dict[Player, int] | None):
        """Starting wins/draws: preset if given, else the pod's own report
        (a re-report opens showing what was already recorded)."""
        if preset is not None:
            return preset, 0
        wins: dict[Player, int] = {}
        draws = 0
        for game in self.pod.games:
            if len(game.winners) == 1:
                (uid,) = game.winners
                player = Player.get(self.pod.tour, uid)
                wins[player] = wins.get(player, 0) + 1
            else:
                draws += 1
        return wins, draws

    def _games(self):
        wins: dict[IPlayer, int] = {p: spin.value() for p, spin in self._spins.items()}
        return games_from_score(self.pod, wins, self.sb_draws.value())

    def _update_status(self, *_):
        games = self._games()
        try:
            self.ruleset.validate_report(self.pod, games)
        except ValueError as e:
            self.lbl_status.setText(str(e))
            self.pb_ok.setEnabled(False)
            return
        self.pb_ok.setEnabled(True)
        tally = {p: spin.value() for p, spin in self._spins.items()}
        draws = self.sb_draws.value()
        top = max(tally.values())
        winners = [p for p in self.pod.players if tally[p] == top]
        scores = "-".join(str(tally[p]) for p in self.pod.players)
        if draws:
            scores = f"{scores}-{draws}"
        if len(winners) == 1:
            self.lbl_status.setText(f"{winners[0].display_name} wins {scores}")
        else:
            self.lbl_status.setText(f"Draw {scores}")

    @staticmethod
    def show_dialog(
        app: MainWindow, pod: Pod, preset: dict[Player, int] | None = None
    ):
        dlg = MatchReportDialog(app, pod, preset=preset)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            app.report_match(pod, dlg._games())


class CatanReportDialog(QDialog):
    """Per-player victory-point entry for a one-game match (Catan).

    One spin box per seated player, in seat order. The winner is whoever has
    the most VP; live validation against the ruleset disables OK until the
    report is valid. Built in code, like MatchReportDialog.
    """

    def __init__(self, app: MainWindow, pod: Pod, parent=None):
        QDialog.__init__(self, parent)
        self.app = app
        self.pod = pod
        self.ruleset = pod.tour_round.tour.ruleset
        target = self.ruleset.params(pod.tour_round)["victory_points"]
        self.setWindowTitle(f"{pod.name} - first to {target} VP")

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        prior = dict(pod.games[-1].scores or ()) if pod.games else {}
        self._spins: dict[Player, QSpinBox] = {}
        for p in pod.players:
            spin = QSpinBox()
            spin.setRange(0, 99)
            spin.setValue(prior.get(p.uid, 0))
            spin.valueChanged.connect(self._update_status)
            form.addRow(p.display_name, spin)
            self._spins[p] = spin

        self.lbl_status = QLabel()
        layout.addWidget(self.lbl_status)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.pb_ok = QPushButton("OK")
        self.pb_cancel = QPushButton("Cancel")
        buttons.addWidget(self.pb_ok)
        buttons.addWidget(self.pb_cancel)
        self.pb_ok.clicked.connect(self.accept)
        self.pb_cancel.clicked.connect(self.reject)

        self._update_status()

    def _winner(self) -> Player | None:
        """The player with the most VP, or None on a tie for the top."""
        top = max(spin.value() for spin in self._spins.values())
        leaders = [p for p, spin in self._spins.items() if spin.value() == top]
        return leaders[0] if len(leaders) == 1 else None

    def _games(self) -> list[IGameResult] | None:
        """The report the spin boxes describe; None on a tie for the top."""
        winner = self._winner()
        if winner is None:
            return None
        return [
            IGameResult(
                frozenset({winner.uid}),
                tuple((p.uid, spin.value()) for p, spin in self._spins.items()),
            )
        ]

    def _update_status(self, *_):
        games = self._games()
        try:
            if games is None:
                raise ValueError(f"{self.pod.name}: a Catan game has exactly one winner.")
            self.ruleset.validate_report(self.pod, games)
        except ValueError as e:
            self.lbl_status.setText(str(e))
            self.pb_ok.setEnabled(False)
            return
        self.pb_ok.setEnabled(True)
        winner = self._winner()
        assert winner is not None
        self.lbl_status.setText(
            f"{winner.display_name} wins with {self._spins[winner].value()} VP"
        )

    @staticmethod
    def show_dialog(app: MainWindow, pod: Pod):
        dlg = CatanReportDialog(app, pod)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            games = dlg._games()
            if games is not None:  # OK is disabled on a tie
                app.report_match(pod, games)


class MainWindow(QMainWindow):
    PLIST_FMT = "-n -p -l".split()

    def __init__(self, core: Tournament):
        self.file_name = None

        QMainWindow.__init__(self)
        self.core = core if core else Tournament()

        """TODO: Custom theme
        extra = {

            # Button colors
            'danger': '#dc3545',
            'warning': '#ffc107',
            'success': '#17a2b8',

            # Font
            'font_family': 'monoespace',
            'font_size': '13px',
            'line_height': '13px',

            # Density Scale
            'density_scale': '-3',

            # environ
            'pyside6': True,
            'linux': True,

        }

        apply_stylesheet(app, theme='dark_amber.xml', extra=extra, css_file='ui/custom_theme.css')
        """

        self.setWindowTitle("EDH matchmaker")

        # Window code
        self.ui = uic.loadUi("./ui/MainWindow.ui")
        self.setCentralWidget(self.ui)

        # self.changeTitle()
        self.resize(900, 750)

        self.init_sort_dropdown()
        self.ui.cb_sort.currentIndexChanged.connect(self.cb_sort_set)

        # Inject player filter
        self.le_filter = QLineEdit()
        self.le_filter.setPlaceholderText("Filter players...")
        self.le_filter.setClearButtonEnabled(True)
        self.ui.verticalLayout_2.insertWidget(2, self.le_filter)
        self.le_filter.textChanged.connect(self.ui_filter_players)

        self.ui.pb_add_player.clicked.connect(
            lambda: self.add_player(self.ui.le_player_name.text())
        )
        self.ui.le_player_name.returnPressed.connect(
            lambda: self.add_player(self.ui.le_player_name.text())
        )

        self.ui.lv_players.customContextMenuRequested.connect(
            self.lv_players_rightclick_menu
        )

        self.ui.pb_reset_pods.clicked.connect(lambda: self.reset_pods())
        self.ui.pb_pods.clicked.connect(lambda: self.create_pods())
        self.ui.pb_new_seed.clicked.connect(lambda: self.new_seed())
        self._next_seed: int | None = None

        self.ui.actionReset_UI.triggered.connect(self.restore_ui)
        self.ui.actionRandom_Results.triggered.connect(lambda *_: self.random_results())
        self.ui.actionGenerate_Players.triggered.connect(
            lambda: GeneratePlayersDialog.show_dialog(self)
        )

        self.ui.actionNew_tour.triggered.connect(self.new_tour)
        self.ui.actionTour_config.triggered.connect(self.edit_tour)
        self.ui.actionSelect_Round.triggered.connect(self.select_round)
        self.ui.actionLoad_tour.triggered.connect(self.load_tour)
        self.ui.actionSave_As.triggered.connect(self.save_as)

        self.ui.actionPodsOnline.triggered.connect(self.export_pods_online)
        self.ui.actionPods.triggered.connect(self.export_pods)
        self.ui.actionStandings.triggered.connect(self.export_standings_dialog)

        self.ui.actionLoad_players.triggered.connect(lambda *_: self.load_players())

        # self.ui.actionJSON_Log.triggered.connect(lambda: print(self.core.parsable_log())) #TODO: Reimplement

        # self.ui.actionUndo.triggered.connect(self.undo)
        # self.ui.actionRedo.triggered.connect(self.redo)

        self.restore_ui()

        icon = QIcon("media/icon.ico")
        self.setWindowIcon(icon)

    @UILog.with_status
    def load_players(self):
        file, ext = QFileDialog.getOpenFileName(
            caption="Select text file with players to load...",
            filter="*.txt",
            initialFilter="*.txt",
        )
        if file:
            with open(file, "r", encoding="utf-8") as f:
                player_names = f.readlines()
            player_names = [p.strip() for p in player_names if p.strip()]
            self.core.add_player(player_names)
            self.restore_ui()

    def export_standings_dialog(self):
        ExportStandingsDialog.show_dialog(self)

    def export_pods_online(self):
        if self.core.tour_round:
            try:
                self.core.export_str(
                    self.core.get_pods_str(), None, StandingsExport.Target.WEB
                )
            except Exception as e:
                pass

    def export_pods(self):
        if self.core.tour_round:
            file, ext = QFileDialog.getSaveFileName(
                caption="Specify pods printout location...",
                filter="*.txt",
                initialFilter="*.txt",
            )
            if file:
                if not file.endswith(ext.replace("*", "")):
                    file = ext.replace("*", "{}").format(file)
                pods_str = self.core.get_pods_str()
                try:
                    self.core.export_str(pods_str, file, StandingsExport.Target.FILE)
                except OSError as e:
                    QMessageBox.warning(self, "Export failed", str(e))

    def init_sort_dropdown(self):
        values = [
            (SortMethod.RANK, SortOrder.ASCENDING),
            (SortMethod.RANK, SortOrder.DESCENDING),
            (SortMethod.ID, SortOrder.ASCENDING),
            (SortMethod.ID, SortOrder.DESCENDING),
            (SortMethod.NAME, SortOrder.ASCENDING),
            (SortMethod.NAME, SortOrder.DESCENDING),
        ]

        for tup in values:
            self.ui.cb_sort.addItem(
                "{} {}".format(tup[0].name, tup[1].name), userData=tup
            )

    def select_round(self):
        selected_round = RoundSelectWidget.show_dialog(self)
        if selected_round:
            self.core.tour_round = selected_round
            self.restore_ui()

    # def undo(self):
    #    self.core = TournamentAction.ACTIONS[-1].before
    #    self.restore_ui()

    # def redo(self):
    #    self.core = TournamentAction.ACTIONS[-1].after
    #    self.restore_ui()

    def restore_ui(self):

        # clear pods
        self.ui_clear_pods()
        self.ui_create_pods()

        # clear players
        self.ui.lv_players.clear()
        self.ui_create_player_list()

    def lv_players_rightclick_menu(self, position):
        # Popup menu
        pop_menu = QMenu()
        multiple = len(self.ui.lv_players.selectedItems()) > 1
        # Check if it is on the item when you right-click, if it is not, delete and modify will not be displayed.
        item = self.ui.lv_players.itemAt(position)
        if item:
            players = [i.player for i in self.ui.lv_players.selectedItems()] or [
                item.player
            ]
            can_redo = self._can_redo_top_cut(players)
            if item.player in self.core.tour_round.dropped_players:
                # A drop before the cut's first table reports can still become a redo.
                if not can_redo:
                    return
                self._add_redo_top_cut_action(pop_menu, players)
                pop_menu.exec(self.ui.lv_players.mapToGlobal(position))
                return
            delete_player_action = QAction(
                "Drop player" if not multiple else "Drop players", self
            )
            pop_menu.addAction(delete_player_action)
            delete_player_action.triggered.connect(lambda: self.lva_remove_player())

            if not multiple:
                rename_player_action = QAction("Rename player...", self)
                pop_menu.addAction(rename_player_action)
                rename_player_action.triggered.connect(
                    lambda: self.lva_rename_player()
                )

            if self.core.tour_round:
                if self.core.tour_round.pods:
                    add_to_pod_action = QMenu("Move to pod")
                    pop_menu.addMenu(add_to_pod_action)
                    for pod in self.core.tour_round.pods:
                        add_to_pod_action.addAction(
                            pod.name,
                            # lambda pod=pod: self.lva_add_to_pod(pod)
                            lambda x=pod: self.lva_move_to_pod(x),
                        )
                    # add_to_pod_action.addAction(add_to_pod_action)
                    # add_to_pod_action.triggered.connect(self.lva_add_to_pod)

            if multiple:
                pop_menu.addAction(
                    QAction("Create pod", self, triggered=lambda: self.lva_manual_pod())
                )  # type: ignore
            pop_menu.addAction(
                QAction(
                    "Toggle game loss", self, triggered=lambda: self.lva_game_loss()
                )
            )  # type: ignore
            pop_menu.addAction(
                QAction("Toggle bye", self, triggered=lambda: self.lva_bye())
            )  # type: ignore
            pop_menu.addAction(
                QAction(
                    "Set table preference...",
                    self,
                    triggered=lambda: self.lva_set_table_preference(),
                )
            )  # type: ignore
            if can_redo:
                self._add_redo_top_cut_action(pop_menu, players)
        pop_menu.exec(self.ui.lv_players.mapToGlobal(position))

    def _can_redo_top_cut(self, players: list[Player]) -> bool:
        """Whether the top cut can be redone without players now."""
        try:
            self.core.preview_redo_top_cut(players)
        except ValueError:
            return False
        return True

    def confirm_integrity(self, warnings: list[IntegrityWarning]) -> bool:
        """Asks the organizer to confirm integrity warnings: what will
        happen, why it is a warning, Cancel or OK."""
        return self.confirm(
            "\n\n".join(w.text() for w in warnings), IntegrityWarning.TITLE
        )

    def _add_redo_top_cut_action(self, menu: QMenu, players: list[Player]):
        menu.addAction(
            QAction(
                "Redo top cut without {}...".format(
                    ", ".join(p.display_name for p in players)
                ),
                self,
                triggered=lambda: self.lva_redo_top_cut(players),
            )
        )  # type: ignore

    @UILog.with_status
    def lva_redo_top_cut(self, players: list[Player]):
        warnings = self.core.preview_redo_top_cut(players)
        if self.confirm_integrity(warnings):
            self.core.redo_top_cut(players, confirmed=[w.code for w in warnings])
            self.restore_ui()

    def lva_remove_player(self):
        players = [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self.ui.lv_players.selectedItems()
        ]
        # player = self.ui.lv_players.currentItem().data(Qt.ItemDataRole.UserRole)
        ok = self.confirm(
            "Drop {}?".format(", ".join([p.display_name for p in players])),
            "Confirm player removal",
        )
        if ok:
            self.drop_player(players)
            self.ui.lv_players.clear()
            # self.ui_create_player_list()
            self.restore_ui()

    @UILog.with_status
    def lva_rename_player(self, new_name: str | None = None):
        item = self.ui.lv_players.currentItem()
        if item is None:
            return
        player = item.data(Qt.ItemDataRole.UserRole)
        if new_name is None:
            new_name, ok = QInputDialog.getText(
                self, "Rename player", "New name:", text=player.name
            )
            if not ok:
                return
        self.core.rename_player(player, new_name)
        self.restore_ui()

    def lva_move_to_pod(self, pod: Pod):
        self.move_players_to_pod(
            pod, [item.player for item in self.ui.lv_players.selectedItems()]
        )

    def lva_game_loss(self):
        players = [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self.ui.lv_players.selectedItems()
        ]
        ok = self.confirm(
            _game_loss_confirm_text(players, self.core.tour_round),
            "Confirm game loss status",
        )
        if ok:
            self.game_loss(players)

    def lva_bye(self):
        players = [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self.ui.lv_players.selectedItems()
        ]
        ok = self.confirm(
            "Toggle bye for: {}?".format(", ".join([p.display_name for p in players])),
            "Confirm bye status",
        )
        if ok:
            self.toggle_bye(players)

    def lva_set_table_preference(self, players: list[Player] | None = None):
        if players is None:
            players = [
                item.data(Qt.ItemDataRole.UserRole)
                for item in self.ui.lv_players.selectedItems()
            ]

        if not players:
            return

        current_pref = ""
        if len(players) == 1:
            current_pref = ", ".join(map(str, players[0].table_preference))

        text, ok = QInputDialog.getText(
            self,
            "Set Table Preference",
            "Enter table numbers (1-indexed, comma separated) for {}:".format(
                ", ".join([p.display_name for p in players])
            ),
            text=current_pref,
        )

        if ok:
            try:
                # Parse comma separated integers
                if text.strip() == "":
                    prefs = []
                else:
                    prefs = [int(p.strip()) for p in text.split(",") if p.strip()]

                for p in players:
                    p.set_table_preference(prefs)

                Log.log(
                    "Set table preferences for {} to {}".format(
                        ", ".join([p.display_name for p in players]), prefs
                    )
                )
                self.ui_update_player_list()
            except ValueError:
                QMessageBox.critical(
                    self,
                    "Error",
                    "Invalid input. Please enter a comma-separated list of numbers.",
                )

    def game_loss(self, players: list[Player]):
        """Routes a game-loss penalty: a lone seated MTG player opens
        MatchReportDialog with the opponent up a game (or the pod's own
        report pre-filled, if it already has one); everything else falls
        through to the ordinary toggle_game_loss (Commander, an unseated
        player, a multi-select)."""
        pod = _game_loss_target(players, self.core.tour_round)
        if pod is not None:
            (player,) = players
            opponent = next(p for p in pod.players if p != player)
            preset = None if pod.games else {opponent: 1}
            MatchReportDialog.show_dialog(self, pod, preset=preset)
            self.ui_update_player_list()
            self.ui_update_pods()
            return
        self.toggle_game_loss(players)

    @UILog.with_status
    def toggle_game_loss(self, players: list[Player]):
        if not isinstance(players, list):
            players = [players]

        self.core.toggle_game_loss(players)
        self.ui_update_player_list()
        self.ui_update_pods()

    @UILog.with_status
    def toggle_bye(self, players: list[Player]):
        if not isinstance(players, list):
            players = [players]

        self.core.toggle_bye(players)
        self.ui_update_player_list()
        self.ui_update_pods()

    @UILog.with_status
    def move_players_to_pod(self, pod: Pod, players: list[Player]):
        self.core.move_player_to_pod(pod, players, manual=True)

        # Log.log('Added {} to pod {}'.format(item.player.name, pod.id))
        self.ui_update_player_list()
        self.ui_update_pods()

    def cb_sort_set(self, idx):
        self.update_player_sort_method()
        context = TournamentContext(
            self.core,
            self.core.tour_round,
            self.core.get_standings(self.core.tour_round),
        )
        PlayerListItem.sort_with_context(self.ui.lv_players, context)
        pass

    @UILog.with_status
    def add_player(self, player_name):
        # player_name = self.ui.le_player_name.text()
        players = self.core.add_player(player_name)
        if len(players) == 1:
            player = players[0]
            self.ui.le_player_name.clear()
            tour_round = self.core.tour_round
            standings = self.core.get_standings(tour_round)
            context = TournamentContext(self.core, tour_round, standings)
            scoring = self.core.get_scoring_logic(self.core.config.scoring_logic)
            cols = (
                scoring.standings_columns(self.core, tour_round)
                if tour_round
                else []
            )
            list_item = PlayerListItem(player, p_fmt=self.PLIST_FMT, context=context)
            list_item.setText(_player_text(player, self.PLIST_FMT, context, cols))
            list_item.setData(Qt.ItemDataRole.UserRole, player)
            self.ui.lv_players.addItem(list_item)
        self.ui_update_player_list()

    @UILog.with_status
    def drop_player(self, player_name):
        # The caller rebuilds the list: a deleted player's row cannot be sorted.
        self.core.drop_player(player_name)

    @UILog.with_status
    def create_pods(self):
        seed, self._next_seed = self._next_seed, None
        if self.core.create_pairings(seed=seed):
            self.ui_clear_pods()
            self.ui_create_pods()
            self.ui_update_player_list()
            # if self.core.tour_round.seq > 0:
            # Log.log("Number of repeat pairings per pod:")
            # repeat_pairings = self.core.tour_round.repeat_pairings()
            # for i, pod in enumerate(self.core.tour_round.pods):
            #    Log.log(f"Pod {i}: {repeat_pairings[pod]}")

    @UILog.with_status
    def new_seed(self):
        self._next_seed = random.getrandbits(32)
        Log.log(f"New seed for the next pairing: {self._next_seed}")
        self.ui_update_seed_button()

    def ui_update_seed_button(self):
        tour_round = self.core.tour_round
        self.ui.pb_new_seed.setEnabled(
            tour_round is None or tour_round.done or not tour_round.pods
        )
        if self._next_seed is not None:
            self.ui.pb_new_seed.setToolTip(f"Next pairing uses seed {self._next_seed}")
        elif tour_round is not None and tour_round.seed is not None:
            self.ui.pb_new_seed.setToolTip(f"Current round seed: {tour_round.seed}")
        else:
            self.ui.pb_new_seed.setToolTip("Draw a new seed for the next pairing")

    @UILog.with_status
    def reset_pods(self):
        self.core.reset_pods()
        self.restore_ui()

    @UILog.with_status
    def lva_manual_pod(self):
        players = [
            p.data(Qt.ItemDataRole.UserRole)
            for p in self.ui.lv_players.selectedItems()
            if not p.data(Qt.ItemDataRole.UserRole).seated(self.core.tour_round)
        ]
        self.core.manual_pod(players)
        self.restore_ui()
        self.ui_update_player_list()

    def ui_create_pods(self):
        layout = self.ui.saw_content.layout()
        if self.core.tour_round:
            context = TournamentContext(
                self.core,
                self.core.tour_round,
                self.core.get_standings(self.core.tour_round),
            )
            for pod in self.core.tour_round.pods:
                layout.addWidget(PodWidget(self, pod, context=context))
        self.ui_update_seed_button()
        title = f"EDH matchmaker - {self.core.config.ruleset.removesuffix('Ruleset')}"
        if self.core.tour_round:
            title += f" - {round_label(self.core.tour_round)}"
        self.setWindowTitle(title)

    def ui_clear_pods(self):
        layout = self.ui.saw_content.layout()
        for i in reversed(range(layout.count())):
            widget = layout.itemAt(i).widget()
            if widget:
                widget.setParent(None)

    def ui_update_pods(self):
        layout = self.ui.saw_content.layout()
        for i in reversed(range(layout.count())):
            widget = layout.itemAt(i).widget()
            widget.refresh_ui()

    def confirm(self, message, title=""):
        reply = QMessageBox()
        # Force cancel left and OK right
        reply.setStyleSheet("*{button-layout: 3}")
        reply.setText(message)
        reply.setWindowTitle(title)
        reply.setStandardButtons(
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok
        )

        x = reply.exec()

        return x == QMessageBox.StandardButton.Ok

    def set_list_item_color(self, item: QListWidgetItem, context: TournamentContext):
        player: Player = item.data(Qt.ItemDataRole.UserRole)

        if self.core.tour_round is None:
            return

        result = player.result(self.core.tour_round)

        if player in self.core.tour_round.dropped_players:
            item.setBackground(PlayerListItem.Color.DROP)
        elif player.seated(self.core.tour_round):
            if result == Player.EResult.PENDING:
                item.setBackground(PlayerListItem.Color.SEATED)
            elif result == Player.EResult.LOSS:
                if player in context.tour_round.game_loss:
                    item.setBackground(PlayerListItem.Color.GAMELOSS)
                else:
                    item.setBackground(PlayerListItem.Color.DEFEAT)
            elif result == Player.EResult.WIN:
                item.setBackground(PlayerListItem.Color.WIN)
            elif result == Player.EResult.DRAW:
                item.setBackground(PlayerListItem.Color.DRAW)
        else:
            if player in context.tour_round.game_loss:
                item.setBackground(PlayerListItem.Color.GAMELOSS)
            elif player in context.tour_round.byes:
                item.setBackground(PlayerListItem.Color.BYE)
            else:
                item.setBackground(PlayerListItem.Color.UNSEATED)

    def ui_update_player_list(self):
        self.ui_update_seed_button()
        tour_round = self.core.tour_round
        context = TournamentContext(
            self.core,
            tour_round,
            self.core.get_standings(tour_round),
        )
        scoring = self.core.get_scoring_logic(self.core.config.scoring_logic)
        cols = (
            scoring.standings_columns(self.core, tour_round)
            if tour_round
            else []
        )
        for row in range(self.ui.lv_players.count()):
            item = self.ui.lv_players.item(row)
            data: Player = item.data(Qt.ItemDataRole.UserRole)

            self.set_list_item_color(item, context)

            item.setText(_player_text(data, self.PLIST_FMT, context, cols))
        PlayerListItem.sort_with_context(self.ui.lv_players, context)
        self.ui_filter_players()

    def ui_filter_players(self):
        filter_text = self.le_filter.text().lower()
        for i in range(self.ui.lv_players.count()):
            item = self.ui.lv_players.item(i)
            # Access player via the item property defined in core.py (it's actually PlayerListItem class in run_ui.py)
            player_name = item.player.name.lower()
            item.setHidden(filter_text not in player_name)

    def update_player_sort_method(self):
        sort_method, sort_order = self.ui.cb_sort.itemData(
            self.ui.cb_sort.currentIndex()
        )  # type: ignore
        if Player.SORT_METHOD != sort_method:
            Player.SORT_METHOD = sort_method
        if Player.SORT_ORDER != sort_order:
            Player.SORT_ORDER = sort_order

    def ui_create_player_list(self):
        tour_round = self.core.tour_round
        standings = self.core.get_standings(tour_round)
        context = TournamentContext(self.core, tour_round, standings)
        scoring = self.core.get_scoring_logic(self.core.config.scoring_logic)
        cols = (
            scoring.standings_columns(self.core, tour_round)
            if tour_round
            else []
        )
        for p in self.core.players:
            list_item = PlayerListItem(p, p_fmt=self.PLIST_FMT, context=context)
            list_item.setText(_player_text(p, self.PLIST_FMT, context, cols))
            list_item.setData(Qt.ItemDataRole.UserRole, p)
            self.set_list_item_color(list_item, context)
            self.ui.lv_players.addItem(list_item)
        self.update_player_sort_method()
        PlayerListItem.sort_with_context(self.ui.lv_players, context)
        self.ui_filter_players()

    @UILog.with_status
    def random_results(self):
        self.core.random_results()
        self.restore_ui()

    @UILog.with_status
    def report_win(self, player: Player):
        self.core.report_win(player)
        self.ui_update_player_list()

    @UILog.with_status
    def report_draw(self, players: list[Player]):
        Log.log(
            "Reporting draw for players: {}.".format(
                ", ".join([p.display_name for p in players])
            )
        )
        self.core.report_draw(players)
        self.ui_update_player_list()

    @UILog.with_status
    def report_match(self, pod: Pod, games: list[IGameResult]):
        self.core.report_match(pod, games)
        self.ui_update_player_list()
        self.ui_update_pods()

    @UILog.with_status
    def reset_result(self, pod: Pod):
        self.core.reset_result(pod)
        self.ui_update_player_list()
        self.ui_update_pods()

    @UILog.with_status
    def bench_players(self, players: list[Player]):
        Log.log("Bench players: {}.".format(", ".join([p.display_name for p in players])))
        self.core.bench_players(players)
        self.ui_update_player_list()

    @UILog.with_status
    def delete_pod(self, pod: Pod):
        self.core.delete_pod(pod)
        self.ui_update_player_list()

    def save_as(self):
        file, ext = QFileDialog.getSaveFileName(
            caption="Specify log location...",
            filter="*.json",
            initialFilter="*.json",
            directory=os.path.dirname(TournamentAction.DEFAULT_LOGF),
        )
        if file:
            if not file.endswith(ext.replace("*", "")):
                file = ext.replace("*", "{}").format(file)
            TournamentAction.LOGF = file
            self.core.log_path = None
            TournamentAction.store(self.core)

    def new_tour(self):
        TournamentConfigDialog.show_dialog(self)
        self.restore_ui()

    def edit_tour(self):
        TournamentConfigDialog.show_edit_dialog(self)
        self.restore_ui()

    def load_tour(self):
        file, ext = QFileDialog.getOpenFileName(
            caption="Select a log to open...",
            directory=os.path.dirname(TournamentAction.DEFAULT_LOGF),
            filter="*.json",
            initialFilter="*.json",
        )
        if file:
            try:
                loaded = TournamentAction.load(file)
            except Exception as e:
                QMessageBox.critical(self, "Failed to load tournament", str(e))
                return
            if loaded is not None:
                TournamentAction.LOGF = file
                self.core = loaded
            else:
                self.core = Tournament()
            self.restore_ui()


class PodWidget(QWidget):
    class Color:
        WIN = QColor(24, 165, 85)
        DEFEAT = QColor(241, 118, 120)
        GAMELOSS = QColor(219, 7, 61)
        DRAW = QColor(186, 84, 207)
        DROP = QColor(128, 128, 128)

    PLIST_FMT = "-n -p".split()

    def __init__(
        self,
        app: MainWindow,
        pod: Pod,
        parent=None,
        context: TournamentContext | None = None,
    ):
        QWidget.__init__(self, parent=parent)
        self.app = app
        self.pod = pod
        self.ui = uic.loadUi("./ui/PodWidget.ui", self)
        self.refresh_ui(context=context)

        self.ui.lw_players.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.ui.lw_players.customContextMenuRequested.connect(self.rightclick_menu)
        self.ui.lw_players.itemDoubleClicked.connect(self._on_double_click)

    def _on_double_click(self, *_):
        if _scored(self.pod) or _vp_scored(self.pod):
            self.report_score()

    def refresh_ui(self, context: TournamentContext | None = None):
        if not self.pod.players:
            self.setParent(None)
            return

        if context is None:
            context = TournamentContext(
                self.app.core,
                self.pod.tour_round,
                self.app.core.get_standings(self.pod.tour_round),
            )

        self.ui.lbl_pod_id.setText(self._pod_label())
        self.lw_players.clear()
        for p in self.pod.players:
            list_item = PlayerListItem(p, p_fmt=self.PLIST_FMT, context=context)
            list_item.setData(Qt.ItemDataRole.UserRole, p)
            self.lw_players.addItem(list_item)
            if self.pod.done:
                if p in context.tour_round.game_loss:
                    list_item.setBackground(PodWidget.Color.GAMELOSS)
                elif p in self.pod.result:
                    if self.pod.result_type == Pod.EResult.DRAW:
                        list_item.setBackground(PodWidget.Color.DRAW)
                    elif self.pod.result_type == Pod.EResult.WIN:
                        list_item.setBackground(PodWidget.Color.WIN)
                else:
                    list_item.setBackground(PodWidget.Color.DEFEAT)
                    #    list_item.setBackground(PlayerListItem.Color.pod_loss)
                # if p in self.pod.tour_round.game_loss:
                #    list_item.setBackground(PlayerListItem.Color.pod_loss)

        self.lw_players.setFixedHeight(
            self.lw_players.sizeHintForRow(0) * self.lw_players.count()
            + 2 * self.lw_players.frameWidth()
        )

    def _pod_label(self) -> str:
        if _scored(self.pod):
            ruleset = self.pod.tour_round.tour.ruleset
            g = ruleset.params(self.pod.tour_round)["games_to_win"]
            label = f"{self.pod.name} - Bo{2 * g - 1}"
            if self.pod.games:
                tally: dict[Player, int] = {p: 0 for p in self.pod.players}
                draws = 0
                for game in self.pod.games:
                    if len(game.winners) == 1:
                        (uid,) = game.winners
                        player = Player.get(self.pod.tour, uid)
                        tally[player] += 1
                    else:
                        draws += 1
                scores = "-".join(str(tally[p]) for p in self.pod.players)
                if draws:
                    scores = f"{scores}-{draws}"
                label = f"{label} - {scores}"
            return label
        return "{} - {} players".format(self.pod.name, len(self.pod.players))

    def rightclick_menu(self, position):
        # Popup menu
        pop_menu = QMenu()

        selected_pod_players = [i.player for i in self.lw_players.selectedItems()]
        n_selected = len(selected_pod_players)

        # Check if it is on the item when you right-click, if it is not, delete and modify will not be displayed.
        if self.ui.lw_players.itemAt(position):
            if _scored(self.pod) or _vp_scored(self.pod):
                pop_menu.addAction(
                    QAction("Report score...", self, triggered=self.report_score)
                )
            if _vp_scored(self.pod):
                pass  # a Catan win needs VP: Report score is the only report
            elif n_selected == 1:
                pop_menu.addAction(
                    QAction(
                        "Report win (g-0)" if _scored(self.pod) else "Report win",
                        self,
                        triggered=self.report_win,
                    )
                )
            else:
                pop_menu.addAction(
                    QAction("Report draw", self, triggered=self.report_draw)
                )

        move_pod = QMenu("Move to pod")
        pop_menu.addMenu(move_pod)
        for pod in self.app.core.tour_round.pods:
            if pod != self.pod:
                move_pod.addAction(
                    pod.name,
                    lambda pod=pod, players=selected_pod_players: (
                        self.app.move_players_to_pod(pod, players)
                    ),
                )

        pop_menu.addAction(
            QAction(
                "Bench player" if n_selected == 1 else "Bench players",
                self,
                triggered=self.bench_players,
            )
        )  # type: ignore
        pop_menu.addAction(
            QAction("Toggle game loss", self, triggered=self.toggle_game_loss)
        )  # type: ignore
        pop_menu.addAction(QAction("Assign bye", self, triggered=self.assign_bye))  # type: ignore
        pop_menu.addAction(
            QAction(
                "Set table preference...",
                self,
                triggered=lambda: self.app.lva_set_table_preference(
                    selected_pod_players
                ),
            )
        )  # type: ignore
        pop_menu.addSeparator()
        pop_menu.addAction(QAction("Delete pod", self, triggered=self.delete_pod))  # type: ignore
        pop_menu.addAction(QAction("Reset result", self, triggered=self.reset_result))  # type: ignore

        # rename_player_action.triggered.connect(self.lva_rename_player)
        pop_menu.exec(self.ui.lw_players.mapToGlobal(position))

    def report_score(self):
        if _vp_scored(self.pod):
            CatanReportDialog.show_dialog(self.app, self.pod)
        else:
            MatchReportDialog.show_dialog(self.app, self.pod)
        self.refresh_ui()

    def report_win(self):
        player = self.lw_players.currentItem().data(Qt.ItemDataRole.UserRole)
        if _scored(self.pod):
            g = self.pod.tour_round.tour.ruleset.params(self.pod.tour_round)[
                "games_to_win"
            ]
            message = f"Report player {player.display_name} won {g}-0?"
        else:
            message = "Report player {} won?".format(player.display_name)
        ok = self.app.confirm(message, "Confirm result")
        if ok:
            self.app.report_win(player)
            # self.deleteLater()
        # context = TournamentContext(self.app.core, self.pod.tour_round, self.app.core.get_standings(self.pod.tour_round))
        self.refresh_ui()

    def report_draw(self):
        players = [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self.lw_players.selectedItems()
        ]
        ok = self.app.confirm(
            "Report draw for players:\n\n{}".format(
                "\n".join([p.display_name for p in players])
            ),
            "Confirm result",
        )
        if ok:
            self.app.report_draw(players)
            # self.deleteLater()
            self.app.ui_update_player_list()
            self.refresh_ui()

    def reset_result(self):
        if self.pod.result_type != Pod.EResult.PENDING:
            self.app.reset_result(self.pod)
            self.refresh_ui()

    def bench_players(self):
        players = [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self.lw_players.selectedItems()
        ]
        if len(players) == self.pod._players:
            self.deleteLater()
        self.app.bench_players(players)
        self.refresh_ui()

    def delete_pod(self):
        self.app.delete_pod(self.pod)
        self.refresh_ui()

    def toggle_game_loss(self):
        players = [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self.lw_players.selectedItems()
        ]
        ok = self.app.confirm(
            _game_loss_confirm_text(players, self.pod.tour_round),
            "Confirm game loss penalty",
        )
        if ok:
            self.app.game_loss(players)

    def assign_bye(self):
        players = [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self.lw_players.selectedItems()
        ]
        ok = self.app.confirm(
            "Assign bye for players:\n\n{}".format(
                "\n".join([p.display_name for p in players])
            ),
            "Confirm bye assignment",
        )
        if ok:
            self.app.toggle_bye(players)


class RoundSelectWidget(QDialog):
    def __init__(self, core: Tournament, parent=None):
        QDialog.__init__(self, parent)

        self.core = core

        self.ui = uic.loadUi("./ui/RoundSelectWidget.ui", self)
        assert self.ui is not None
        self.restore_ui()

    def restore_ui(self):
        for tour_round in self.core.rounds:
            item = QListWidgetItem(round_label(tour_round))
            item.setData(Qt.ItemDataRole.UserRole, tour_round)
            self.ui.lw_rounds.addItem(item)

        self.ui.pb_confirm.clicked.connect(
            lambda: self.done(QDialog.DialogCode.Accepted)
        )
        self.ui.pb_cancel.clicked.connect(
            lambda: self.done(QDialog.DialogCode.Rejected)
        )

    @staticmethod
    def show_dialog(parent=None):
        dlg = RoundSelectWidget(parent.core)
        dlg.show()
        result = dlg.exec()
        if result:
            selected_round = dlg.ui.lw_rounds.currentItem().data(
                Qt.ItemDataRole.UserRole
            )
            return selected_round
        return None


class TournamentConfigDialog(QDialog):
    def __init__(self, parent=None, reset: bool = True):
        QDialog.__init__(self, parent)
        self.core: Tournament = parent.core

        # True for a new tournament (show_dialog), False to edit the running
        # one (show_edit_dialog) - must be set before restore_ui, which uses
        # it to decide whether the ruleset combo starts disabled.
        self.reset = reset

        self.ui = uic.loadUi("./ui/TournamentConfigDialog.ui", self)
        assert self.ui is not None

        self._scoring_form: ParamForm | None = None
        self._scoring_form_logic: str | None = None
        self._pairing_combos: list = []
        # One entry per round (aligned with _pairing_combos): the round's
        # pairing-param ParamForm, or None when its logic ships no parameters.
        self._pairing_forms: list = []
        # One entry per round (aligned with _pairing_combos): the round's
        # ruleset-param ParamForm (e.g. games_to_win), or None when the
        # ruleset ships no parameters.
        self._ruleset_forms: list = []
        # Playoff-stage ruleset-param forms, keyed by stage value.
        self._playoff_forms: dict = {}
        # The tournament's global pod-size editor; drives which pairing logics
        # each round may offer (see _rebuild_pairing_rows).
        self._pod_size_editor: PodSizeEditor | None = None
        self.ui.cb_allow_bye.stateChanged.connect(self.ui.sb_max_byes.setEnabled)
        self.ui.cb_scoringLogic.currentIndexChanged.connect(
            self._rebuild_scoring_form
        )
        self.ui.cb_topCut.currentIndexChanged.connect(
            lambda *_: self._rebuild_playoff_rows()
        )
        self.ui.sb_nRounds.valueChanged.connect(
            lambda *_: self._rebuild_pairing_rows()
        )
        self.ui.pb_browse.clicked.connect(self.select_log_location)
        self.ui.pb_confirm.clicked.connect(self.apply_choices)

        self.restore_ui()

    def restore_ui(self):
        # Load and set bye option
        self.cb_allow_bye.setChecked(self.core.config.allow_bye)
        # Pod sizes before the ruleset combo: _apply_ruleset filters/resets them.
        self._pod_size_editor = PodSizeEditor(list(self.core.config.pod_sizes))
        self._pod_size_editor.changed.connect(self._on_pod_sizes_changed)
        pod_layout = self.ui.w_pod_sizes.layout()
        pod_layout.addWidget(self._pod_size_editor)

        # Populate cb_ruleset and preselect the tournament's current ruleset.
        for name in Tournament.ruleset_names():
            self.ui.cb_ruleset.addItem(name.removesuffix("Ruleset"), name)
        idx = self.ui.cb_ruleset.findData(self.core.config.ruleset)
        self.ui.cb_ruleset.setCurrentIndex(idx if idx >= 0 else 0)
        if not self.reset and self.core.has_results:
            self.ui.cb_ruleset.setEnabled(False)
            self.ui.cb_ruleset.setToolTip("Game is fixed once pairings exist.")
        self.ui.cb_ruleset.currentIndexChanged.connect(
            lambda *_: self._apply_ruleset(initial=False)
        )

        self.sb_nRounds.setValue(self.core.config.n_rounds)
        self.sb_max_byes.setValue(self.core.config.max_byes)
        self.ui.cb_auto_export.setChecked(self.core.config.auto_export)

        # Seeds pod sizes/scoring/top-cut/byes from the current config, then
        # builds the pairing and playoff rows.
        self._apply_ruleset(initial=True)

        if TournamentAction.LOGF:
            self.ui.le_log_location.setText(TournamentAction.LOGF)
        else:
            self.ui.le_log_location.setText(
                os.path.abspath(TournamentAction.DEFAULT_LOGF)
            )

    def _apply_ruleset(self, initial: bool):
        """Seeds every ruleset-dependent widget for the selected game.

        Runs once on load (initial=True, seeded from self.core.config) and
        again whenever the user changes cb_ruleset (initial=False, reset to
        that ruleset's own defaults, so switching rulesets discards the old
        ruleset's edits).
        """
        name = self.ui.cb_ruleset.currentData()
        if name is None:
            return
        ruleset = Tournament.get_ruleset(name)

        if self._pod_size_editor is not None:
            if not initial:
                self._pod_size_editor.reset(list(ruleset.DEFAULT_POD_SIZES))
            self._pod_size_editor.set_allowed(ruleset.ALLOWED_POD_SIZES)

        # Scoring: only logics compatible with the tournament's pod sizes are
        # offered (see Tournament.selectable_scoring_logics, the same filter
        # selectable_pairing_logics applies to pairing logic); preselect the
        # ruleset's default on a change, else the tournament's current pick.
        preselect_scoring = (
            self.core.config.scoring_logic if initial else ruleset.DEFAULT_SCORING_LOGIC
        )
        self._rebuild_scoring_choices(preselect_scoring)

        # Top cut: only the choices this ruleset's PLAYOFFS plan supports.
        # Keep the current choice if it is still offered, else None.
        prev_top_cut = (
            self.core.config.top_cut
            if initial
            else self.ui.cb_topCut.currentData()
        )
        self.ui.cb_topCut.blockSignals(True)
        self.ui.cb_topCut.clear()
        self.ui.cb_topCut.addItem("None", TournamentConfiguration.TopCut.NONE)
        for k in sorted(ruleset.PLAYOFFS):
            self.ui.cb_topCut.addItem(f"Top {k}", TournamentConfiguration.TopCut(k))
        idx = self.ui.cb_topCut.findData(prev_top_cut)
        self.ui.cb_topCut.setCurrentIndex(idx if idx >= 0 else 0)
        self.ui.cb_topCut.blockSignals(False)

        # allow_bye follows the ruleset's default on a game change, like the
        # pod sizes above (Catan: off).
        if not initial:
            assert self.ui is not None
            self.ui.cb_allow_bye.setChecked(ruleset.DEFAULT_ALLOW_BYE)

        # Byes: a ruleset that requires them (e.g. Mtg1v1Ruleset) hides the
        # controls and pins allow_bye on.
        required = ruleset.BYES_REQUIRED
        self.ui.cb_allow_bye.setVisible(not required)
        self.ui.label_5.setVisible(not required)
        self.ui.sb_max_byes.setVisible(not required)
        if required:
            self.ui.cb_allow_bye.setChecked(True)
            # sb_max_byes stays hidden while required, but its value still
            # feeds config.max_byes on apply - a prior ruleset that allowed
            # 0 byes must not leave this ruleset's hard requirement unmet.
            if self.ui.sb_max_byes.value() < 1:
                self.ui.sb_max_byes.setValue(1)

        self._rebuild_pairing_rows(reset_ruleset_params=not initial)
        self._rebuild_playoff_rows(reset_ruleset_params=not initial)

    def _on_pod_sizes_changed(self, *_):
        """Re-filters scoring and pairing choices after an edit to the pod
        sizes (not a ruleset change - that goes through _apply_ruleset)."""
        self._rebuild_scoring_choices(self.ui.cb_scoringLogic.currentData())
        self._rebuild_pairing_rows()

    def _rebuild_scoring_choices(self, preselect: str | None):
        """Repopulates cb_scoringLogic with the logics compatible with the
        tournament's current pod sizes (see selectable_scoring_logics), then
        preselects `preselect` if still offered, else the first choice."""
        pod_sizes = self._pod_size_editor.values() if self._pod_size_editor else None
        assert self.ui is not None
        selectable = Tournament.selectable_scoring_logics(pod_sizes, self.ui.cb_ruleset.currentData())
        self.ui.cb_scoringLogic.blockSignals(True)
        self.ui.cb_scoringLogic.clear()
        for logic_name in selectable:
            self.ui.cb_scoringLogic.addItem(
                logic_name.removeprefix("Scoring"), logic_name
            )
        idx = self.ui.cb_scoringLogic.findData(preselect)
        self.ui.cb_scoringLogic.setCurrentIndex(idx if idx >= 0 else 0)
        self.ui.cb_scoringLogic.blockSignals(False)
        self._rebuild_scoring_form()

    def _rebuild_scoring_form(self, *_):
        """Generates the parameter widgets for the selected scoring logic.

        Called on load and whenever the scoring-logic dropdown changes. The
        widgets come entirely from the algorithm's PARAM_SPEC, seeded from the
        tournament's current scoring_params on the first build, kept as-is when
        only the pod sizes changed (same logic), else the logic's own defaults
        - the old logic's values must not leak into a newly chosen one.
        """
        logic_name = self.ui.cb_scoringLogic.currentData()
        if logic_name is None:
            return
        logic = Tournament.get_scoring_logic(logic_name)
        if self._scoring_form is None:
            seed = logic.params(self.core)
        elif logic_name == self._scoring_form_logic:
            seed = self._scoring_form.values()
        else:
            seed = {}
        form = ParamForm(logic.PARAM_SPEC, seed)
        self._scoring_form_logic = logic_name

        layout = self.ui.w_scoring_params.layout()
        if self._scoring_form is not None:
            self._scoring_form.setParent(None)
            self._scoring_form.deleteLater()
        layout.addWidget(form)
        self._scoring_form = form

    def _rebuild_pairing_rows(self, *_, reset_ruleset_params: bool = False):
        """One pairing envelope per Swiss round, driven by the rounds count.

        Each round gets a group box with a pairing-logic dropdown, that
        logic's own parameter widgets, and (when the ruleset takes
        parameters, e.g. games_to_win) the ruleset's parameter widgets.
        Only pairing logics compatible with the tournament's pod sizes are
        offered (see selectable_pairing_logics). Rebuilt when the rounds
        count, the pod sizes, or the ruleset change; existing picks and
        edited values are kept when still valid, except ruleset-param
        values, which reset to {} on a ruleset change (reset_ruleset_params).
        """
        n = self.ui.sb_nRounds.value()
        prev_logics = [c.currentData() for c in self._pairing_combos]
        prev_params = [f.values() if f else {} for f in self._pairing_forms]
        prev_ruleset_params = (
            []
            if reset_ruleset_params
            else [f.values() if f else {} for f in self._ruleset_forms]
        )
        layout = self.ui.w_pairing_rounds.layout()
        _clear_layout(layout)
        self._pairing_combos = []
        self._pairing_forms = []
        self._ruleset_forms = []
        pod_sizes = self._pod_size_editor.values() if self._pod_size_editor else None
        assert self.ui is not None
        selectable = Tournament.selectable_pairing_logics(pod_sizes, self.ui.cb_ruleset.currentData())
        configured = self.core.config.pairing_logics
        configured_params = self.core.config.pairing_params
        configured_ruleset_params = (
            []
            if reset_ruleset_params
            else [
                r.get("ruleset_params", {}) for r in self.core.config.pairing_rounds
            ]
        )
        ruleset_name = self.ui.cb_ruleset.currentData()
        ruleset = Tournament.get_ruleset(ruleset_name) if ruleset_name else None
        for seq in range(n):
            if seq < len(prev_logics) and prev_logics[seq] in selectable:
                preselect = prev_logics[seq]
            elif seq < len(configured) and configured[seq] in selectable:
                preselect = configured[seq]
            else:
                adaptive = ruleset.swiss_pairing_logic(self.core, seq) if ruleset else None
                # Fall back to the first compatible logic if the adaptive pick
                # is not offered for these pod sizes (for example size-2 pods).
                preselect = adaptive if adaptive in selectable else (
                    selectable[0] if selectable else None
                )

            box = QGroupBox(f"Round {seq + 1}")
            vbox = QVBoxLayout(box)
            combo = QComboBox()
            for logic_name in selectable:
                combo.addItem(logic_name.replace("Pairing", ""), logic_name)
            idx = combo.findData(preselect)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            vbox.addWidget(combo)
            # Container the per-round pairing-param form is (re)built into.
            holder = QWidget()
            holder_layout = QVBoxLayout(holder)
            holder_layout.setContentsMargins(0, 0, 0, 0)
            vbox.addWidget(holder)
            # Container the per-round ruleset-param form is (re)built into.
            ruleset_holder = QWidget()
            ruleset_holder_layout = QVBoxLayout(ruleset_holder)
            ruleset_holder_layout.setContentsMargins(0, 0, 0, 0)
            vbox.addWidget(ruleset_holder)
            layout.addWidget(box)

            self._pairing_combos.append(combo)
            self._pairing_forms.append(None)
            self._ruleset_forms.append(None)
            # Param seed: values edited this session win, else stored config.
            if seq < len(prev_params) and prev_params[seq]:
                param_seed = prev_params[seq]
            elif seq < len(configured_params):
                param_seed = configured_params[seq]
            else:
                param_seed = {}
            self._build_round_param_form(seq, holder, param_seed)
            if seq < len(prev_ruleset_params) and prev_ruleset_params[seq]:
                ruleset_seed = prev_ruleset_params[seq]
            elif seq < len(configured_ruleset_params):
                ruleset_seed = configured_ruleset_params[seq]
            else:
                ruleset_seed = {}
            self._build_round_ruleset_form(seq, ruleset_holder, ruleset, ruleset_seed)
            # Switching a round's logic resets its params to that logic's
            # defaults (seed {}), mirroring the scoring form's behavior.
            combo.currentIndexChanged.connect(
                lambda _=None, s=seq, h=holder: self._build_round_param_form(s, h, {})
            )

    def _build_round_param_form(self, seq, holder, param_seed):
        """(Re)builds the parameter widgets for one round's selected logic.

        seq indexes the round; holder is the container inside that round's
        envelope; param_seed starts the widgets (empty resets to defaults). A
        logic with no parameters leaves the holder empty and stores None.
        """
        holder_layout = holder.layout()
        assert holder_layout is not None  # created in _rebuild_pairing_rows
        _clear_layout(holder_layout)
        self._pairing_forms[seq] = None
        name = self._pairing_combos[seq].currentData()
        if name is None:
            return
        logic = Tournament.get_pairing_logic(name)
        if not logic.PARAM_SPEC:
            return
        form = ParamForm(logic.PARAM_SPEC, {**logic.DEFAULT_PARAMS, **param_seed})
        holder_layout.addWidget(form)
        self._pairing_forms[seq] = form

    def _build_round_ruleset_form(self, seq, holder, ruleset, ruleset_seed):
        """(Re)builds the ruleset-param widgets for one Swiss round.

        Mirrors _build_round_param_form, but for the ruleset's own
        parameters (e.g. Mtg1v1Ruleset's games_to_win) rather than the
        pairing logic's. A ruleset with no parameters leaves the holder
        empty and stores None.
        """
        holder_layout = holder.layout()
        assert holder_layout is not None  # created in _rebuild_pairing_rows
        _clear_layout(holder_layout)
        self._ruleset_forms[seq] = None
        if ruleset is None or not ruleset.PARAM_SPEC:
            return
        form = ParamForm(
            ruleset.PARAM_SPEC,
            {**ruleset.round_defaults(self.core.config), **ruleset_seed},
        )
        holder_layout.addWidget(form)
        self._ruleset_forms[seq] = form

    def _rebuild_playoff_rows(self, *_, reset_ruleset_params: bool = False):
        """One envelope per playoff stage the current top cut plays, each
        holding that stage's ruleset-param widgets (e.g. a Bo5 final's
        games_to_win). Nothing is shown when the ruleset takes no
        parameters or no top cut is selected. Runs on load, whenever
        cb_topCut changes, and from _apply_ruleset on a ruleset change
        (reset_ruleset_params clears edited values, since they belonged to
        the previous ruleset's stages)."""
        prev_forms = {} if reset_ruleset_params else dict(self._playoff_forms)
        layout = self.ui.w_playoff_rounds.layout()
        _clear_layout(layout)
        self._playoff_forms = {}

        ruleset_name = self.ui.cb_ruleset.currentData()
        ruleset = Tournament.get_ruleset(ruleset_name) if ruleset_name else None
        top_cut = self.ui.cb_topCut.currentData()
        if ruleset is None or not top_cut:
            return
        spec = {n: s for n, s in ruleset.PARAM_SPEC.items() if not s.swiss_only}
        if not spec:
            return
        configured = self.core.config.playoff_rounds
        for stage, _logic_name in ruleset.PLAYOFFS.get(int(top_cut), ()):
            prev_form = prev_forms.get(stage)
            if prev_form is not None:
                seed = prev_form.values()
            else:
                seed = configured.get(stage, {}).get("ruleset_params", {})
            box = QGroupBox(f"Top {stage}")
            vbox = QVBoxLayout(box)
            form = ParamForm(spec, {**ruleset.round_defaults(self.core.config), **seed})
            vbox.addWidget(form)
            layout.addWidget(box)
            self._playoff_forms[stage] = form

    def _changed_ruleset_params(self, form: ParamForm | None) -> dict:
        """A ruleset-param form's values, minus any equal to that ruleset's
        own default, so the sidecar default stays the tournament default and
        only overrides are stored)."""
        if form is None:
            return {}
        ruleset_name = self.ui.cb_ruleset.currentData()
        ruleset = Tournament.get_ruleset(ruleset_name) if ruleset_name else None
        defaults = ruleset.round_defaults(self.core.config) if ruleset else {}
        return {k: v for k, v in form.values().items() if defaults.get(k) != v}

    def select_log_location(self):
        file, ext = QFileDialog.getSaveFileName(
            caption="Specify log location...",
            filter="*.json",
            initialFilter="*.json",
            directory=os.path.dirname(TournamentAction.DEFAULT_LOGF),
        )
        if file:
            if not file.endswith(ext.replace("*", "")):
                file = ext.replace("*", "{}").format(file)
            self.ui.le_log_location.setText(file)

    def apply_choices(self):
        if self.ui.cb_scoringLogic.currentData() is None:
            QMessageBox.critical(
                self,
                "Error",
                "No scoring logic supports the chosen pod sizes.",
            )
            return
        log_path = self.ui.le_log_location.text()
        # A new tournament is stored immediately, so an existing file at the
        # chosen path (the dialog prefills the current log) would be lost.
        if (
            self.reset
            and os.path.exists(log_path)
            and QMessageBox.question(
                self,
                "Overwrite log?",
                f"{log_path} already exists and will be overwritten by the "
                "new tournament. Continue?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        TournamentAction.LOGF = log_path
        self.core.log_path = None
        self.config = TournamentConfiguration(
            ruleset=self.ui.cb_ruleset.currentData(),
            allow_bye=self.cb_allow_bye.isChecked(),
            # The tournament's pod sizes (ordered, preference first). These also
            # decide which pairing logics each round may use.
            pod_sizes=(
                self._pod_size_editor.values() if self._pod_size_editor else [4, 3]
            ),
            n_rounds=self.sb_nRounds.value(),
            max_byes=self.sb_max_byes.value(),
            auto_export=self.cb_auto_export.isChecked(),
            top_cut=self.ui.cb_topCut.currentData(),
            scoring_logic=self.ui.cb_scoringLogic.currentData(),
            # Read only the selected algorithm's params, straight off the
            # generated form (see _rebuild_scoring_form).
            scoring_params=(
                self._scoring_form.values() if self._scoring_form else {}
            ),
            # One entry per round (see _rebuild_pairing_rows): the chosen
            # pairing logic/params and the ruleset param overrides - only the
            # values that differ from the ruleset's own defaults, so the
            # sidecar default stays the tournament default.
            pairing_rounds=[
                {
                    "logic": combo.currentData(),
                    "params": form.values() if form else {},
                    "ruleset_params": self._changed_ruleset_params(rform),
                }
                for combo, form, rform in zip(
                    self._pairing_combos, self._pairing_forms, self._ruleset_forms
                )
            ],
            # Playoff-stage ruleset param overrides, same "only the diffs"
            # rule; a stage with nothing to override is left out entirely.
            playoff_rounds={
                stage: {"ruleset_params": overrides}
                for stage, form in self._playoff_forms.items()
                if (overrides := self._changed_ruleset_params(form))
            },
            # Carried over unedited, so an edit does not silently reset them.
            standings_export=self.core.config.standings_export,
            **{
                k: getattr(self.core.config, k)
                for k in self.core.config.GAME_FIELDS
            },
        )
        if self.reset:
            try:
                t = Tournament(
                    config=self.config,
                )
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Error",
                    str(e),
                )
                return
            self.parent().core = t
            t.new_round()
            TournamentAction.store(t)
        else:
            try:
                self.parent().core.config = self.config
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Error",
                    str(e),
                )
                return

        self.close()

    @staticmethod
    def show_dialog(parent=None):
        dlg = TournamentConfigDialog(parent)
        dlg.show()
        result = dlg.exec()

    @staticmethod
    def show_edit_dialog(parent=None):
        dlg = TournamentConfigDialog(parent, reset=False)
        dlg.show()
        result = dlg.exec()


class ExportStandingsDialog(QDialog):
    def __init__(self, parent=None):
        QDialog.__init__(self, parent)
        self.core: Tournament = parent.core
        self.ui = uic.loadUi("./ui/ExportDialog.ui", self)
        assert self.ui is not None

        self.restore_ui()

        self.ui.pb_browse.clicked.connect(self.select_export_path)
        self.ui.cb_format.currentIndexChanged.connect(self.update_export_format)
        self.ui.pb_add.clicked.connect(self.add_field)
        self.ui.pb_remove.clicked.connect(self.remove_field)
        self.ui.pb_export.clicked.connect(self.export)

    def update_export_format(self, idx):
        data = self.ui.cb_format.itemData(idx)
        # StandingsExport.instance().format = data
        self.core.config.standings_export.format = data

    def restore_ui(self):
        self.ui.le_export_dir.setText(self.core.config.standings_export.dir)

        for f in StandingsExport.Field:
            info = self.core.config.standings_export.info[f]
            if f in self.core.config.standings_export.fields:
                item = QListWidgetItem("{} ({})".format(info.name, info.description))
                item.setData(Qt.ItemDataRole.UserRole, f)
                self.ui.lw_fields.addItem(item)
            else:
                self.ui.cb_fields.addItem(info.name, userData=f)

        for s in StandingsExport.Format:
            self.ui.cb_format.addItem(s.name, userData=s)

        self.ui.cb_format.setCurrentIndex(
            self.ui.cb_format.findData(self.core.config.standings_export.format)
        )

    def add_field(self):
        f = self.ui.cb_fields.currentData(Qt.ItemDataRole.UserRole)
        if f is None:
            return
        info = self.core.config.standings_export.info[f]
        self.ui.cb_fields.removeItem(self.ui.cb_fields.currentIndex())
        item = QListWidgetItem("{} ({})".format(info.name, info.description))
        item.setData(Qt.ItemDataRole.UserRole, f)
        self.ui.lw_fields.addItem(item)

    def remove_field(self):
        item = self.ui.lw_fields.currentItem()
        f = item.data(Qt.ItemDataRole.UserRole)
        info = self.core.config.standings_export.info[f]
        self.ui.cb_fields.addItem(info.name, userData=f)
        self.ui.lw_fields.takeItem(self.ui.lw_fields.row(item))

    def select_export_path(self):
        file, ext = QFileDialog.getSaveFileName(
            caption="Specify standings location...",
            filter="*{}".format(
                self.core.config.standings_export.ext[
                    self.core.config.standings_export.format
                ]
            ),
            initialFilter="*{}".format(
                self.core.config.standings_export.ext[
                    self.core.config.standings_export.format
                ]
            ),
            directory=os.path.dirname(self.core.config.standings_export.dir),
        )
        if file:
            if not file.endswith(ext.replace("*", "")):
                file = ext.replace("*", "{}").format(file)
            self.ui.le_export_dir.setText(file)
            self.core.config.standings_export.dir = file

    def export(self):
        self.core.config.standings_export.format = self.ui.cb_format.currentData()
        self.core.config.standings_export.fields = [
            self.ui.lw_fields.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.ui.lw_fields.count())
        ]
        self.core.config.standings_export.dir = self.ui.le_export_dir.text()
        self.core.config = self.core.config

        try:
            self.core.export_str(
                self.core.get_standings_str(),
                self.ui.le_export_dir.text(),
                StandingsExport.Target.FILE,
            )
        except OSError as e:
            QMessageBox.warning(self, "Export failed", str(e))
            return

        self.close()

    @staticmethod
    def show_dialog(parent=None):
        dlg = ExportStandingsDialog(parent)
        dlg.show()
        result = dlg.exec()


def apply_cli_config(core, args):
    """Applies command-line config overrides to a tournament.

    Kept out of __main__ so it is importable and testable.
    """
    if not any((args.pod_sizes is not None, args.allow_bye, args.scoring is not None,
                args.rounds is not None)):
        return
    config = copy.copy(core.config)
    if args.pod_sizes is not None:
        config.pod_sizes = args.pod_sizes
    if args.allow_bye:
        config.allow_bye = True
    if args.scoring is not None:
        # -x win draw bye -> ScoringDefault's params (see scoring_params).
        win, draw, bye = args.scoring
        config.scoring_params = {**config.scoring_params,
                                 "win_points": win, "draw_points": draw,
                                 "bye_points": bye}
    if args.rounds is not None:
        config.n_rounds = args.rounds
    core.config = config


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser. Kept out of __main__ so it is testable."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-n",
        "--number_of_mock_players",
        dest="number_of_mock_players",
        type=int,
        default=0,
    )
    parser.add_argument(
        "-s",
        "--pod_sizes",
        dest="pod_sizes",
        nargs="*",
        type=int,
        default=None,
        help='Allowed od sizes by preference order (ex: "-s 4 3" will allow pods of size 4 and 3, preferring 4)',
    )
    parser.add_argument(
        "-b", "--allow_bye", dest="allow_bye", action="store_true", default=False
    )
    parser.add_argument(
        "-x",
        "--scoring",
        dest="scoring",
        nargs=3,
        type=int,
        default=None,
        help="Change the scoring system. The first argument is the number of points for a win, the second is a draw, and the third is the number of points for a bye.",
    )
    parser.add_argument(
        "--ruleset",
        dest="ruleset",
        type=str,
        default=None,
        help="Start a new tournament for this ruleset (e.g. Mtg1v1Ruleset). "
        "Ignored, and rejected together with -o, when opening a log.",
    )
    parser.add_argument(
        "-r",
        "--rounds",
        dest="rounds",
        type=int,
        default=None,
        help="Set the number of rounds for the tournament.",
    )
    parser.add_argument(
        "-o", "--open", dest="open", type=str, default=None, help="Open a log file."
    )
    parser.add_subparsers()
    return parser


def load_startup_log(*logdir: str) -> Tournament | None:
    """Loads a log at startup, exiting with a one-line error if it is unreadable.

    Args:
        logdir: Optional log path; defaults to TournamentAction.load's default.

    Returns:
        The loaded tournament, or None if the file does not exist.
    """
    try:
        return TournamentAction.load(*logdir)
    except Exception as e:
        path = logdir[0] if logdir else "logs/default.json"
        sys.exit(f"Failed to load tournament from {path}: {e}")


def show_unhandled_exception(exc_type, exc, tb) -> None:
    """`sys.excepthook` that logs and shows the error instead of aborting.

    PyQt6 calls `qFatal` (SIGABRT) when an exception escapes a slot and
    `sys.excepthook` is still the default, so the app must install this one.
    """
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    traceback.print_exception(exc_type, exc, tb)
    QMessageBox.critical(None, "Unexpected error", f"{exc_type.__name__}: {exc}")


if __name__ == "__main__":
    sys.excepthook = show_unhandled_exception
    parser = build_arg_parser()
    args, unknown = parser.parse_known_args()

    if args.open and args.ruleset:
        parser.error("argument --ruleset: not allowed with argument -o/--open")

    app = QApplication(sys.argv)
    TournamentAction.LOGF = TournamentAction.DEFAULT_LOGF

    if args.open:
        TournamentAction.LOGF = args.open
        core = load_startup_log(args.open)
        if core is None:
            core = Tournament()
            core.new_round()
    elif args.ruleset:
        # A new game, not a continuation - do not fall back to the last log.
        core = Tournament(config=TournamentConfiguration(ruleset=args.ruleset))
        core.new_round()
    elif not (core := load_startup_log()):
        core = Tournament()
        core.new_round()

    try:
        apply_cli_config(core, args)
    except ValueError as exc:
        parser.exit(2, f"Invalid CLI configuration: {exc}\n")
    if args.number_of_mock_players:
        fkr = Faker()
        core.add_player(
            [f"{i}:{fkr.name()}" for i in range(args.number_of_mock_players)]
        )

    # for i in range(7):
    #   core.make_pods()
    #   core.random_results()

    window = MainWindow(core)
    window.show()

    app.exec()
    # for p in core.get_standings():
    #    print(p.unique_opponents)
    sys.exit(app.exit())
    # app.exec_()
    # sys.exit(app.exit())

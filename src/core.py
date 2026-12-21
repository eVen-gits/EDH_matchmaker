from __future__ import annotations

import warnings
from typing import Any, Callable, List, Sequence, TypeVar, Union, cast

import argparse
import copy
import csv
import functools
import importlib
import io
import hashlib
import json
import math
import os
import random
import tempfile
import threading
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum, IntEnum
from itertools import combinations
from pathlib import Path
from uuid import UUID

import numpy as np
import requests
from tqdm import tqdm
from typing_extensions import override

from . import ENGINE_COMMIT, __version__
from .interface import (
    IGameResult,
    IHashable,
    IntegrityWarning,
    IntegrityWarningUnconfirmed,
    IPairingLogic,
    IPlayer,
    IPod,
    IRound,
    IRuleset,
    IScoringLogic,
    IStandingsExport,
    ITournament,
    ITournamentConfiguration,
)
from .param_spec import ParamSpec, load_param_spec, validate_values

_F = TypeVar("_F", bound=Callable[..., Any])

# import sys
# sys.setrecursionlimit(5000)  # Increase recursion limit


class DataExport:
    """Namespace for data export constants and enums."""

    class Format(Enum):
        """Enum for export formats."""

        PLAIN = 0
        CSV = 2
        JSON = 3

    class Target(Enum):
        """Enum for export targets."""

        CONSOLE = 0
        FILE = 1
        WEB = 2


class PodsExport(DataExport):
    """Handles the export of tournament pods."""

    @classmethod
    def auto_export(cls, func: _F) -> _F:
        """Decorator to automatically export pods after a function call.

        Args:
            func: The function to decorate.

        Returns:
            The decorated function.
        """

        @functools.wraps(func)
        def auto_pods_export_wrapper(  # pyright: ignore[reportAny]
            self: Tournament,
            *original_args,
            **original_kwargs,  # pyright: ignore[reportUnknownParameterType, reportMissingParameterType]
        ):
            try:
                tour_round = self.tour_round
            except (KeyError, ValueError):
                tour_round = None
            ret = func(self, *original_args, **original_kwargs)
            try:
                tour_round = tour_round or self.tour_round
            except (KeyError, ValueError):
                tour_round = None
            if self.config.auto_export:
                logf = TournamentAction.log_path(self)
                if logf and tour_round:
                    # Export pods to a file named {tournament_name}_round_{round_number}.txt
                    # And also export it into {log_directory}/pods.txt
                    context = TournamentContext(
                        self, tour_round, self.get_standings(tour_round)
                    )
                    export_str: str = "\n\n".join(
                        [pod.__repr__(context=context) for pod in tour_round.pods]
                    )
                    game_lost: list[Player] = [
                        x
                        for x in tour_round.active_players
                        if x.result == Player.EResult.LOSS
                    ]
                    byes = [
                        x
                        for x in tour_round.unassigned
                        if x.location == Player.ELocation.UNASSIGNED
                        and x.result == Player.EResult.BYE
                    ]
                    if len(game_lost) + len(byes) > 0:
                        max_len = max([len(p.display_name) for p in game_lost + byes])
                        if self.config.allow_bye and byes:
                            export_str += "\n\nByes:\n" + "\n".join(
                                [
                                    "\t{} | pts: {}".format(
                                        p.display_name.ljust(max_len),
                                        p.rating(tour_round) or "0",
                                    )
                                    for p in tour_round.unassigned
                                    if p.result == Player.EResult.BYE
                                ]
                            )
                        if game_lost:
                            export_str += "\n\nGame losses:\n" + "\n".join(
                                [
                                    "\t{} | pts: {}".format(
                                        p.display_name.ljust(max_len), p.rating(tour_round)
                                    )
                                    for p in game_lost
                                ]
                            )

                    path = os.path.join(  # pyright: ignore[reportUnknownVariableType]
                        os.path.dirname(logf),  # pyright: ignore[reportCallIssue, reportUnknownArgumentType, reportArgumentType]
                        os.path.basename(logf).replace(".json", ""),  # pyright: ignore[reportUnknownArgumentType, reportCallIssue, reportArgumentType]
                        os.path.basename(logf).replace(  # pyright: ignore[reportCallIssue, reportUnknownArgumentType, reportArgumentType]
                            ".json", "_R{}.txt".format(tour_round.seq)
                        ),
                    )
                    if not os.path.exists(os.path.dirname(path)):  # pyright: ignore[reportUnknownArgumentType]
                        os.makedirs(os.path.dirname(path))  # pyright: ignore[reportUnknownArgumentType]

                    self.export_str(export_str, path, DataExport.Target.FILE)
                    if os.getenv("EXPORT_ONLINE_API_URL") and os.getenv(
                        "EXPORT_ONLINE_API_KEY"
                    ):
                        self.export_str(export_str, None, DataExport.Target.WEB)

                    path = os.path.join(os.path.dirname(logf), "pods.txt")  # pyright: ignore[reportCallIssue, reportUnknownArgumentType, reportArgumentType]
                    self.export_str(export_str, path, DataExport.Target.FILE)

            return ret

        return cast(_F, auto_pods_export_wrapper)


class TournamentContext:
    """Context object holding tournament state for export operations."""

    def __init__(self, tour: Tournament, tour_round: Round, standings: list[Player]):
        """Initializes the TournamentContext.

        Args:
            tour: The tournament instance.
            tour_round: The specific round of the tournament.
            standings: The list of players in the current standings.
        """
        self.tour = tour
        self.tour_round = tour_round
        self.standings = standings

    @functools.cached_property
    def name_width(self) -> int:
        """Width of the longest display name among the active players.

        Cached: Player.__repr__ aligns every row to it, and each display_name
        call scans the field, so computing it per row is O(P^3) per list.
        """
        assert self.tour.tour_round is not None
        return max(len(p.display_name) for p in self.tour.tour_round.active_players)


class StandingsExport(DataExport, IStandingsExport):
    class Field(Enum):
        STANDING = 0  # Standing
        ID = 1  # Player ID
        NAME = 2  # Player name
        RECORD = 3  # Record
        RATING = 4  # Number of points
        WINS = 5  # Number of wins
        OPP_BEATEN = 6  # Number of opponents beaten
        OPP_POINTRATE = 7  # Opponents' win percentage
        UNIQUE = 8  # Number of unique opponents
        POINTRATE = 9  # Winrate
        GAMES = 10  # Number of games played
        SEAT_HISTORY = 11  # Seat record
        AVG_SEAT = 12  # Average seat

    class Formatting:
        def __init__(
            self,
            label: str,
            format: str,
            denom: int | None,
            description: str,
            getter: Callable[..., Any],  # pyright: ignore[reportExplicitAny]
        ):  # Dict of arg names to expected types
            self.name: str = label
            self.format: str = format
            self.denom: int | None = denom
            self.description: str = description
            self.getter: Callable[[Player, TournamentContext], Any] = getter  # pyright: ignore[reportExplicitAny]

        def get(self, player: Player, context: TournamentContext) -> Any:  # pyright: ignore[reportExplicitAny, reportAny]
            # Call the static method through the class
            return self.getter.__func__(player, context)  # pyright: ignore[reportFunctionMemberAccess, reportAny]

    @staticmethod
    def _get_standing(player: Player, context: TournamentContext) -> int:
        return player.standing(context.tour_round, context.standings)

    @staticmethod
    def _get_id(player: Player, context: TournamentContext) -> str:
        return player.uid.hex

    @staticmethod
    def _get_name(player: Player, context: TournamentContext) -> str:
        return player.display_name

    @staticmethod
    def _get_opp_winrate(player: Player, context: TournamentContext) -> float:
        return player.opponent_pointrate(context.tour_round)

    @staticmethod
    def _get_rating(player: Player, context: TournamentContext) -> float:
        return player.rating(context.tour_round)

    @staticmethod
    def _get_wins(player: Player, context: TournamentContext) -> int:
        return player.wins(context.tour_round)

    @staticmethod
    def _get_winrate(player: Player, context: TournamentContext) -> float:
        return player.pointrate(context.tour_round)

    @staticmethod
    def _get_unique_opponents(player: Player, context: TournamentContext) -> int:
        return len(player.games(context.tour_round))

    @staticmethod
    def _get_games(player: Player, context: TournamentContext) -> int:
        return len(player.games(context.tour_round))

    @staticmethod
    def _get_opponents_beaten(player: Player, context: TournamentContext) -> int:
        return len(player.players_beaten(context.tour_round))

    @staticmethod
    def _get_seat_history(player: Player, context: TournamentContext) -> str:
        return player.seat_history(context.tour_round)

    @staticmethod
    def _get_avg_seat(player: Player, context: TournamentContext) -> float:
        # Middle seats need Commander's global_wr_seats; games without it
        # (Catan) have no seat average.
        config = context.tour.config
        if config.max_pod_size > 2 and not hasattr(config, "global_wr_seats"):
            return 0
        return player.average_seat(context.tour.rounds)

    @staticmethod
    def _get_record(player: Player, context: TournamentContext) -> str:
        return Player.fmt_record(player.record(context.tour_round))

    info: dict[Field, Formatting] = {
        Field.STANDING: Formatting(
            label="#",
            format="{:d}",
            denom=None,
            description="Player's standing in the tournament.",
            getter=_get_standing,
        ),
        Field.ID: Formatting(
            label="ID",
            format="{:s}",
            denom=None,
            description="Player ID",
            getter=_get_id,
        ),
        Field.NAME: Formatting(
            label="name",
            format="{:s}",
            denom=None,
            description="Player name",
            getter=_get_name,
        ),
        Field.OPP_POINTRATE: Formatting(
            label="opp. win %",
            format="{:.2f}%",
            denom=100,
            description="Opponents' point rate",
            getter=_get_opp_winrate,
        ),
        Field.RATING: Formatting(
            label="pts",
            # "{:g}" not "{:d}": rating is an int under ScoringDefault
            # but a float under ScoringHareruya (wager math), and "{:d}"
            # raises ValueError on a float. "{:g}" formats both cleanly,
            # with no trailing ".0" on whole numbers.
            format="{:g}",
            denom=None,
            description="Player rating",
            getter=_get_rating,
        ),
        Field.WINS: Formatting(
            label="# wins",
            format="{:d}",
            denom=None,
            description="Number of games won",
            getter=_get_wins,
        ),
        Field.POINTRATE: Formatting(
            label="win %",
            format="{:.2f}%",
            denom=100,
            description="Player's point rate",
            getter=_get_winrate,
        ),
        Field.UNIQUE: Formatting(
            label="uniq. opp.",
            format="{:d}",
            denom=None,
            description="Number of unique opponents",
            getter=_get_unique_opponents,
        ),
        Field.GAMES: Formatting(
            label="# games",
            format="{:d}",
            denom=None,
            description="Number of games played",
            getter=_get_games,
        ),
        Field.OPP_BEATEN: Formatting(
            label="# opp. beat",
            format="{:d}",
            denom=None,
            description="Number of opponents beaten",
            getter=_get_opponents_beaten,
        ),
        Field.SEAT_HISTORY: Formatting(
            label="seat record",
            format="{:s}",
            denom=None,
            description="Seat record",
            getter=_get_seat_history,
        ),
        Field.AVG_SEAT: Formatting(
            label="avg. seat",
            format="{:03.2f}%",
            denom=100,
            description="Average seat",
            getter=_get_avg_seat,
        ),
        Field.RECORD: Formatting(
            label="record",
            format="{:s}",
            denom=None,
            description="Player's record",
            getter=_get_record,
        ),
    }

    ext = {
        DataExport.Format.PLAIN: ".txt",
        DataExport.Format.CSV: ".csv",
        DataExport.Format.JSON: ".json",
    }

    DEFAULT_FIELDS = [
        Field.STANDING,
        Field.NAME,
        Field.RATING,
        Field.RECORD,
        Field.OPP_POINTRATE,
        Field.OPP_BEATEN,
        Field.SEAT_HISTORY,
        Field.AVG_SEAT,
    ]

    def __init__(
        self,
        fields=None,
        format: DataExport.Format = DataExport.Format.PLAIN,
        dir: Union[str, None] = None,
    ):
        if fields is None:
            self.fields = self.DEFAULT_FIELDS
        else:
            self.fields = fields
        self.format = format
        if dir is None:
            self.dir = "./logs/standings" + self.ext[self.format]
        else:
            self.dir = dir

    @classmethod
    def auto_export(cls, func: _F) -> _F:
        @functools.wraps(func)
        def auto_standings_export_wrapper(
            self: Tournament, *original_args, **original_kwargs
        ):
            ret = func(self, *original_args, **original_kwargs)
            if self.config.auto_export:
                try:
                    self.export_str(
                        self.get_standings_str(),
                        self.config.standings_export.dir,
                        DataExport.Target.FILE,
                    )
                except (KeyError, ValueError, AttributeError):
                    pass
                except OSError as e:
                    # A bad export path must not break every later action.
                    Log.log(f"Standings auto-export failed: {e}")
            return ret

        return cast(_F, auto_standings_export_wrapper)

    def serialize(self):
        """Serializes the export configuration.

        Returns:
            A dictionary containing the serialized configuration.
        """
        return {
            "fields": [f.value for f in self.fields],
            "format": self.format.value,
            "dir": self.dir,
        }

    @classmethod
    def inflate(cls, data: dict):
        """Creates a StandingsExport instance from a dictionary.

        Args:
            data: The dictionary containing the configuration.

        Returns:
            A new StandingsExport instance.
        """
        return cls(
            [StandingsExport.Field(f) for f in data["fields"]],
            StandingsExport.Format(data["format"]),
            data["dir"],
        )


class SortMethod(Enum):
    """Enum for sorting methods."""

    ID = 0
    NAME = 1
    RANK = 2


class SortOrder(Enum):
    """Enum for sorting order."""

    ASCENDING = 0
    DESCENDING = 1


class Log:
    """Handles logging messages with different severity levels."""

    class Level(Enum):
        NONE = 0
        INFO = 1
        WARNING = 2
        ERROR = 3

    class LogEntry:
        """Represents a single log entry."""

        def __init__(self, msg, level):
            """Initializes a LogEntry.

            Args:
                msg: The log message.
                level: The severity level of the log.
            """
            self.msg = msg
            self.level = level

        def short(self):
            if self.level == Log.Level.NONE:
                return ""
            if self.level == Log.Level.INFO:
                return "I"
            if self.level == Log.Level.WARNING:
                return "W"
            if self.level == Log.Level.ERROR:
                return "E"

        @override
        def __repr__(self):
            return "{}> {}".format(self.short(), self.msg)

    output = []

    PRINT = False
    DISABLE = False

    @classmethod
    def log(cls, str_log, level=Level.NONE):
        """Logs a message with a specified level.

        Args:
            str_log: The message to log.
            level: The severity level (default: Level.NONE).
        """
        if cls.DISABLE:
            return
        entry = Log.LogEntry(str_log, level)
        cls.output.append(entry)
        if cls.PRINT:
            print(entry)

    @classmethod
    def print(cls):
        """Prints all log entries to the console."""
        for entry in cls.output:
            print(entry)

    @classmethod
    def export(cls, fpath):
        """Exports the log to a file.

        Args:
            fpath: The file path to export to.
        """
        try:
            from pathlib import Path

            Path(fpath).parent.mkdir(parents=True, exist_ok=True)
            with open(fpath, "w") as f:
                f.writelines([str(s) + "\n" for s in cls.output])
        except Exception as e:
            cls.log(str(e), level=cls.Level.ERROR)


class TournamentAction:
    """Serializable action that will be stored in tournament log and can be restored"""

    # None: each tournament logs to its own file (Tournament.log_path, else
    # LOG_DIR/tournament_<uid>.json). A str: every tournament logs to that
    # path (the GUI's single log). False: no log at all, for wrappers that
    # keep state elsewhere.
    LOGF: bool | str | None = None
    DEFAULT_LOGF = "logs/default.json"
    LOG_DIR = "logs"
    _LOCK = threading.Lock()

    @classmethod
    def action(cls, func: _F) -> _F:
        """Decorator to mark a function as a tournament action.

        Args:
            func: The function to decorate.

        Returns:
            The decorated function.
        """

        @StandingsExport.auto_export
        @PodsExport.auto_export
        @functools.wraps(func)
        def wrapper(self: Tournament, *original_args, **original_kwargs):
            # before = self.serialize()
            ret = func(self, *original_args, **original_kwargs)
            cls.store(self)
            return ret

        return cast(_F, wrapper)

    @classmethod
    def log_path(cls, tournament: Tournament) -> str | None:
        """Returns the tournament's log file path, or None when logging is off.

        Args:
            tournament: The tournament whose log path to resolve.
        """
        if cls.LOGF is False:
            return None
        if tournament.log_path:
            return tournament.log_path
        if isinstance(cls.LOGF, str):
            return cls.LOGF
        return os.path.join(cls.LOG_DIR, f"tournament_{tournament.uid.hex}.json")

    @classmethod
    def store(cls, tournament: Tournament):
        """Stores the tournament state to its log file.

        Args:
            tournament: The tournament instance to store.
        """
        logf = cls.log_path(tournament)
        if not logf:
            return
        logdir = os.path.dirname(logf)
        if logdir:
            os.makedirs(logdir, exist_ok=True)
        # Write to a unique temp file and rename over the target so a crash
        # mid-write never leaves a truncated log, and concurrent stores never
        # share a temp file.
        with cls._LOCK:
            data = tournament.serialize()
            fd, tmp_path = tempfile.mkstemp(dir=logdir or ".", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(data, f, indent=4)
                os.replace(tmp_path, logf)
            except BaseException:
                os.unlink(tmp_path)
                raise

    @classmethod
    def load(cls, logdir="logs/default.json") -> Tournament | None:
        """Loads the tournament state from a log file.

        Args:
            logdir: The path to the log file (default: 'logs/default.json').

        Returns:
            The loaded tournament instance, or None if the file does not exist.

        Raises:
            Exception: If the file cannot be parsed or inflated.
        """
        if os.path.exists(logdir):
            with open(logdir, "r") as f:
                tour_json = json.load(f)
            tour = Tournament.inflate(tour_json)
            tour.log_path = logdir
            return tour
        return None

    @override
    def __repr__(self, *nargs, **kwargs):
        ret_str = ("{}{}{}").format(
            self.func_name,
            "" if not nargs else ", ".join([str(arg) for arg in nargs]),
            "" if not kwargs else ", ".join(["{}={}" for _, _ in kwargs.items()]),
        )
        return ret_str


class TournamentConfiguration(ITournamentConfiguration):
    class TopCut(IntEnum):
        NONE = 0
        TOP_2 = 2
        TOP_4 = 4
        TOP_7 = 7
        TOP_8 = 8
        TOP_10 = 10
        TOP_13 = 13
        TOP_16 = 16
        TOP_40 = 40

    # The shared fields' spec, from TournamentConfiguration.params.yaml
    # (set below the class) - the source of their constant defaults.
    PARAM_SPEC: dict[str, ParamSpec] = {}
    # A game's own config fields, from its CONFIG_CLASS's sidecar (e.g.
    # CommanderConfiguration.params.yaml's global_wr_seats), and their
    # defaults. Persisted flat alongside the base fields.
    GAME_PARAM_SPEC: dict[str, ParamSpec] = {}
    GAME_FIELDS: dict[str, Any] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.GAME_PARAM_SPEC = load_param_spec(cls, inherit=False)
        cls.GAME_FIELDS = {n: s.default for n, s in cls.GAME_PARAM_SPEC.items()}

    def __new__(cls, **kwargs):
        # TournamentConfiguration(...) builds the ruleset's CONFIG_CLASS, so
        # callers never pick the game's subclass themselves.
        target: type = cls
        if cls is TournamentConfiguration:
            ruleset = Tournament.get_ruleset(
                kwargs.get("ruleset", cls.PARAM_SPEC["ruleset"].default)
            )
            target = ruleset.CONFIG_CLASS or cls
        return super().__new__(target)

    def __init__(self, **kwargs):
        """Initializes the TournamentConfiguration.

        Args:
            **kwargs: Arbitrary keyword arguments using the configuration.
        """
        # Class name of the IRuleset that owns this tournament's game rules
        # (src/logic/<game>/rules.py) - see IRuleset. Resolved first: it
        # also supplies the defaults of pod_sizes, scoring_logic and
        # standings_export.fields below when the caller does not pass them.
        default = {n: s.default for n, s in self.PARAM_SPEC.items()}
        self.ruleset: str = kwargs.get("ruleset", default["ruleset"])
        ruleset_cls = Tournament.get_ruleset(self.ruleset)

        self.pod_sizes: Sequence[int] = kwargs.get(
            "pod_sizes", list(ruleset_cls.DEFAULT_POD_SIZES)
        )
        self.allow_bye: bool = kwargs.get(
            "allow_bye", ruleset_cls.DEFAULT_ALLOW_BYE
        )
        self.n_rounds: int = kwargs.get("n_rounds", default["n_rounds"])
        # Parse int or enum for TopCut
        tc_val: TournamentConfiguration.TopCut | int = kwargs.get(
            "top_cut", default["top_cut"]
        )
        if isinstance(tc_val, TournamentConfiguration.TopCut):
            self.top_cut: TournamentConfiguration.TopCut = tc_val
        else:
            # If it's already an int, map to Enum
            try:
                self.top_cut = TournamentConfiguration.TopCut(tc_val)
            except Exception:
                self.top_cut = TournamentConfiguration.TopCut.NONE
        self.max_byes: int = kwargs.get("max_byes", default["max_byes"])
        self.auto_export: bool = kwargs.get("auto_export", default["auto_export"])
        self.standings_export: IStandingsExport = kwargs.get(
            "standings_export",
            StandingsExport(
                fields=[
                    StandingsExport.Field[f]
                    for f in ruleset_cls.DEFAULT_STANDINGS_FIELDS
                ]
            ),
        )
        for key, default in self.GAME_FIELDS.items():
            setattr(self, key, kwargs.get(key, copy.deepcopy(default)))
        # Scoring logic selection - see src/logic/commander/scoring.py.
        # scoring_params is opaque here: field names and defaults belong to
        # whichever IScoringLogic class scoring_logic names (its
        # DEFAULT_PARAMS), not to TournamentConfiguration - see
        # IScoringLogic.params()/._param().
        self.scoring_logic: str = kwargs.get(
            "scoring_logic", ruleset_cls.DEFAULT_SCORING_LOGIC
        )
        self.scoring_params: dict[str, Any] = dict(kwargs.get("scoring_params", {}))
        # Per Swiss round, the pairing configuration: one dict per round,
        # {"logic": <name or None>, "params": {<param>: value}, "ruleset_params":
        # {<param>: value}}. logic None (or a missing/short list) falls back to
        # the adaptive default in Tournament.__compute_stage_and_logic.
        # Top-cut rounds ignore this. params/ruleset_params are opaque here -
        # field names and defaults belong to each pairing class / the
        # ruleset (their DEFAULT_PARAMS), see CommonPairing.params() /
        # IRuleset.params().
        self.pairing_rounds: list[dict[str, Any]] = self._build_pairing_rounds(kwargs)
        # Deprecated (read, never written): old logs used a snake_pods flag
        # to choose round 2's Swiss pairing. Round 2 is always PairingSnake
        # now (CommanderRuleset.swiss_pairing_logic), so an old file with
        # snake_pods: false must pin round 2 to PairingDefault explicitly to
        # keep its saved behavior.
        if kwargs.get("snake_pods") is False:
            while len(self.pairing_rounds) < 2:
                self.pairing_rounds.append(
                    {"logic": None, "params": {}, "ruleset_params": {}}
                )
            if self.pairing_rounds[1]["logic"] is None:
                self.pairing_rounds[1]["logic"] = "PairingDefault"
        # Ruleset param overrides per playoff stage: {stage_value:
        # {"ruleset_params": {...}}}. Stages not in the current playoff plan
        # are ignored. See ruleset_overrides.
        self.playoff_rounds: dict[int, dict[str, Any]] = {
            int(k): dict(v) for k, v in kwargs.get("playoff_rounds", {}).items()
        }

    @staticmethod
    def _build_pairing_rounds(kwargs: dict) -> list[dict[str, Any]]:
        """Builds pairing_rounds from kwargs.

        Accepts the consolidated "pairing_rounds" list, or the separate
        "pairing_logics"/"pairing_params" lists (a convenience for callers and
        tests), zipping them by round index.
        """
        rounds = kwargs.get("pairing_rounds")
        if rounds is not None:
            return [
                {
                    "logic": r.get("logic"),
                    "params": dict(r.get("params", {})),
                    "ruleset_params": dict(r.get("ruleset_params", {})),
                }
                for r in rounds
            ]
        logics = list(kwargs.get("pairing_logics", []))
        params = list(kwargs.get("pairing_params", []))
        return [
            {
                "logic": logics[i] if i < len(logics) else None,
                "params": dict(params[i]) if i < len(params) else {},
                "ruleset_params": {},
            }
            for i in range(max(len(logics), len(params)))
        ]

    def ruleset_overrides(self, tour_round: IRound) -> Mapping[str, Any]:
        """This round's ruleset param overrides (see IRuleset.params())."""
        if tour_round.stage == Round.Stage.SWISS:
            seq = tour_round.seq
            rounds = self.pairing_rounds
            return rounds[seq].get("ruleset_params", {}) if seq < len(rounds) else {}
        return self.playoff_rounds.get(tour_round.stage.value, {}).get(
            "ruleset_params", {}
        )

    @property
    def pairing_logics(self) -> list[str | None]:
        """The pairing-logic name per round (None where adaptive)."""
        return [r.get("logic") for r in self.pairing_rounds]

    @property
    def pairing_params(self) -> list[dict[str, Any]]:
        """The pairing params per round, aligned with pairing_logics."""
        return [r.get("params", {}) for r in self.pairing_rounds]

    @property
    @override
    def min_pod_size(self):
        """Returns the minimum pod size.

        Returns:
            The minimum pod size.
        """
        return min(self.pod_sizes)

    @property
    @override
    def max_pod_size(self):
        """Returns the maximum pod size.

        Returns:
            The maximum pod size.
        """
        return max(self.pod_sizes)

    @override
    def __repr__(self):
        return "Tour. cfg:" + "|".join(
            ["{}:{}".format(key, val) for key, val in self.__dict__.items()]
        )

    def serialize(self):
        return {
            "pod_sizes": self.pod_sizes,
            "allow_bye": self.allow_bye,
            "n_rounds": self.n_rounds,
            "max_byes": self.max_byes,
            "auto_export": self.auto_export,
            "standings_export": self.standings_export.serialize(),
            **{key: getattr(self, key) for key in self.GAME_FIELDS},
            "top_cut": self.top_cut.value,
            "scoring_logic": self.scoring_logic,
            "scoring_params": self.scoring_params,
            "pairing_rounds": self.pairing_rounds,
            "ruleset": self.ruleset,
            "playoff_rounds": {str(k): v for k, v in self.playoff_rounds.items()},
        }

    @classmethod
    def inflate(cls, data: dict):
        scoring_params = data.get("scoring_params")
        if scoring_params is None:
            # Pre-1.1 logs stored these fields flat on config instead of
            # nested under scoring_params - recover whichever are present.
            legacy_keys = (
                "win_points",
                "bye_points",
                "draw_points",
                "wager_percent",
                "wagering_starting_points",
                "draw_redistribution_fraction",
                "draw_distribution_shape",
                "redistribute_discarded_draw_points",
                "draw_discard_pod_fraction",
            )
            scoring_params = {k: data[k] for k in legacy_keys if k in data}
        # The raw data goes in underneath so the ruleset's config subclass
        # reads its own GAME_FIELDS (e.g. global_wr_seats) as saved;
        # __init__ ignores any key it does not know.
        return cls(**{**data, **dict(
            pod_sizes=data["pod_sizes"],
            allow_bye=data["allow_bye"],
            # Deprecated (read, never written): see the snake_pods migration
            # in __init__. Optional because the property no longer exists.
            snake_pods=data.get("snake_pods"),
            n_rounds=data["n_rounds"],
            max_byes=data["max_byes"],
            auto_export=data["auto_export"],
            standings_export=StandingsExport.inflate(data["standings_export"]),
            top_cut=TournamentConfiguration.TopCut(data["top_cut"]),
            # Additive field - absent in files written before this
            # version, so read with a default for backward compatibility.
            scoring_logic=data.get("scoring_logic", "ScoringDefault"),
            scoring_params=scoring_params,
            # Additive - absent in older logs, defaults to empty. Prefer the
            # consolidated "pairing_rounds"; else zip the never-released separate
            # "pairing_logics"/"pairing_params" lists (params may be a stale {}).
            **cls._inflate_pairing(data),
            # Additive fields - absent in files written before this version.
            ruleset=data.get("ruleset", "CommanderRuleset"),
            playoff_rounds={
                int(k): v for k, v in data.get("playoff_rounds", {}).items()
            },
        )})

    @staticmethod
    def _inflate_pairing(data: dict) -> dict:
        """Reads pairing config, accepting the current and interim formats."""
        if "pairing_rounds" in data:
            return {"pairing_rounds": data["pairing_rounds"]}
        params = data.get("pairing_params", [])
        if not isinstance(params, list):  # interim empty {} form
            params = []
        return {
            "pairing_logics": data.get("pairing_logics", []),
            "pairing_params": params,
        }


TournamentConfiguration.PARAM_SPEC = load_param_spec(TournamentConfiguration)


REPAIR_MODES = ("swap", "rank", "pods", "open")


@dataclass(frozen=True)
class RepairPlan:
    """A repair of the live round's pairings, proposed or applied.

    Attributes:
        mode: The repair mode that made this plan (one of REPAIR_MODES).
        moves: One (player, from_table, to_table) entry for each player
            whose table changes; a table of None is a bye.
        tables: The table numbers whose players change, ascending.
    """

    mode: str
    moves: tuple[tuple[Player, int | None, int | None], ...]
    tables: tuple[int, ...]


class Tournament(ITournament):
    """
    Represents a tournament, managing players, rounds, and pairings.

    Attributes:
        CACHE (dict[UUID, Tournament]): Global cache of tournament instances.
        _pairing_logic_cache (dict[str, type[IPairingLogic]]): Cache of discovered pairing logic implementations.
    """

    # CONFIGURATION
    # Logic: Points is primary sorting key,
    # then opponent pointrate, - CHANGE - moved this upwards and added dummy opponents with 33% pointrate
    # then number of opponents beaten,
    # then ID - this last one is to ensure deterministic sorting in case of equal values (start of tournament for example)
    CACHE: dict[UUID, IHashable] = {}

    _pairing_logic_cache: dict[str, type[IPairingLogic]] = {}
    _scoring_logic_cache: dict[str, type[IScoringLogic]] = {}
    _ruleset_cache: dict[str, IRuleset] = {}

    # Version of the tournament-log JSON format written by TournamentAction.store.
    # Bump this, and add the new version to KNOWN_FORMAT_VERSIONS, whenever a
    # change to serialize()/inflate() is not backward compatible.
    LOG_FORMAT_VERSION = "1.4"
    # Every format_version this implementation can read without warning - a
    # reader must not assume a default for a missing config field beyond
    # what inflate() already handles, but a known older version is not
    # itself cause for a warning (only a version outside this set is).
    KNOWN_FORMAT_VERSIONS = frozenset({"1.0", "1.1", "1.2", "1.3", "1.4"})

    @classmethod
    def _discover_logic(
        cls, filename: str, base: type, cache: dict[str, Any]
    ) -> None:
        """Populates cache from every src/logic/<game>/<filename> module.

        Each game directory under src/logic/ may ship a matching.py (pairing
        logic) and/or a scoring.py (scoring logic); every class in it that
        implements `base` and sets IS_COMPLETE = True is instantiated and
        cached by class name.
        """
        base_dir = Path(__file__).parent.parent
        logic_dir = base_dir / "src" / "logic"
        for game_dir in sorted(p for p in logic_dir.iterdir() if p.is_dir()):
            if not (game_dir / filename).is_file():
                continue
            module_name = f"src.logic.{game_dir.name}.{filename[:-len('.py')]}"
            try:
                module = importlib.import_module(module_name)
                for name, obj in module.__dict__.items():
                    if (
                        isinstance(obj, type)
                        and issubclass(obj, base)
                        and obj is not base
                        and obj.IS_COMPLETE
                    ):
                        if obj.__name__ in cache:
                            raise ValueError(f"{obj.__name__} already exists")
                        cache[obj.__name__] = obj(name=f"{obj.__name__}")
            except Exception as e:
                Log.log(
                    f"Failed to import logic module {module_name}: {e}",
                    level=Log.Level.WARNING,
                )

    @classmethod
    def discover_pairing_logic(cls) -> None:
        """Discover and cache all pairing logic implementations from src/logic/*/matching.py."""
        if cls._pairing_logic_cache:
            return
        found: dict[str, Any] = {}
        cls._discover_logic("matching.py", IPairingLogic, found)
        # One assignment: another thread sees either no cache or a full one.
        cls._pairing_logic_cache = found

    @classmethod
    def get_pairing_logic(cls, logic_name: str) -> IPairingLogic:
        """Get a pairing logic instance by name.

        Args:
            logic_name: The name of the pairing logic.

        Returns:
            The pairing logic class.
        """
        cls.discover_pairing_logic()

        if logic_name in cls._pairing_logic_cache:
            return cls._pairing_logic_cache[logic_name]
        for logic in cls._pairing_logic_cache.values():
            if logic_name in logic.ALIASES:
                return logic
        raise ValueError(f"Unknown pairing logic: {logic_name}")

    @classmethod
    def selectable_pairing_logics(
        cls, pod_sizes: Sequence[int] | None = None, ruleset: str | None = None
    ) -> list[str]:
        """Names of pairing logics a user may pick for a Swiss round.

        Excludes top-cut pairings (SELECTABLE == False), which are chosen
        automatically by stage. When pod_sizes is given, also excludes any
        logic that does not support all of those sizes (see
        IPairingLogic.supports_pod_sizes). A logic that names its rulesets
        (IPairingLogic.RULESETS) is offered only under one of them, so
        never when ruleset is None.
        """
        cls.discover_pairing_logic()
        return sorted(
            name
            for name, obj in cls._pairing_logic_cache.items()
            if obj.SELECTABLE
            and (pod_sizes is None or obj.supports_pod_sizes(pod_sizes))
            and (obj.RULESETS is None or ruleset in obj.RULESETS)
        )

    @classmethod
    def discover_scoring_logic(cls) -> None:
        """Discover and cache all scoring logic implementations from src/logic/*/scoring.py."""
        if cls._scoring_logic_cache:
            return
        found: dict[str, Any] = {}
        cls._discover_logic("scoring.py", IScoringLogic, found)
        # One assignment: another thread sees either no cache or a full one.
        cls._scoring_logic_cache = found

    @classmethod
    def get_scoring_logic(cls, logic_name: str) -> IScoringLogic:
        """Get a scoring logic instance by name.

        Args:
            logic_name: The name of the scoring logic.

        Returns:
            The scoring logic instance.
        """
        cls.discover_scoring_logic()

        if logic_name not in cls._scoring_logic_cache:
            raise ValueError(f"Unknown scoring logic: {logic_name}")

        return cls._scoring_logic_cache[logic_name]

    @classmethod
    def scoring_logic_names(cls) -> list[str]:
        """Names of every discovered scoring logic."""
        cls.discover_scoring_logic()
        return sorted(cls._scoring_logic_cache)

    @classmethod
    def selectable_scoring_logics(
        cls, pod_sizes: Sequence[int] | None = None, ruleset: str | None = None
    ) -> list[str]:
        """Names of scoring logics a user may pick for this tournament.

        When pod_sizes is given, excludes any logic that does not support
        all of those sizes (see IScoringLogic.supports_pod_sizes), and a
        logic that names its rulesets (IScoringLogic.RULESETS) is offered
        only under one of them - the same filters selectable_pairing_logics
        applies to pairing logic.
        """
        cls.discover_scoring_logic()
        return sorted(
            name
            for name, obj in cls._scoring_logic_cache.items()
            if (pod_sizes is None or obj.supports_pod_sizes(pod_sizes))
            and (obj.RULESETS is None or ruleset in obj.RULESETS)
        )

    @classmethod
    def discover_ruleset(cls) -> None:
        """Discover and cache all ruleset implementations from src/logic/*/rules.py."""
        if cls._ruleset_cache:
            return
        found: dict[str, Any] = {}
        cls._discover_logic("rules.py", IRuleset, found)
        # One assignment: another thread sees either no cache or a full one.
        cls._ruleset_cache = found

    @classmethod
    def get_ruleset(cls, name: str) -> IRuleset:
        """Get a ruleset instance by name.

        Args:
            name: The name of the ruleset class.

        Returns:
            The ruleset instance.

        Raises:
            ValueError: If no ruleset by that name is discoverable.
        """
        cls.discover_ruleset()

        if name not in cls._ruleset_cache:
            raise ValueError(f"Unknown ruleset: {name}")

        return cls._ruleset_cache[name]

    @classmethod
    def ruleset_names(cls) -> list[str]:
        """Names of every discovered ruleset."""
        cls.discover_ruleset()
        return sorted(cls._ruleset_cache)

    @property
    def ruleset(self) -> IRuleset:
        return self.get_ruleset(self.config.ruleset)

    def __init__(
        self,
        config: TournamentConfiguration | None = None,
        uid: UUID | None = None,
    ):  # type: ignore
        """Initializes a new Tournament instance.

        Args:
            config: The configuration object for the tournament. If None, a default configuration is used.
            uid: The unique identifier for the tournament. If None, a new UUID is generated.
        """
        if config is None:
            config = TournamentConfiguration()
        self.__config = config

        self.PLAYER_CACHE: dict[UUID, Player] = {}
        self.POD_CACHE: dict[UUID, Pod] = {}
        self.ROUND_CACHE: dict[UUID, Round] = {}

        self._rounds: list[UUID] = list()
        self._players: set[UUID] = set()
        # self._dropped: list[UUID] = list()
        # self._disabled: list[UUID] = list()  # Players disabled from top cut (but still in tournament)
        self._round: UUID | None = None
        self.created_at: datetime = datetime.now(timezone.utc)
        # Per-tournament log file override; see TournamentAction.log_path.
        self.log_path: str | None = None

        # Validates ruleset/pod_sizes/top_cut/ruleset_params on construction
        # (including inflate(), which constructs via this __init__ before
        # attaching players/rounds) - self.config is this same config
        # object, so the "ruleset changed after results exist" rule never
        # fires here, only via the config setter.
        self.__validate_config(config)
        super().__init__(uid=uid)

        # Direct setting - don't want to overwrite old log file
        # self.new_round()

    # TOURNAMENT ACTIONS
    # IMPORTANT: No nested tournament actions

    @classmethod
    def get(cls, uid: UUID) -> Tournament:
        """Retrieves a tournament by its UUID.

        Args:
            uid: The tournament UUID.

        Returns:
            The tournament instance.
        """
        return cls.CACHE[uid]

    @property
    def players(self) -> set[Player]:
        return {Player.get(self, x) for x in self._players}

    @property
    def tour_round(self) -> Round | None:
        if self._round is None:
            return None
        return Round.get(self, self._round)

    @tour_round.setter
    def tour_round(self, tour_round: Round):
        """Sets the current tournament round.

        Args:
            tour_round: The new round.
        """
        self._round = tour_round.uid if tour_round else None

    @property
    def last_round(self) -> Round | None:
        """
        Returns the last round of the tournament.

        Returns:
            Round|None:
                - The last round if it has been played.
                - None if no rounds have been played.
        """
        return self.rounds[-1] if self.rounds else None

    def previous_round(self, tour_round: Round | None = None) -> Round | None:
        """
        Returns the previous round of the tournament.

        Args:
            tour_round: The current round.

        Returns:
            Round|None:
                - The previous round if it exists.
                - None if the current round is the first round.
        """
        if tour_round is None:
            tour_round = self.tour_round
        return (
            self.rounds[self.rounds.index(tour_round) - 1]
            if self.rounds.index(tour_round) > 0
            else None
        )

    @property
    def final_swiss_round(self) -> Round | None:
        """
        Returns the final Swiss round of the tournament.

        Returns:
            Round|None:
                - The final Swiss round if it has been played.
                - None if the final round has not been played yet.
        """
        if len(self.rounds) >= self.config.n_rounds:
            last_round = self.rounds[self.config.n_rounds - 1]
            if last_round.stage != Round.Stage.SWISS:
                raise ValueError("Last round is not a Swiss round.")
            return last_round
        return None

    @property
    def pods(self) -> list[Pod] | None:
        """
        Returns the list of pods in the current round.

        Returns:
            list[Pod]|None:
                - The list of pods if the current round has been set.
                - None if the current round has not been set.
        """
        if not self.tour_round:
            return None
        return self.tour_round.pods

    @property
    def rounds(self) -> list[Round]:
        """
        Returns the list of rounds in the tournament.

        Returns:
            list[Round]:
                - The list of rounds.
        """
        return [Round.get(self, x) for x in self._rounds]

    @rounds.setter
    def rounds(self, rounds: list[Round]):
        """
        Sets the list of rounds in the tournament.

        Args:
            rounds: The list of rounds.
        """
        self._rounds = [r.uid for r in rounds]

    @property
    def swiss_rounds(self):
        """
        Returns the list of swiss rounds in the tournament.

        Returns:
            list[Round]:
                - The list of swiss rounds.
        """
        return [r for r in self.rounds if r.stage == Round.Stage.SWISS]

    @property
    def ended_rounds(self):
        """
        Returns the list of completed rounds in the tournament.

        Returns:
            list[Round]:
                - The list of completed rounds.
        """
        return [r for r in self.rounds if r.done]

    @property
    def draw_rate(self) -> float:
        """
        Calculates the draw rate for the tournament.

        Returns:
            float:
                - The draw rate as a float.
        """
        draws = 0
        matches = 0
        for tour_round in self.rounds:
            for pod in tour_round.pods:
                if pod.done:
                    matches += 1
                    if pod.result_type == Pod.EResult.DRAW:
                        draws += len(pod._result)
        return draws / matches

    @property
    def has_results(self) -> bool:
        """Whether any round has pods, byes, or game losses recorded."""
        return any(r._pods or r._byes or r._game_loss for r in self.rounds)

    def __validate_config(self, config: TournamentConfiguration) -> bool:
        """
        Validates the tournament configuration.

        Called from the config setter (before the new config replaces the
        old one - self.config below still returns the old config) and from
        __init__ (where self.config already IS config, so rule 6 below can
        never fire there - it only guards a change on a running tournament).

        Args:
            config: The tournament configuration.

        Returns:
            bool: True if the configuration is valid.

        Raises:
            ValueError: If any rule below is violated.
        """
        if len(self.swiss_rounds) > config.n_rounds:
            raise ValueError(
                "Tournament has already reached the maximum number of rounds."
            )

        self.__validate_config_values(config)

        if self.has_results and config.ruleset != self.config.ruleset:
            raise ValueError(
                "Cannot change ruleset after the tournament has pods, byes, "
                "or game losses."
            )

        return True

    @classmethod
    def __validate_config_values(cls, config: TournamentConfiguration) -> None:
        ruleset = cls.get_ruleset(config.ruleset)

        # pod_sizes must be non-empty and a subset of the ruleset's allowed sizes.
        if not config.pod_sizes:
            raise ValueError("pod_sizes must not be empty.")
        if ruleset.ALLOWED_POD_SIZES is not None and not set(
            config.pod_sizes
        ).issubset(ruleset.ALLOWED_POD_SIZES):
            raise ValueError(
                f"pod_sizes {list(config.pod_sizes)} not allowed for "
                f"{config.ruleset} (allowed: {list(ruleset.ALLOWED_POD_SIZES)})."
            )

        # top_cut must be 0 or a key of the ruleset's playoff plan.
        top_cut = int(config.top_cut)
        if top_cut != 0 and top_cut not in ruleset.PLAYOFFS:
            raise ValueError(f"top_cut {top_cut} is not valid for {config.ruleset}.")

        if ruleset.BYES_REQUIRED and (not config.allow_bye or config.max_byes < 1):
            raise ValueError(
                f"{config.ruleset} requires byes: an odd player count gets "
                "one bye per round."
            )

        # A game field with fixed choices (Commander's seat_rule) must be one.
        validate_values(
            config.GAME_PARAM_SPEC,
            {
                name: getattr(config, name)
                for name, spec in config.GAME_PARAM_SPEC.items()
                if spec.choices
            },
            where="config",
        )

        # scoring_logic should support the configured pod sizes, or its
        # tiebreakers (e.g. MTR OMW) are computed from the wrong game's
        # points - see IScoringLogic.SUPPORTED_POD_SIZES. The GUI prevents
        # this (selectable_scoring_logics); only warn here, same as the
        # pairing-logic check below, so a hand-edited or CLI config, or a
        # test building a tournament without exercising the mismatch, still
        # loads.
        scoring_logic = cls.get_scoring_logic(config.scoring_logic)
        if not scoring_logic.supports_pod_sizes(config.pod_sizes):
            Log.log(
                f"Scoring logic {config.scoring_logic} does not support pod "
                f"sizes {list(config.pod_sizes)}.",
                level=Log.Level.WARNING,
            )

        # ruleset_params overrides (Swiss and playoff) must validate against
        # the ruleset's own PARAM_SPEC.
        for seq, pairing_round in enumerate(config.pairing_rounds):
            overrides = pairing_round.get("ruleset_params")
            if overrides:
                validate_values(
                    ruleset.PARAM_SPEC,
                    overrides,
                    where=f"pairing_rounds[{seq}].ruleset_params",
                )
        for stage, playoff_round in config.playoff_rounds.items():
            overrides = playoff_round.get("ruleset_params")
            if overrides:
                validate_values(
                    ruleset.PARAM_SPEC,
                    overrides,
                    where=f"playoff_rounds[{stage}].ruleset_params",
                )

    @property
    def config(self) -> TournamentConfiguration:
        """
        Returns the tournament configuration.

        Returns:
            TournamentConfiguration:
                - The tournament configuration.
        """
        return self.__config

    @config.setter
    @TournamentAction.action
    def config(self, config: TournamentConfiguration):
        """
        Sets the tournament configuration.

        Args:
            config: The tournament configuration.
        """
        self.__validate_config(config)
        self.__config = config

    @TournamentAction.action
    def add_player(self, *specs: Any, **player_attrs) -> list[Player]:
        """Adds players to the tournament.

        This method supports flexible input formats for defining players.

        Args:
            *specs: Variable length argument list. Each argument can be:
                - A Player object.
                - A tuple/list of (name,), (name, uid/decklist), or (name, uid, decklist).
                - A dictionary containing 'name', and optionally 'uid' and 'decklist'.
                - A string representing the player's name.
            **player_attrs: arbitrary keyword arguments to be applied to all new players
                            (e.g., decklist="link", uid=UUID(...)).
                            If only one positional argument is provided and it's a string or dict,
                            these attributes are merged with it.

        Returns:
            list[Player]: A list of the newly created and added Player objects.

        Raises:
            ValueError: If the player specification is invalid or incomplete, or
                a UUID repeats (within the batch or against existing players);
                the whole batch is validated first, so nothing is added. Also
                once round 1 of a round robin is paired.
        """
        first = self.rounds[0] if self._rounds else None
        if first is not None and first.logic.FIXED_SCHEDULE and (
            first.schedule
            or len(self._rounds) > 1
            or (first._pods and first.all_players_assigned)
        ):
            raise ValueError(
                "Players cannot be added: the round robin schedule was fixed "
                "when round 1 was paired."
            )

        # Handle keyword arguments merging with a single positional spec
        if player_attrs and len(specs) == 1 and "name" not in player_attrs:
            spec = specs[0]
            if isinstance(spec, str):
                data = [{"name": spec, **player_attrs}]
            elif isinstance(spec, dict):
                data = [{**spec, **player_attrs}]
            else:
                data = list(specs) + [player_attrs]
        else:
            data = list(specs)
            if player_attrs:
                data.append(player_attrs)

        # Handle backward compatibility: single positional list
        if len(data) == 1 and isinstance(data[0], list):
            data = data[0]

        specs_to_add = []
        existing_uids = set([p.uid for p in self.players])

        for entry in data:
            if entry is None:
                continue

            name, uid, decklist = None, None, None

            if isinstance(entry, (tuple, list)):
                # Handle 1-tuple (name), 2-tuple (smart: name, uid/decklist), or 3-tuple (name, uid, decklist)
                if len(entry) == 1:
                    name = entry[0]
                elif len(entry) == 2:
                    name, second = entry
                    if isinstance(second, UUID):
                        uid = second
                    elif isinstance(second, (str, type(None))):
                        decklist = second
                    else:
                        raise ValueError(
                            f"Unknown type for second element in player tuple: {type(second)}"
                        )
                elif len(entry) == 3:
                    name, uid, decklist = entry
                else:
                    raise ValueError(
                        f"Player tuple/list must have 1-3 elements, got {len(entry)}"
                    )
            elif isinstance(entry, dict):
                # Handle dictionary specification
                name = entry.get("name")
                uid = entry.get("uid")
                decklist = entry.get("decklist")
            elif isinstance(entry, str):
                # Handle single string as name
                name = entry
            else:
                raise ValueError(
                    f"Invalid player specification type: {type(entry)}. Expected str, dict, tuple, or list."
                )

            if not name or not isinstance(name, str):
                raise ValueError(
                    f"Player name must be a non-empty string, got {type(name)}: {name}"
                )

            # Names may repeat; the UUID is the player's identity.
            if uid and uid in existing_uids:
                raise ValueError("Player with UID {} already enlisted.".format(uid))
            if uid:
                existing_uids.add(uid)
            specs_to_add.append((name, uid, decklist))

        new_players = []
        for name, uid, decklist in specs_to_add:
            p = Player(self, name, uid, decklist)
            self._players.add(p.uid)
            new_players.append(p)
            Log.log("\tAdded player {}".format(p.name), level=Log.Level.INFO)
        return new_players

    @TournamentAction.action
    def drop_player(self, players: list[Player] | Player) -> bool:
        """Drops a player or list of players from the tournament.

        Dropped players are removed from future pairings but their history remains.
        A player who drops from a playoff table leaves it to the others; if only one
        is left there, that player wins the table.
        The drop is recorded in the last round, also if an earlier one is selected.

        Args:
            players: The player or list of players to drop.

        Returns:
            bool: True if the drop was successful, False otherwise.
        """
        if not isinstance(players, list):
            players = [players]
        for p in players:
            if self.tour_round and p.seated(self.tour_round):
                if self.tour_round.done and self.tour_round != self.last_round:
                    # Log.log('Can\'t drop {} during an active tour_round.\nComplete the tour_round or remove player from pod first.'.format(
                    #    p.name), level=Log.Level.WARNING)
                    return False

            # Only a player with no history (no seat, bye or game loss in any
            # round) can be deleted; otherwise keep them and mark dropped.
            if any(
                p.uid in r._byes or p.uid in r._game_loss or p.seated(r)
                for r in self.rounds
            ):
                self.tour_round.drop_player(p)
            else:
                self._players.remove(p.uid)
                if self.last_round:
                    self.last_round.disable_player(p, set_disabled=False)
        return True
        # Log.log('\tRemoved player {}'.format(p.name), level=Log.Level.INFO)

    @TournamentAction.action
    def disable_player(
        self, players: list[Player] | Player, set_disabled: bool = True
    ) -> bool:
        """Disables or enables players for top cut participation.

        Disabled players remain in the tournament structure but are excluded from top cut calculations and pairings.
        The change is recorded in the last round, also if an earlier one is selected. Enabling a player whom
        a paired playoff round's cut left out takes effect once that round is paired again in full.

        Args:
            players: The player or list of players to disable/enable.
            set_disabled: If True, disables the player. If False, re-enables them.

        Returns:
            bool: Always returns True.
        """
        if not isinstance(players, list):
            players = [players]
        for p in players:
            self.tour_round.disable_player(p, set_disabled=set_disabled)
        return True

    def _ordinal(self, n: int) -> str:
        suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suffix}"

    def _top_cut_redo_plan(
        self, players: list[Player]
    ) -> tuple[Round, list[Player], list[Player], list[Player], set[UUID]]:
        """Checks that the top cut can be redone without players and works out
        who comes in. Changes nothing.

        Returns:
            The cut's first round, the players who leave, the players who come
            in, the final Swiss standings, and the uids to disable before the
            cut (the leavers and any dropped player passed over).

        Raises:
            ValueError: If the cut cannot be redone; the message says why.
        """
        last = self.last_round
        scratch: Round | None = None
        if last is None:
            raise ValueError("There is no top cut to redo.")
        if last.stage == Round.Stage.SWISS:
            # Checked before asking for the next stage, which logs a warning
            # when there is none.
            over = (
                int(self.config.top_cut) != 0
                and last.done
                and len(self.rounds) >= self.config.n_rounds
            )
            nxt = (
                self.__compute_stage_and_logic(len(self.rounds), last.stage)
                if over
                else None
            )
            if nxt is None or nxt[0] == Round.Stage.SWISS:
                raise ValueError("The top cut can only be redone once the Swiss is over.")
            # Not made yet: judge it on a round that is not kept.
            cut_round = Round(
                self, len(self.rounds), nxt[0], nxt[1],
                dropped=last._dropped,
                disabled=last._disabled_before_cut | (last._cut or set()),
            )
            scratch = cut_round
            self._rounds.append(scratch.uid)
        else:
            cut_round = last
            before = self.previous_round(cut_round)
            if before is None or before.stage != Round.Stage.SWISS:
                raise ValueError(
                    "Only the first round of the top cut can be redone; "
                    "later rounds stay as they are."
                )
            if any(pod.done and not pod.walkover for pod in cut_round.pods):
                raise ValueError(
                    "The top cut can no longer be redone: a table has already reported."
                )
        try:
            prev_round = self.previous_round(cut_round)
            assert prev_round is not None
            standings = self.get_standings(prev_round)
            in_cut = cut_round._finalists(standings)
            leaving = list(dict.fromkeys(players))
            for p in leaving:
                if p not in in_cut:
                    raise ValueError(f"{p.display_name} has no place in the top cut.")
            kept = cut_round._disabled_before_cut
            # A dropped player below the cut gets no seat, so is passed over
            # too: after a cut a dropped player cannot come back in.
            out = {p.uid for p in leaving}
            try:
                while True:
                    cut_round._disabled_before_cut = kept | out
                    after = cut_round._finalists(standings)
                    passed = {
                        p.uid
                        for p in after
                        if p not in in_cut and p.uid in cut_round._dropped
                    }
                    if not passed:
                        break
                    out |= passed
            finally:
                cut_round._disabled_before_cut = kept
            came_in = [p for p in after if p not in in_cut]
            return cut_round, leaving, came_in, standings, out
        finally:
            if scratch is not None:
                self._rounds.remove(scratch.uid)
                self.ROUND_CACHE.pop(scratch.uid, None)

    def _top_cut_redo_warnings(
        self, plan: tuple[Round, list[Player], list[Player], list[Player], set[UUID]]
    ) -> list[IntegrityWarning]:
        _, left, came_in, standings, _ = plan
        names = lambda xs: ", ".join(  # noqa: E731
            f"{p.display_name} ({self._ordinal(standings.index(p) + 1)})" for p in xs
        )
        summary = f"Top cut redone: {names(left)} leaves, " + (
            f"{names(came_in)} comes in." if came_in else "nobody comes in."
        )
        rule = self.ruleset.INTEGRITY_RULES.get("top_cut_redo")
        reason = (
            f'This breaks the official rules, {rule.id}: "{rule.text}"'
            if rule
            else "The cut is made again from the final Swiss standings."
        )
        return [IntegrityWarning("top_cut_redo", summary, reason, rule)]

    def preview_redo_top_cut(self, players: list[Player] | Player) -> list[IntegrityWarning]:
        """The integrity warnings to confirm before redo_top_cut, changing
        nothing.

        Raises:
            ValueError: If the top cut cannot be redone (see redo_top_cut).
        """
        if not isinstance(players, list):
            players = [players]
        return self._top_cut_redo_warnings(self._top_cut_redo_plan(players))

    @TournamentAction.action
    def redo_top_cut(
        self, players: list[Player] | Player, confirmed: Iterable[str] = ()
    ) -> bool:
        """Drops players from the top cut and makes it again from the final
        Swiss standings, as an explicit organizer action.

        The next-ranked player who played the last Swiss round comes in for
        each one who leaves, passing over a player below the cut who has
        already dropped (they are disabled before the cut too), the seeds below move up, and the tables are
        drawn again. A leaver finishes below the cut. It is allowed from the
        end of the Swiss until a table of the cut's first round reports (a
        walkover is no report), so a plain drop can still become a redo.
        The log records it as the leaver dropped and disabled before the cut.

        Args:
            players: The players who leave the cut.
            confirmed: The codes of the integrity warnings the organizer
                confirmed (see preview_redo_top_cut).

        Returns:
            True once the cut is made again.

        Raises:
            IntegrityWarningUnconfirmed: If a warning of preview_redo_top_cut
                is not in confirmed. Nothing changes then.
            ValueError: If the cut is already played, is in a later round, or
                a player has no place in it. Nothing changes then.
        """
        if not isinstance(players, list):
            players = [players]
        plan = self._top_cut_redo_plan(players)
        cut_round, left, came_in, standings, out = plan
        warnings = self._top_cut_redo_warnings(plan)
        confirmed_codes = set(confirmed)
        if unconfirmed := [w for w in warnings if w.code not in confirmed_codes]:
            raise IntegrityWarningUnconfirmed(unconfirmed)
        created = cut_round not in self.rounds
        dropped, disabled = set(cut_round._dropped), set(cut_round._disabled_before_cut)
        if created:
            self.__initialize_round()
            cut_round = self.last_round
            assert cut_round is not None
        paired = bool(cut_round._pods) or cut_round._cut is not None
        cut_round._dropped |= {p.uid for p in left}
        cut_round._disabled_before_cut |= out
        if paired:
            try:
                self._repair_dependent_round(cut_round)
            except Exception:
                cut_round._dropped, cut_round._disabled_before_cut = dropped, disabled
                raise
        for w in warnings:
            Log.log(f"{w.TITLE}: {w.summary}", level=Log.Level.WARNING)
        return True

    @TournamentAction.action
    def rename_player(self, player, new_name):
        """Renames a player in the tournament.

        This updates the player's name across all historical records in the tournament (pods, rounds).

        Args:
            player: The player object to rename.
            new_name: The new name for the player.

        Raises:
            ValueError: If the new name is empty.
        """
        new_name = (new_name or "").strip()
        if not new_name:
            raise ValueError("Player name cannot be empty.")
        old_name = player.name
        if new_name == old_name:
            return
        # Pods and rounds hold this same Player object, so one assignment renames everywhere.
        player.name = new_name
        Log.log(
            "\tRenamed player {} to {}".format(old_name, new_name),
            level=Log.Level.INFO,
        )

    def get_pod_sizes(self, n, max_byes: int | None = None) -> list[int] | None:
        """Determines possible pod sizes for a given number of players.

        Args:
            n: The number of players.
            max_byes: The most players to leave without a seat. If None, the
                byes the config allows.

        Returns:
            A list of integers representing the sizes of the pods, or None if no valid combination is found.
        """
        pod_sizes = self.config.pod_sizes
        min_pod_size = min(pod_sizes)
        if max_byes is None:
            max_byes = self.config.max_byes if self.config.allow_bye else 0
        # Stack to store (remaining_players, current_pod_size_index, current_solution)
        stack = [(n, 0, [])]

        while stack:
            remaining, pod_size_idx, current_solution = stack.pop()

            # If we've processed all pod sizes, continue to next iteration
            if pod_size_idx >= len(pod_sizes):
                continue

            pod_size = pod_sizes[pod_size_idx]
            rem = remaining - pod_size

            # Skip if this pod size would exceed remaining players
            if rem < 0:
                stack.append((remaining, pod_size_idx + 1, current_solution))
                continue

            # If this pod size exactly matches remaining players, we found a solution
            if rem == 0:
                return current_solution + [pod_size]

            # Handle case where remaining players is less than minimum pod size
            if rem < min_pod_size:
                if rem <= max_byes:
                    return current_solution + [pod_size]
                elif pod_size == pod_sizes[-1]:
                    continue
                else:
                    stack.append((remaining, pod_size_idx + 1, current_solution))
                    continue

            # If remaining players is valid, try this pod size and continue with remaining players
            if rem >= min_pod_size:
                stack.append((remaining, pod_size_idx + 1, current_solution))
                stack.append((rem, 0, current_solution + [pod_size]))

        return None

    def _adaptive_pairing_logic(self, seq: int) -> IPairingLogic:
        """The default pairing logic for a Swiss round with no explicit choice.

        The base name comes from the ruleset (IRuleset.swiss_pairing_logic).
        If that pick does not support the tournament's pod sizes, this falls
        back to the first compatible selectable logic (PairingRandom
        supports any size), so the adaptive default never violates the
        pod-size limit - that fallback stays here, in core, since it isn't
        game-specific.
        """
        name = self.ruleset.swiss_pairing_logic(self, seq)
        logic = self.get_pairing_logic(name)
        if not logic.supports_pod_sizes(self.config.pod_sizes):
            compatible = self.selectable_pairing_logics(
                self.config.pod_sizes, self.config.ruleset
            )
            name = compatible[0] if compatible else "PairingRandom"
            logic = self.get_pairing_logic(name)
        return logic

    def __compute_stage_and_logic(
        self, seq: int, prev_stage: Round.Stage | None
    ) -> tuple[Round.Stage, IPairingLogic] | None:
        """Computes the stage and pairing logic for a round at the given sequence position.

        For a Swiss round, the pairing logic comes from config.pairing_logics
        (one name per Swiss round) when that seq is configured; otherwise it
        falls back to the adaptive default (see _adaptive_pairing_logic).
        Top-cut rounds follow the ruleset's playoff plan
        (IRuleset.PLAYOFFS[top_cut]): the previous round's stage decides
        which entry of the plan comes next.

        Args:
            seq: The 0-indexed sequence number of the round.
            prev_stage: The stage of the immediately preceding round, or None if this is the first round.

        Returns:
            A (stage, logic) tuple, or None if no more rounds should be created/configured.
        """
        stage = Round.Stage.SWISS
        logic: IPairingLogic | None = None
        if seq >= self.config.n_rounds and prev_stage is not None:
            top_cut = int(self.config.top_cut)
            if top_cut == 0:
                Log.log("Maximum number of rounds reached.", level=Log.Level.WARNING)
                return None
            plan = self.ruleset.PLAYOFFS.get(top_cut)
            if plan is None:
                raise ValueError(f"Unknown top cut: {self.config.top_cut}")
            if prev_stage == Round.Stage.SWISS:
                entry = plan[0]
            else:
                stage_values = [value for value, _ in plan]
                try:
                    idx = stage_values.index(prev_stage.value)
                except ValueError:
                    Log.log("Tournament completed.")
                    return None
                if idx + 1 >= len(plan):
                    Log.log("Tournament completed.")
                    return None
                entry = plan[idx + 1]
            stage_value, logic_name = entry
            stage = Round.Stage(stage_value)
            logic = self.get_pairing_logic(logic_name)
        else:
            configured = self.config.pairing_logics
            name = configured[seq] if seq < len(configured) else None
            if name is not None:
                logic = self.get_pairing_logic(name)
                # Respect the user's explicit choice, but warn if it does not
                # support the tournament's pod sizes (the GUI prevents this;
                # a hand-edited or CLI config can still reach here).
                if not logic.supports_pod_sizes(self.config.pod_sizes):
                    Log.log(
                        f"Pairing logic {name} does not support pod sizes "
                        f"{list(self.config.pod_sizes)} (round {seq + 1}).",
                        level=Log.Level.WARNING,
                    )
            else:
                logic = self._adaptive_pairing_logic(seq)

        if not logic:
            Log.log("No pairing logic found.", level=Log.Level.ERROR)
            return None
        return (stage, logic)

    def pairing_logic_name_for(
        self, seq: int, prev_stage: Round.Stage | None = None
    ) -> str | None:
        """Names the pairing logic round `seq` will use, as stored Pairings.logic names it.

        Args:
            seq: The 0-indexed sequence number of the round.
            prev_stage: The stage of the preceding round. Defaults to the stage
                of round seq - 1, existing or as it would be created.

        Returns:
            The logic name (e.g. "PairingSnake", "PairingTopCut"), or None if no
            round would be created at that position.
        """
        if prev_stage is None and seq > 0:
            if seq <= len(self.rounds):
                prev_stage = self.rounds[seq - 1].stage
            else:
                prev_stage = self.rounds[-1].stage if self.rounds else None
                for i in range(len(self.rounds), seq):
                    step = self.__compute_stage_and_logic(i, prev_stage)
                    if step is None:
                        return None
                    prev_stage = step[0]
        result = self.__compute_stage_and_logic(seq, prev_stage)
        return result[1].name if result else None

    def swiss_logic_name_for(self, seq: int) -> str:
        """Names the pairing logic a Swiss round at `seq` would use.

        Unlike pairing_logic_name_for, this ignores n_rounds and top_cut, so it
        also answers for Swiss rounds played past the planned count.

        Args:
            seq: The 0-indexed sequence number of the round.

        Returns:
            The logic name, from config.pairing_logics when that seq is
            configured, else the adaptive default.
        """
        configured = self.config.pairing_logics
        name = configured[seq] if seq < len(configured) else None
        return name or self._adaptive_pairing_logic(seq).name

    def __initialize_round(self) -> bool:
        """Initializes a new round in the tournament.

        This method determines the appropriate stage (Swiss, Top Cut) and pairing logic based on the
        tournament configuration and current progress. It does not create pairings, only sets up the round structure.

        Returns:
            bool: True if a new round was successfully initialized. False if a round is already in progress,
                  the maximum number of rounds has been reached, or the tournament is completed.
        """
        if self._round is not None and not self.tour_round.done:
            return False
        seq = len(self.rounds)
        prev_stage = self.last_round.stage if self.last_round else None
        result = self.__compute_stage_and_logic(seq, prev_stage)
        if result is None:
            return False
        stage, logic = result
        # The last round, not tour_round: the GUI can select an earlier round,
        # whose record misses later drops.
        prev_round = self.last_round
        new_round = Round(
            self,
            len(self.rounds),
            stage,
            logic,
            dropped=prev_round._dropped if prev_round else None,
            disabled=(
                prev_round._disabled_before_cut | (prev_round._cut or set())
                if prev_round
                else None
            ),
        )
        self._rounds.append(new_round.uid)
        self.tour_round = new_round
        return True

    @TournamentAction.action
    def create_pairings(self, seed: int | None = None) -> bool:
        """Creates pairings for the current round.

        If the round has not been initialized or previous rounds are not complete, this method attempts
        to handle those states. The Swiss pairing logic per round comes from
        config.pairing_logics (see __compute_stage_and_logic).

        Args:
            seed: The seed for this round's random choices, saved with the
                round. Pass a different one to get a different pairing. If
                None, see `Round.create_pairings`.

        Returns:
            bool: True if pairings were successfully created (or were already created). False if
                  pairings could not be created (e.g., due to initialization failure).
        """
        if self.last_round is None or self.last_round.done:
            ok = self.__initialize_round()
            if not ok:
                return False
        else:
            # Round exists but is not done — refresh stage/logic so any config changes
            # made since the round was initialized (or since the last reset) are applied.
            tour_round = self.last_round
            seq = tour_round.seq
            prev_round = self.rounds[seq - 1] if seq > 0 else None
            prev_stage = prev_round.stage if prev_round else None
            result = self.__compute_stage_and_logic(seq, prev_stage)
            if result:
                tour_round.stage, tour_round.logic = result
        assert self.last_round is not None
        if not self.last_round.all_players_assigned:
            self.last_round.create_pairings(seed)
            return True
        return False

    def initialize_round(self) -> bool:
        # deprecation warning
        warnings.warn(
            "initialize_round is deprecated, use new_round instead", DeprecationWarning
        )
        return self.new_round()

    @TournamentAction.action
    def new_round(self) -> bool:
        """Starts a new round.

        Returns:
            True if a new round was successfully started, False otherwise.
        """
        if not self.last_round or self.last_round.done:
            return self.__initialize_round()
        return False

    @TournamentAction.action
    def delete_round(self, tour_round: Round) -> bool:
        """Deletes the last round from the tournament unless its tables have all reported.

        This method removes the round from the tournament and clears all its pods and bye list.
        Players who dropped during it stay dropped, and players disabled or
        enabled by hand stay so; only the round's own cut goes with it.

        Args:
            tour_round: The round to delete.

        Returns:
            True if the round was successfully deleted, False otherwise.
        """
        if tour_round.done and tour_round.pods:
            return False

        if self.last_round != tour_round:
            return False

        if tour_round.uid not in self._rounds:
            return False

        ok = tour_round.reset_pods()
        if not ok:
            return False

        prev_round = self.previous_round(tour_round)
        if prev_round is not None:
            kept = tour_round._disabled_before_cut
            prev_round._dropped = set(tour_round._dropped)
            if prev_round._cut is not None:
                only_cut = prev_round._cut - prev_round._disabled_before_cut
                if not prev_round._cut_stands:
                    prev_round._cut &= kept | tour_round._dropped
                kept = kept - only_cut
            prev_round._disabled_before_cut = set(kept)

        if tour_round.uid in self.ROUND_CACHE:
            del self.ROUND_CACHE[tour_round.uid]

        self._rounds.remove(tour_round.uid)

        if self._round == tour_round.uid:
            self._round = self._rounds[-1] if self._rounds else None

        return True

    @TournamentAction.action
    def reset_pods(self) -> bool:
        """Resets the pods for the current round.

        Returns:
            True if pods were reset, False otherwise.
        """
        tour_round = self.tour_round
        if not tour_round:
            return False
        if tour_round.done and (tour_round.pods or tour_round != self.last_round):
            return False
        return tour_round.reset_pods()

    @TournamentAction.action
    def manual_pod(self, players: list[Player]):
        """Creates a manual pod with the specified players.

        Args:
            players: A list of players to include in the manual pod.
        """
        if self.tour_round is None or self.tour_round.done:
            if not self.new_round():
                return
        assert isinstance(self.tour_round, Round)
        cap = min(self.config.max_pod_size, len(self.tour_round.unassigned))
        pod = Pod(self.tour_round, len(self.tour_round.pods), cap=cap)
        self.tour_round._pods.append(pod.uid)

        for player in players:
            pod.add_player(player)
        self.tour_round.pods.append(pod)

    @TournamentAction.action
    def report_win(self, players: list[Player] | Player):
        """Reports a win for the specified player(s) in the current round.

        Args:
            players: The player or list of players who won.

        Raises:
            ValueError: If the round is a Swiss round and a top cut stands.
        """
        if self.tour_round:
            self._check_swiss_unlocked(self.tour_round)
            if not isinstance(players, list):
                players = [players]
            self.tour_round.set_result(players, Player.EResult.WIN)

    @TournamentAction.action
    def report_draw(self, players: list[Player] | Player):
        """Reports a draw for the specified player(s) in the current round.

        Args:
            players: The player or list of players who drew.

        Raises:
            ValueError: If the round is a Swiss round and a top cut stands.
        """
        if self.tour_round:
            self._check_swiss_unlocked(self.tour_round)
            if not isinstance(players, list):
                players = [players]
            self.tour_round.set_result(players, Player.EResult.DRAW)

    @TournamentAction.action
    def report_match(self, pod: Pod, games: list[IGameResult]) -> None:
        """Reports a pod's whole match, replacing any earlier report.

        The pod may be in the last round or the round before it: a
        correction to the previous round recomputes the standings at once.
        Once a top cut stands, no Swiss round can be corrected.
        If the last round's field was fixed from those standings (a later
        playoff round, or a ruleset's Swiss eliminations) and the correction changes
        that field or its seeding, the last round is paired again in full -
        refused once any of its tables has reported. Moving
        players in an ordinary Swiss round is repair_pairings' job.

        Args:
            pod: The pod being reported.
            games: The match's complete list of games, in play order - see
                IRuleset.validate_report for what makes a report valid for
                this tournament's ruleset.

        Raises:
            ValueError: If the report is not valid, the pod is older than
                the previous round, a Swiss round's while a top cut stands, or
                the correction would change a last round that already has
                results.
        """
        self._correct(pod, lambda: pod.tour_round.record_result(pod, games))

    @TournamentAction.action
    def reset_result(self, pod: Pod) -> None:
        """Clears a pod's match report, reopening it for a new report.

        Resetting a pod in the previous round affects the last round as a
        correction in report_match does.

        Args:
            pod: The pod to reset, in the last round or the round before it.

        Raises:
            ValueError: If the pod is older than the previous round, a Swiss
                round's while a top cut stands, or the reset would change a
                last round that already has results.
        """
        self._correct(pod, pod.reset_result)

    def _correct(self, pod: Pod, change: Callable[[], None]) -> None:
        """Runs change on pod's result, then pairs the last round again if
        its field or seeding moved; undoes change if that fails."""
        self._check_correctable(pod)
        live = self.last_round
        dependent = live is not None and live is not pod.tour_round
        field = self._dependent_field(live) if dependent else None
        tour_round = pod.tour_round
        games = list(pod._games)
        byes, game_loss = set(tour_round._byes), set(tour_round._game_loss)
        change()
        if dependent and self._dependent_field(live) != field:
            try:
                self._repair_dependent_round(cast(Round, live))
            except Exception:
                pod._games = games
                tour_round._byes.clear()
                tour_round._byes.update(byes)
                tour_round._game_loss.clear()
                tour_round._game_loss.update(game_loss)
                raise

    def _check_correctable(self, pod: Pod) -> None:
        """Raises ValueError unless pod's result may still be changed: only the
        last two rounds' can be, and a Swiss round's not while a top cut stands."""
        last = self.last_round
        if last is not None and pod.tour_round.seq < last.seq - 1:
            raise ValueError(
                f"Only the last two rounds' results can be changed; {pod.name} "
                f"is in round {pod.tour_round.seq + 1} of {last.seq + 1}."
            )
        self._check_swiss_unlocked(pod.tour_round)

    def _check_swiss_unlocked(self, tour_round: Round | None) -> None:
        """Raises ValueError if tour_round is a Swiss round and a top cut
        stands (Round._cut_stands: its round has tables, or only byes).

        The cut's field and seeds come from the final Swiss standings, so a
        later change to those would break the official rule that the top cut,
        once made, stands (see redo_top_cut for the one sanctioned change).
        Resetting the cut round's pods or deleting it lifts the lock; pairing
        again remakes the cut from the current standings.
        """
        if tour_round is None or tour_round.stage != Round.Stage.SWISS:
            return
        if any(r._cut_stands for r in self.rounds):
            raise ValueError(
                f"The top cut has been made, so round {tour_round.seq + 1}'s "
                "Swiss results are locked. Reset or delete the top cut round's "
                "tables to change them."
            )

    def _dependent_field(self, live: Round | None) -> object:
        """What live's field was fixed from when it was paired: its seeded
        playoff field, or its ruleset's Swiss eliminations; None if neither.

        Computed without live's own cut, as Round.create_pairings does.
        """
        prev = self.previous_round(live) if live is not None else None
        if live is None or prev is None:
            return None
        if not live.pods and not live._paired_without_pods:
            return None
        if not live.cuts_field:
            return None
        cut, live._cut = live._cut, None
        try:
            standings = self.get_standings(prev)
            if live.stage == Round.Stage.SWISS:
                return {p.uid for p in self.ruleset.swiss_eliminations(live, standings)}
            return [p.uid for p in live._finalists(standings)]
        finally:
            live._cut = cut

    def _repair_dependent_round(self, live: Round) -> None:
        """Pairs live again in full after a correction changed its field.

        Raises:
            ValueError: If a table of live has reported; a walkover is no report.
        """
        if any(pod.done and not pod.walkover for pod in live.pods):
            raise ValueError(
                f"The correction changes who plays in round {live.seq + 1}, "
                "which already has results."
            )
        pods = list(live._pods)
        layout = {pod: list(pod._players) for pod in live.pods}
        byes, cut = set(live._byes), live._cut
        seat_rule, engine_commit = live.seat_rule, live.engine_commit
        live.reset_pods()
        live._cut = None
        try:
            live.create_pairings()
        except Exception:
            live._pods[:] = pods
            for pod, uids in layout.items():
                pod._players[:] = uids
            live._byes, live._cut = byes, cut
            live.seat_rule, live.engine_commit = seat_rule, engine_commit
            live.refresh_player_location_map()
            live._award_walkovers()
            raise

    @TournamentAction.action
    def repair_pairings(
        self, players: Iterable[Player], mode: str = "swap", apply: bool = False
    ) -> RepairPlan:
        """Moves as few players as possible in the last round after a
        correction to the round before it.

        Only players at unreported tables, or with a bye, ever move, and
        table numbers stay as they are. Modes (REPAIR_MODES):

        - "swap": exchanges the seats of exactly two players, the recorded
          and the real winner. With 1v1 pods the swap is skipped when it
          makes a rematch, or does not bring the two tables' points closer
          (a bye goes to the player with fewer byes, then fewer points);
          with larger pods it always happens.
        - "rank": the player in `players` with the most points takes the
          seat at the strongest table (the highest average points of the
          other players there; a bye is the weakest seat), and so on down.
        - "pods": pairs everyone at the tables of `players`, and any of
          them with a bye, again into those tables with the round's own
          pairing logic.
        - "open": the same over every unreported table and every bye.

        Args:
            players: The players whose points the correction changed.
            mode: One of REPAIR_MODES.
            apply: If False, returns the plan and leaves the round as it was.

        Returns:
            The plan: which players move, from and to which tables.

        Raises:
            ValueError: If mode is unknown, the last round is finished, a
                playoff round or a round robin round, or a player is at a
                reported table or has neither a seat nor a bye in the last
                round.
        """
        live = self.last_round
        if mode not in REPAIR_MODES:
            raise ValueError(f"Unknown repair mode {mode!r}; use one of {REPAIR_MODES}.")
        if live is None or not live.pods or live.done:
            raise ValueError("There is no round in progress to repair.")
        if live.stage != Round.Stage.SWISS:
            raise ValueError("A playoff round is only ever paired again in full.")
        if live.logic.FIXED_SCHEDULE:
            raise ValueError("A round robin's pairings do not depend on results.")
        if self.previous_round(live) is None:
            raise ValueError("The first round has no earlier result to correct.")
        players = list(dict.fromkeys(players))
        for p in players:
            pod = p.pod(live)
            if pod is None and p.uid not in live._byes:
                raise ValueError(f"{p.name} has no seat or bye in round {live.seq + 1}.")
            if pod is not None and pod.done:
                raise ValueError(f"{p.name}'s table {pod.table} has already reported.")

        layout = {pod: list(pod._players) for pod in live.pods}
        byes = set(live._byes)

        def restore() -> None:
            for pod, uids in layout.items():
                pod._players[:] = uids
            live._byes.clear()
            live._byes.update(byes)
            live.refresh_player_location_map()

        before = self._tables_of(live)
        try:
            if mode == "swap":
                self._repair_swap(live, players)
            elif mode == "rank":
                self._repair_rank(live, players)
            else:
                if mode == "pods":
                    pods = list(dict.fromkeys(p.pod(live) for p in players if p.pod(live)))
                    benched = [p for p in players if p.uid in live._byes]
                else:
                    pods = [pod for pod in live.pods if not pod.done]
                    benched = list(live.byes)
                self._repair_pods(live, cast(list[Pod], pods), benched)
            after = self._tables_of(live)
        except Exception:
            restore()
            raise
        if not apply:
            restore()

        moves = tuple(
            sorted(
                (
                    (Player.get(self, uid), before.get(uid), after.get(uid))
                    for uid in before.keys() | after.keys()
                    if before.get(uid) != after.get(uid)
                ),
                key=lambda m: (m[0].name, str(m[0].uid)),
            )
        )
        tables = tuple(sorted({t for m in moves for t in m[1:] if t is not None}))
        return RepairPlan(mode, moves, tables)

    @staticmethod
    def _tables_of(live: Round) -> dict[UUID, int | None]:
        """Each seated player's table, and None for each bye, in live."""
        tables: dict[UUID, int | None] = {uid: None for uid in live._byes}
        for pod in live.pods:
            tables.update((uid, pod.table) for uid in pod._players)
        return tables

    @staticmethod
    def _seat(live: Round, uid: UUID, slot: tuple[Pod, int] | None) -> None:
        """Puts uid in slot (a pod and seat index), or on a bye for None."""
        if slot is None:
            live._byes.add(uid)
        else:
            live._byes.discard(uid)
            slot[0]._players[slot[1]] = uid

    @staticmethod
    def _slot(live: Round, player: Player) -> tuple[Pod, int] | None:
        pod = player.pod(live)
        return None if pod is None else (pod, pod._players.index(player.uid))

    def _repair_swap(self, live: Round, players: list[Player]) -> None:
        if len(players) != 2:
            raise ValueError("A swap takes exactly two players.")
        a, b = players
        slots = (self._slot(live, a), self._slot(live, b))
        if slots[0] is not None and slots[1] is not None and slots[0][0] is slots[1][0]:
            return  # Same table: nothing to exchange.
        if self.config.max_pod_size > 2:
            self._exchange(live, a, b, slots)
            return
        prev = self.previous_round(live)
        assert prev is not None  # repair_pairings checked
        ratings = self.field_ratings(prev)

        def cost() -> tuple:
            pods = {p.pod(live) for p in (a, b)} - {None}
            pairs = [pair for pod in pods for pair in combinations(pod.players, 2)]  # pyright: ignore[reportOptionalMemberAccess]
            rematches = sum(x.played(prev).count(y) for x, y in pairs)
            gap = sum((ratings[x.uid] - ratings[y.uid]) ** 2 for x, y in pairs)
            bye = next(((p.byes(prev), ratings[p.uid]) for p in (a, b) if p.uid in live._byes), ())
            return (rematches, bye, gap)

        kept = cost()
        self._exchange(live, a, b, slots)
        if not cost() < kept:
            self._exchange(live, a, b, slots[::-1])

    def _exchange(
        self, live: Round, a: Player, b: Player, slots: tuple[tuple[Pod, int] | None, ...]
    ) -> None:
        """Puts a in slots[1] and b in slots[0]."""
        self._seat(live, a.uid, slots[1])
        self._seat(live, b.uid, slots[0])
        live.refresh_player_location_map()

    def _repair_rank(self, live: Round, players: list[Player]) -> None:
        prev = self.previous_round(live)
        assert prev is not None
        ratings = self.field_ratings(prev)
        moving = {p.uid for p in players}
        slots = [self._slot(live, p) for p in players]

        def strength(slot: tuple[Pod, int] | None) -> float:
            if slot is None:
                return -math.inf
            others = [ratings[u] for u in slot[0]._players if u not in moving]
            return float(np.mean(others)) if others else 0.0

        ranked = sorted(
            zip(players, slots), key=lambda ps: (-ratings[ps[0].uid], -strength(ps[1]))
        )
        for (p, _), slot in zip(ranked, sorted(slots, key=lambda s: -strength(s))):
            self._seat(live, p.uid, slot)
        live.refresh_player_location_map()

    def _repair_pods(self, live: Round, pods: list[Pod], benched: list[Player]) -> None:
        """Empties pods and pairs their players, plus benched, into them again."""
        free = {p for pod in pods for p in pod.players} | set(benched)
        for pod in pods:
            pod._players.clear()
        live._byes -= {p.uid for p in free}
        live.refresh_player_location_map()
        live._digest = live.input_digest()
        try:
            live.logic.make_pairings(live, cast(set[IPlayer], free), pods)
            if live.seq < self.config.n_rounds and self.ruleset.SEAT_BALANCING:
                for pod in pods:
                    self.ruleset.assign_seats(pod)
        finally:
            live._digest = None
        live.refresh_player_location_map()

    @TournamentAction.action
    def random_results(self):
        """Generates random results for all incomplete pods in the current round.

        Raises:
            ValueError: If the round is a Swiss round and a top cut stands.
        """
        self._check_swiss_unlocked(self.tour_round)
        if not self.tour_round:
            # Log.log(
            #    'A tour_round is not in progress.\nCreate pods first!',
            #    level=Log.Level.ERROR
            # )
            return
        if self.tour_round.pods:
            for pod in [x for x in self.tour_round.pods if not x.done]:
                self.tour_round.record_result(pod, self.ruleset.random_report(pod))

    @TournamentAction.action
    def move_player_to_pod(
        self, pod: Pod, players: list[Player] | Player, manual=False
    ):
        """Moves a player or list of players to a specified pod.

        Args:
            pod: The target pod.
            players: The player or list of players to move.
            manual: If True, allows adding players even if the pod is full.

        Raises:
            ValueError: If the round is a Swiss round and a top cut stands.
        """
        self._check_swiss_unlocked(self.tour_round)
        if not isinstance(players, list):
            players = [players]
        for player in players:
            if player.pod(self.tour_round) == pod:
                continue
                # player.pod(self.tour_round).remove_player(player)
                # Log.log('Removed player {} from {}.'.format(
                #    player.name, old_pod), level=Log.Level.INFO)
            if ok := pod.add_player(player, manual=manual):
                pass
                # Log.log('Added player {} to {}'.format(
                #    player.name, pod.name), level=Log.Level.INFO)
                # else:
                #    Log.log('Failed to add palyer {} to Pod {}'.format(
                #        player.name, pod.table), level=Log.Level.ERROR)

    @TournamentAction.action
    def bench_players(self, players: Iterable[Player] | Player):
        """Removes player(s) from their current pod, effectively benching them.

        Args:
            players: The player or iterable of players to bench.

        Raises:
            ValueError: If the round is a Swiss round and a top cut stands.
        """
        assert self.tour_round is not None
        self._check_swiss_unlocked(self.tour_round)
        if not isinstance(players, Iterable):
            players = [players]
        for player in players:
            self.remove_player_from_pod(player)

    @TournamentAction.action
    def toggle_game_loss(self, players: Iterable[Player] | Player):
        """Toggles the game loss status for player(s).

        A player who is assigned a game loss is marked as having lost and keeps their seat.
        If they already have a game loss, it is removed, and so is a walkover that
        depended on it. A game loss for the winner of a walkover clears it. A
        reported result always stays.

        Args:
            players: The player or iterable of players to toggle game loss for.

        Raises:
            ValueError: If a player's table is older than the previous round, the
                round is a Swiss round and a top cut stands, or the change
                would alter a last round that already has results.
        """
        if not isinstance(players, Iterable):
            players = [players]
        tour_round = cast(Round, self.tour_round)

        def toggle(player: Player, pod: Pod | None) -> None:
            if player.uid in tour_round._game_loss:
                tour_round._game_loss.remove(player.uid)
                voided = player.uid not in tour_round._dropped
            else:
                player.set_result(tour_round, Player.EResult.LOSS)
                voided = pod is not None and player in pod.result
            if voided and pod is not None and pod.walkover:
                pod.reset_result()
            tour_round._award_walkovers()

        for player in players:
            pod = player.pod(tour_round)
            if pod is None:
                self._check_swiss_unlocked(tour_round)
                toggle(player, pod)
            else:
                self._correct(pod, functools.partial(toggle, player, pod))

    @TournamentAction.action
    def toggle_bye(self, players: Iterable[Player] | Player):
        """Toggles the bye status for player(s).

        If a player is assigned a bye, they are removed from their pod and marked as having a bye.
        If they already have a bye, it is removed.

        Args:
            players: The player or iterable of players to toggle bye for.

        Raises:
            ValueError: If the round is a Swiss round and a top cut stands.
        """
        self._check_swiss_unlocked(self.tour_round)
        if not isinstance(players, Iterable):
            players = [players]
        for player in players:
            if player.uid in self.tour_round._byes:
                self.tour_round._byes.remove(player.uid)
            else:
                if player.pod(self.tour_round) is not None:
                    self.remove_player_from_pod(player)
                self.tour_round.set_result(player, Player.EResult.BYE)

    @TournamentAction.action
    def delete_pod(self, pod: Pod):
        """Deletes a specified pod from the current round.

        Args:
            pod: The pod to delete.

        Raises:
            ValueError: If the round is a Swiss round and a top cut stands.
        """
        if self.tour_round:
            self._check_swiss_unlocked(self.tour_round)
            self.tour_round.remove_pod(pod)

    def remove_player_from_pod(self, player: Player):
        """Removes a player from their current pod.

        Args:
            player: The player to remove.
        """
        assert self.tour_round is not None
        pod = player.pod(self.tour_round)
        if pod:
            pod.remove_player(player)
            # if player.uid not in self.tour_round._game_loss:
            #    self.tour_round.set_result(player, Player.EResult.BYE)
            # Log.log('Removed player {} from {}.'.format(
            #    player.name, pod.name), level=Log.Level.INFO)

    def field_ratings(self, tour_round: Round) -> Mapping[Any, float]:
        """Computes every player's rating for a round in one call.

        Callers that need many players' ratings for the same round (standings
        sort, pairing sort keys, pod power sort) must compute this once and
        pass it down as the `ratings` argument, instead of calling rating()
        per player - each such call otherwise replays the whole field.
        """
        return self.get_scoring_logic(self.config.scoring_logic).compute_ratings(
            self, tour_round
        )

    def rating(self, player: Player, tour_round: Round) -> float:
        """
        Calculate the rating of a player for a given round.
        The rating is the sum of the points for the player in the Swiss rounds up to and including the given round.
        If the round is not a Swiss round, the rating is the sum of the points for the player in the last Swiss round.

        Delegates to the tournament's configured scoring logic
        (config.scoring_logic, default "ScoringDefault") - see
        src/logic/commander/scoring.py.

        Args:
            player: The player for whom to calculate the rating.
            tour_round: The round up to which to calculate the rating.

        Returns:
            The player's rating as a float.
        """
        # This answers one player's query and replays the whole field
        # under wagering scoring. get_standings() avoids calling it per
        # player: it computes the field map once via compute_ratings()
        # and passes it down the ranking chain (see get_standings). This
        # path is the fallback for single, off-standings rating lookups.
        return self.get_scoring_logic(self.config.scoring_logic).rating(
            player, tour_round
        )

    # MISC ACTIONS

    def get_pods_str(self) -> str:
        """Generates a string representation of the current round's pods.

        Returns:
            A formatted string showing the pods and players, including byes if applicable.
        """
        if not self.tour_round:
            return ""
        context = TournamentContext(
            self, self.tour_round, self.get_standings(self.tour_round)
        )
        export_str = "\n\n".join(
            [pod.__repr__(context) for pod in self.tour_round.pods]
        )

        if self.config.allow_bye and self.tour_round.unassigned:
            export_str += "\n\nByes:\n" + "\n:".join(
                [
                    "\t{}\t| pts: {}".format(p.display_name, p.rating(self.tour_round) or "0")
                    for p in self.tour_round.unassigned
                ]
            )
        return export_str

    @override
    def get_standings(self, tour_round: Round | None = None) -> list[Player]:
        """Calculates and retrieves the standings for a specific round.

        Use this instead of accessing the players list directly, as this method ensures
        players are sorted according to the tournament's ranking configuration.

        Args:
            tour_round: The round for which to calculate standings.
                        If None, uses the current round.

        Returns:
            list[Player]: A list of players sorted by their current standing.
        """
        if tour_round is None:
            tour_round = self.tour_round
        if tour_round is None:
            # No round has been created yet - nothing to rank on.
            return sorted(self.players, key=lambda x: (x.name, x.uid))

        method = Player.SORT_METHOD
        order = Player.SORT_ORDER
        Player.SORT_METHOD = SortMethod.RANK
        Player.SORT_ORDER = SortOrder.ASCENDING
        playoffs = False
        if tour_round.stage == Round.Stage.SWISS:
            # Compute the whole field's ratings once and pass the map down the
            # ranking chain, so the sort does not recompute it once per player
            # (~players x opponents times) - costly under wagering scoring.
            ratings = self.field_ratings(tour_round)
            scoring = self.get_scoring_logic(self.config.scoring_logic)
            keys = scoring.standings_keys(self, tour_round, ratings)
            # Pre-sorted by uid, so tied players keep the same order every run
            # (the sort is stable, also with reverse=True).
            standings = sorted(
                sorted(self.players, key=lambda x: x.uid),
                key=lambda x: keys[x.uid],
                reverse=True,
            )
        elif (
            playoff_override := self.ruleset.playoff_standings(self, tour_round)
        ) is not None:
            standings = cast(list[Player], playoff_override)
        else:
            final_swiss = self.final_swiss_round
            assert final_swiss is not None
            playoff_stage = tour_round.seq - final_swiss.seq - 1

            if playoff_stage > 0:
                # TODO: take the standings of previous playoff round and modify them to current results
                previous_round = self.previous_round(tour_round)
                assert previous_round is not None
                standings = self.get_standings(previous_round)
                advancing_players = tour_round.advancing_players(standings)
                non_advancing = [p for p in standings if p not in advancing_players]
                standings = advancing_players + non_advancing
                pass
            else:
                swiss_standings = self.get_standings(final_swiss)
                advancing_players = tour_round.advancing_players(swiss_standings)
                non_advancing = [
                    p for p in swiss_standings if p not in advancing_players
                ]
                # Whoever the cut left out holds no place, so ranks below every
                # player who holds one, also from a Swiss place inside the cut
                # (a player who dropped before the last Swiss round, or was
                # disabled before the cut). Later playoff rounds keep this order.
                # Until a pairing makes the cut, nobody is left out.
                left_out = (
                    set() if tour_round._cut is None else tour_round.cut_players
                )

                # Among each group, draws rank above losses, then Swiss order.
                standings_index = {
                    player: idx for idx, player in enumerate(swiss_standings)
                }
                non_advancing.sort(
                    key=lambda x: (
                        x in left_out,
                        0 if x.result(tour_round) == Player.EResult.DRAW else 1,
                        standings_index.get(x, len(swiss_standings)),
                    )
                )

                standings = advancing_players + non_advancing

            # TODO: Implement playoff standings
            pass

        Player.SORT_METHOD = method
        Player.SORT_ORDER = order
        return standings

    def get_standings_str(
        self,
        fields: list[StandingsExport.Field] | None = None,
        style: StandingsExport.Format | None = None,
        tour_round: Round | None = None,
        standings: list[Player] | None = None,
    ) -> str:
        """Generates a formatted string of the tournament standings.

        Args:
            fields: A list of StandingsExport.Field to include in the standings.
                Defaults to config.standings_export.fields.
            style: The desired output format (e.g., PLAIN, CSV, JSON).
                Defaults to config.standings_export.format.
            tour_round: The round for which to generate standings. Defaults to the current round.
            standings: Pre-calculated standings. If None, standings will be calculated.

        Returns:
            A string containing the formatted standings.

        Raises:
            ValueError: If an invalid style is provided.
        """
        # raise DeprecationWarning("get_standings_str is deprecated. Use get_standings instead.")
        if tour_round is None:
            tour_round = self.tour_round
        if standings is None:
            standings = self.get_standings(tour_round)
        if fields is None:
            fields = self.config.standings_export.fields
        if style is None:
            style = self.config.standings_export.format  # pyright: ignore[reportAttributeAccessIssue]

        # Create context with all available data
        context = TournamentContext(
            tour=self,
            tour_round=tour_round,
            standings=standings,
        )

        def value(f: StandingsExport.Field, p: Player) -> Any:
            if tour_round is None:
                if f == StandingsExport.Field.STANDING:
                    return standings.index(p) + 1
                if f == StandingsExport.Field.ID:
                    return p.uid.hex
                if f == StandingsExport.Field.NAME:
                    return p.display_name
                if f in (StandingsExport.Field.RECORD, StandingsExport.Field.SEAT_HISTORY):
                    return ""
                return 0
            info = StandingsExport.info[f]
            v = info.get(p, context)  # pyright: ignore[reportAny]
            return v if info.denom is None else v * info.denom

        lines = [[StandingsExport.info[f].name for f in fields]]
        lines += [
            [
                StandingsExport.info[f].format.format(value(f, p))
                for f in fields
            ]
            for p in standings
        ]
        # Scoring-specific tiebreaker columns follow the core fields.
        scoring = self.get_scoring_logic(self.config.scoring_logic)
        extra_columns = scoring.standings_columns(self, tour_round) if tour_round else []
        if extra_columns:
            lines[0] += [header for header, _ in extra_columns]
            for i, p in enumerate(standings):
                lines[i + 1] += [values.get(p.uid, "") for _, values in extra_columns]

        if style == StandingsExport.Format.PLAIN:
            col_len = [0] * len(lines[0])
            for col in range(len(lines[0])):
                for line in lines:
                    if len(line[col]) > col_len[col]:
                        col_len[col] = len(line[col])
            for line in lines:
                for col in range(len(lines[0])):
                    line[col] = line[col].ljust(col_len[col])
            # add new line at index 1
            lines.insert(1, ["-" * width for width in col_len])
            return "\n".join([" | ".join(line) for line in lines])
        elif style == StandingsExport.Format.CSV:
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerows(lines)
            return buf.getvalue()
        elif style == StandingsExport.Format.JSON:
            return json.dumps([dict(zip(lines[0], line)) for line in lines[1:]], indent=2)

        raise ValueError("Invalid style: {}".format(style))

    @staticmethod
    def send_request(api: str, data: dict[str, Any], headers: dict[str, str]) -> None:  # pyright: ignore[reportExplicitAny]
        """Sends a POST request to a specified API endpoint.

        Args:
            api: The API endpoint URL.
            data: The JSON data to send.
            headers: A dictionary of HTTP headers.
        """
        try:
            response = requests.post(api, json=data, headers=headers, timeout=10)
            if response.status_code == 200:
                Log.log("Data successfully sent to the server!")
            else:
                Log.log(f"Failed to send data. Status code: {response.status_code}")
        except Exception as e:
            Log.log(f"Error sending data: {e}", level=Log.Level.ERROR)

    def export_str(
        self,
        data: str,
        var_export_param: Any,  # pyright: ignore[reportExplicitAny, reportAny]
        target_type: StandingsExport.Target,
    ) -> None:
        """Exports a string of data to a specified target (file, web, console).

        Args:
            data: The string data to export.
            var_export_param: Parameter specific to the target type (e.g., file path, log level).
            target_type: The target for the export (FILE, WEB, CONSOLE).
        """
        if StandingsExport.Target.FILE == target_type:
            # A bare filename has no directory part; it goes to the CWD.
            if os.path.dirname(var_export_param):
                os.makedirs(os.path.dirname(var_export_param), exist_ok=True)
            with open(var_export_param, "w", encoding="utf-8") as f:
                f.writelines(data)

        if StandingsExport.Target.WEB == target_type:
            api = os.getenv("EXPORT_ONLINE_API_URL")
            key = os.getenv("EXPORT_ONLINE_API_KEY")
            if not key or not api:
                Log.log(
                    "Error: EXPORT_ONLINE_API_URL or EXPORT_ONLINE_API_KEY not set in the environment variables."
                )
                return
            tournament_id = os.getenv("TOURNAMENT_ID")
            url = f"{api}?tournamentId={tournament_id}"

            # Send as POST request to the Express app with authentication
            headers = {"x-api-key": key}
            request_data = {
                "title": "Tournament Update",
                "timestamp": f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "text": data,
                "tournament": self.serialize(),
            }

            thread = threading.Thread(
                target=self.send_request, args=(url, request_data, headers)
            )
            thread.start()

        if StandingsExport.Target.CONSOLE == target_type:
            if not isinstance(var_export_param, Log.Level):
                var_export_param = Log.Level.INFO
            Log.log(data, level=var_export_param)

    def serialize(self) -> dict[str, Any]:
        """Serializes the tournament state to a JSON-compatible dictionary.

        The serialization includes:
        - specific tournament configuration
        - list of players (including their state)
        - list of pods (including their state)
        - list of rounds (including pairings and results)

        All objects are cross-referenced by their unique IDs to maintain integrity upon restoration.

        Returns:
            dict: A dictionary representing the serialized tournament data.
        """

        data: dict[str, Any] = {}
        data["format_version"] = self.LOG_FORMAT_VERSION
        data["generator"] = {"name": "EDH_matchmaker", "version": __version__}
        data["created_at"] = self.created_at.isoformat()
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        data["uid"] = str(self.uid)
        data["config"] = self.config.serialize()
        data["players"] = list(p.serialize() for p in self.players)
        # data['dropped'] = [p.serialize() for p in self.dropped_players]
        # data['disabled'] = [str(p.uid) for p in self.disabled_players]
        data["rounds"] = [r.serialize() for r in self.rounds]
        return data

    @classmethod
    def inflate(cls, data: dict[str, Any]) -> ITournament:
        """Creates a Tournament instance from serialized data.

        This method reconstructs the entire tournament state, including players, rounds, and pods,
        linking them back together using their UUIDs.

        Args:
            data: A dictionary containing the serialized tournament data (as produced by `serialize`).

        Returns:
            Tournament: The reconstructed Tournament instance.
        """
        format_version = data.get("format_version", cls.LOG_FORMAT_VERSION)
        if format_version not in cls.KNOWN_FORMAT_VERSIONS:
            Log.log(
                f"Loading tournament log with unknown format_version "
                f"{format_version!r} (known: {sorted(cls.KNOWN_FORMAT_VERSIONS)}).",
                level=Log.Level.WARNING,
            )

        config = TournamentConfiguration.inflate(data["config"])
        cls.__validate_config_values(config)
        tour_uid = UUID(data["uid"])
        if tour_uid in Tournament.CACHE:
            tour = cast(Tournament, Tournament.CACHE[tour_uid])
            tour.PLAYER_CACHE.clear()
            tour.POD_CACHE.clear()
            tour.ROUND_CACHE.clear()
        else:
            tour = cls(config, tour_uid)
        # Older log files (before format_version existed) have no created_at;
        # __init__ already stamped tour.created_at with the load time, which
        # is the best available fallback.
        if "created_at" in data:
            tour.created_at = datetime.fromisoformat(data["created_at"])
        tour._players = {UUID(d_player["uid"]) for d_player in data["players"]}
        # tour._dropped = [UUID(d_player['uid']) for d_player in data['dropped']]
        # tour._disabled = [UUID(d_player['uid']) for d_player in data['disabled']]
        # tour._players.extend(tour._dropped)
        # tour._players.extend(tour._disabled)
        # Load disabled players (backward compatible: may not exist in old saves)
        # if 'disabled' in data:
        #    tour._disabled = {UUID(uid) for uid in data['disabled']}
        for d_player in data["players"]:
            Player.inflate(tour, d_player)
        # for d_player in data['dropped']:
        #    Player.inflate(tour, d_player)
        tour._rounds = [UUID(d_round["uid"]) for d_round in data["rounds"]]
        tour._round = None
        for _, d_round in tqdm(enumerate(data["rounds"]), desc="Inflating rounds"):
            r = Round.inflate(tour, d_round)
            tour._round = r.uid
        return tour


class Player(IPlayer):
    """
    Represents a player in the tournament.

    Attributes:
        SORT_METHOD (SortMethod): The method used for sorting players (ID, Name, Rank).
        SORT_ORDER (SortOrder): The order used for sorting (Ascending, Descending).
        CACHE (dict[UUID, Player]): Global cache of player instances.
    """

    SORT_METHOD: SortMethod = SortMethod.ID
    SORT_ORDER: SortOrder = SortOrder.ASCENDING
    FORMATTING = ["-p"]

    def __init__(
        self,
        tour: Tournament,
        name: str,
        uid: UUID | None = None,
        decklist: str | None = None,
    ):
        """Initializes a new Player instance.

        Args:
            tour: The tournament the player belongs to.
            name: The name of the player.
            uid: The unique identifier for the player. If None, a new UUID is generated.
            decklist: Optional URL or string representing the player's decklist.
        """
        self._tour = tour.uid
        super().__init__(uid=uid)
        self.name = name
        self.decklist = decklist
        self.CACHE[self.uid] = self
        self._pod_id: UUID | None = None  # Direct reference to current pod
        self.table_preference: list[int] = []

    @property
    def display_name(self) -> str:
        """The name for human-facing output: the stored name, plus a short
        UUID suffix when another player in the tournament shares it."""
        if any(
            p.name == self.name and p is not self for p in self.tour.players
        ):
            return f"{self.name} #{self.uid.hex[:4]}"
        return self.name

    # ACTIONS
    def set_result(self, tour_round: Round, result: Player.EResult) -> None:
        """Sets the result for the player in a specific round.

        Args:
            tour_round: The round where the result occurred.
            result: The result to set (WIN, LOSS, DRAW, BYE).
        """
        tour_round.set_result(self, result)

    def set_table_preference(self, table_preference: list[int]) -> None:
        self.table_preference = table_preference

    # QUERIES

    def pod(self, tour_round: Round) -> Pod | None:
        if tour_round is None:
            return None
        return tour_round.get_location(self)

    def result(self, tour_round: Round | None) -> Player.EResult:
        """Retrieves the player's result for a specific round.

        Args:
            tour_round: The round to query.

        Returns:
            Player.EResult: The result (WIN, LOSS, DRAW, BYE, PENDING).
        """
        if tour_round is None:
            return Player.EResult.PENDING
        if self.uid in tour_round._byes:
            return Player.EResult.BYE
        if self.uid in tour_round._game_loss:
            return Player.EResult.LOSS
        pod = self.pod(tour_round)
        if pod and len(pod._result) > 0:
            if self.uid in pod._result:
                if len(pod._result) == 1:
                    return Player.EResult.WIN
                return Player.EResult.DRAW
            else:
                return Player.EResult.LOSS

        return Player.EResult.PENDING

    def rating(
        self,
        tour_round: Round | None,
        ratings: Mapping[Any, float] | None = None,
    ) -> float:
        """Calculates the player's rating (win percentage) up to a specific round.

        Args:
            tour_round: The round up to which to calculate rating. If None, uses current round.
            ratings: Optional precomputed full-field rating map (uid -> rating).
                get_standings computes it once and passes it down so the whole
                sort does not recompute the field once per player.

        Returns:
            float: The rating as a decimal (0.0 to 1.0).
        """
        if tour_round is None:
            return 0
        if ratings is not None:
            return ratings.get(self.uid, 0)
        return self.tour.rating(self, tour_round)

    @override
    def pods(self, tour_round: IRound | None = None) -> list[IPod | Player.ELocation]:
        """Retrieves all pods or locations the player has been assigned to.

        Args:
            tour_round: The round up to which to include pods.

        Returns:
            list[Pod|Player.ELocation]: A list of pods or location markers (e.g. BYE).
        """
        if tour_round is None:
            tour_round = self.tour.tour_round
        pods: list[Pod | Player.ELocation] = [None for _ in range(tour_round.seq + 1)]  # type: ignore
        tour_rounds = self.tour.rounds

        for i, itr_round in enumerate(tour_rounds):
            pod = itr_round.get_location(self)
            if pod == None:
                pods[i] = itr_round.get_location_type(self)
            else:
                pods[i] = pod
            if itr_round == tour_round:
                break
        return pods

    @override
    def played(self, tour_round: IRound | None = None) -> list[IPlayer]:
        """Retrieves a list of unique opponents played against in completed pods.

        Args:
            tour_round: The round up to which to check.

        Returns:
            list[Player]: A list of unique opponents.
        """
        if tour_round is None:
            tour_round = self.tour.tour_round
        players = set()
        for p in self.pods(tour_round):
            if isinstance(p, Pod) and p.done:
                players.update(p.players)
        if players:
            players.discard(self)
        return list(players)

    def games(self, tour_round: Round | None = None):
        """Retrieves all completed games (pods) excluding byes and other non-game locations.

        Args:
            tour_round: The round up to which to check.

        Returns:
            list[Pod]: A list of actual completed game pods.
        """
        if tour_round is None:
            tour_round = self.tour.tour_round
        return [p for p in self.pods(tour_round) if isinstance(p, Pod) and p.done]

    def byes(self, tour_round: Round | None = None):
        """Counts the number of byes received.

        Args:
            tour_round: The round up to which to count.

        Returns:
            int: The number of byes.
        """
        if tour_round is None:
            tour_round = self.tour.tour_round
        return len([p for p in self.record(tour_round) if p is Player.EResult.BYE])

    def wins(self, tour_round: Round | None = None):
        """Counts the number of wins.

        Args:
            tour_round: The round up to which to count.

        Returns:
            int: The number of wins.
        """
        if tour_round is None:
            tour_round = self.tour.tour_round
        return len(
            [
                p
                for p in self.games(tour_round)
                if p.result_type == Pod.EResult.WIN and self.uid in p._result
            ]
        )

    def draws(self, tour_round: Round | None = None):
        """Counts the number of draws.

        Args:
            tour_round: The round up to which to count.

        Returns:
            int: The number of draws.
        """
        if tour_round is None:
            tour_round = self.tour.tour_round
        return len(
            [
                p
                for p in self.games(tour_round)
                if p.result_type == Pod.EResult.DRAW and self.uid in p._result
            ]
        )

    def losses(self, tour_round: Round | None = None):
        """Counts the number of losses.

        Args:
            tour_round: The round up to which to count.

        Returns:
            int: The number of losses.
        """
        if tour_round is None:
            tour_round = self.tour.tour_round
        return len(
            [
                p
                for p in self.games(tour_round)
                if p.result_type != Pod.EResult.PENDING and self.uid not in p._result
            ]
        )

    def record(self, tour_round: Round | None = None) -> list[Player.EResult]:
        """Retrieves the full history of results.

        Args:
            tour_round: The round up to which to retrieve the record.

        Returns:
            list[Player.EResult]: A chronological list of results.
        """
        seq = list()
        if tour_round is None:
            tour_round = self.tour.tour_round
        pods: list[Pod | Player.ELocation] = []
        for i, p in enumerate(self.pods(tour_round)):
            # if i < tour_round.seq:
            pods.append(p)
        for pod in pods:
            if pod == Player.ELocation.BYE:
                seq.append(Player.EResult.BYE)
            elif pod == Player.ELocation.GAME_LOSS:
                seq.append(Player.EResult.LOSS)
            elif isinstance(pod, Pod):
                if pod.result_type != Pod.EResult.PENDING:
                    if pod.result_type == Pod.EResult.WIN and self.uid in pod._result:
                        seq.append(Player.EResult.WIN)
                    elif (
                        pod.result_type == Pod.EResult.DRAW and self.uid in pod._result
                    ):
                        seq.append(Player.EResult.DRAW)
                    else:
                        seq.append(Player.EResult.LOSS)
                else:
                    seq.append(Player.EResult.PENDING)
        return seq

    def seat_history(self, tour_round: Round | None = None) -> str:
        """Generates a string representation of the player's seat history.

        Format: "seat/pod_size" for each round.

        Args:
            tour_round: The round up to which to generate history.

        Returns:
            str: The seat history string.
        """
        if tour_round is None:
            tour_round = self.tour.tour_round
        pods = self.pods(tour_round)
        if sum([1 for p in pods if isinstance(p, Pod) and p.done]) == 0:
            return "N/A"
        ret_str = " ".join(
            [
                "{}/{}".format(
                    ([x.uid for x in p.players]).index(self.uid) + 1, len(p.players)
                )
                if isinstance(p, Pod)
                else "N/A"
                for p in pods
            ]
        )
        return ret_str

    def pointrate(
        self,
        tour_round: Round | None = None,
        ratings: Mapping[Any, float] | None = None,
    ) -> float:
        """Calculates the point rate (actual points / maximum possible points).

        Args:
            tour_round: The round up to which to calculate.
            ratings: Optional precomputed full-field rating map, forwarded to
                rating() (see Player.rating).

        Returns:
            float: The point rate.
        """
        if len(self.games(tour_round)) == 0:
            return 0
        if tour_round is None:
            tour_round = self.tour.tour_round
        scoring_logic = self.tour.get_scoring_logic(self.tour.config.scoring_logic)
        return self.rating(tour_round, ratings) / scoring_logic.pointrate_denominator(
            tour_round
        )

    def location(self, tour_round: Round | None = None) -> Player.ELocation:
        if tour_round is None:
            tour_round = self.tour.tour_round
        return tour_round.get_location_type(self)

    def players_beaten(self, tour_round: Round | None = None) -> list[Player]:
        if tour_round is None:
            tour_round = self.tour.tour_round
        players = set()
        games = self.games(tour_round)
        for pod in games:
            if pod.result_type == Pod.EResult.WIN and self.uid in pod._result:
                players.update(pod.players)

        players.discard(self)
        return list(players)

    def average_seat(self, rounds: list[Round]) -> np.float64:
        """
        Expressed in percentage.
        In a 4 pod game:
            seat 0: 100%
            seat 1: 66.66%
            seat 2: 33.33%
            seat 3: 0%
        In a 3 pod game:
            seat 0: 100%
            seat 1: 50%
            seat 2: 0%

        Higher percentage means better seats, statistically.
        In subsequent matching attempts, these will get lower priority on early seats.

        We are now using a weighted average of all the pods the player has been in.
        Weights are based on CommanderConfiguration.global_wr_seats
        """
        pods = [
            self.pod(round)
            for round in rounds
            if self.pod(round) is not None and self.pod(round).done
        ]
        if not pods:
            return np.float64(0.5)
        n_pods = len([p for p in pods if isinstance(p, Pod)])
        if n_pods == 0:
            return np.float64(0.5)
        score = 0
        for pod in pods:
            if isinstance(pod, Pod):
                index = ([x.uid for x in pod.players]).index(self.uid)
                if index == 0:
                    score += 1
                elif index == len(pod) - 1:
                    continue
                else:
                    # Middle seats exist only in 3+ player pods, i.e.
                    # Commander - see CommanderConfiguration.
                    wr_seats: Sequence[float] = getattr(
                        self.tour.config, "global_wr_seats"
                    )
                    rates = list(wr_seats[0 : len(pod)])
                    # Pods larger than the configured seats (e.g. 6) reuse
                    # the last seat rate for the extra middle seats.
                    rates += rates[-1:] * (len(pod) - 1 - len(rates))
                    norm_scale = 1 - (np.cumsum(rates) - rates[0]) / (
                        np.sum(rates) - rates[0]
                    )
                    score += norm_scale[index]
        return np.float64(score / n_pods)

    def standing(
        self, tour_round: Round | None = None, standings: list[Player] | None = None
    ) -> int:
        if tour_round is None:
            tour_round = self.tour.tour_round
        if standings is None:
            standings = self.tour.get_standings(tour_round)
        if self not in standings:
            return -1
        return standings.index(self) + 1

    def not_played(self, tour_round: Round | None = None) -> list[Player]:
        if tour_round is None:
            tour_round = self.tour.tour_round
        return list(
            set(self.tour.tour_round.active_players) - set(self.played(tour_round))
        )

    def opponent_pointrate(
        self,
        tour_round: Round | None = None,
        ratings: Mapping[Any, float] | None = None,
    ):
        if not self.played(tour_round):
            return 0
        oppwr = [opp.pointrate(tour_round, ratings) for opp in self.played(tour_round)]
        return sum(oppwr) / len(oppwr)

    # PROPERTIES

    @property
    def CACHE(self) -> dict[UUID, Player]:
        return self.tour.PLAYER_CACHE

    @property
    def tour(self) -> Tournament:
        return Tournament.get(self._tour)

    @tour.setter
    def tour(self, tour: Tournament):
        self._tour = tour.uid

    # STATICMETHOD

    @staticmethod
    def get(tour: Tournament, uid: UUID):
        return tour.PLAYER_CACHE[uid]

    def seated(self, tour_round: Round | None = None) -> bool:
        if tour_round is None:
            tour_round = self.tour.tour_round
        return tour_round.get_location(self) is not None

    @staticmethod
    def fmt_record(record: list[Player.EResult]) -> str:
        return "".join(
            [
                {
                    Player.EResult.WIN: "W",
                    Player.EResult.LOSS: "L",
                    Player.EResult.DRAW: "D",
                    Player.EResult.BYE: "B",
                    Player.EResult.PENDING: "_",
                }[r]
                for r in record
            ]
        )

    def __gt__(
        self,
        other: Player,
        tour_round: Round | None = None,
        context: TournamentContext | None = None,
    ) -> bool:
        b = False
        if self.SORT_METHOD == SortMethod.ID:
            b = self.uid > other.uid
        elif self.SORT_METHOD == SortMethod.NAME:
            b = self.name > other.name
        elif self.SORT_METHOD == SortMethod.RANK:
            if tour_round is None:
                tour_round = self.tour.tour_round
            if context is None:
                context = TournamentContext(
                    self.tour, tour_round, self.tour.get_standings(tour_round)
                )
            # Use index in standings to match the exact order provided in context.standings
            # standings[0] is best player, standings[-1] is worst player
            self_idx = context.standings.index(self)
            other_idx = context.standings.index(other)

            b = self_idx > other_idx

        return bool(b)

    def __lt__(
        self,
        other: Player,
        tour_round: Round | None = None,
        context: TournamentContext | None = None,
    ) -> bool:
        b = False
        if self.SORT_METHOD == SortMethod.ID:
            b = self.uid < other.uid
        elif self.SORT_METHOD == SortMethod.NAME:
            b = self.name < other.name
        elif self.SORT_METHOD == SortMethod.RANK:
            if tour_round is None:
                tour_round = self.tour.tour_round
            if context is None:
                context = TournamentContext(
                    self.tour, tour_round, self.tour.get_standings(tour_round)
                )
            # Use index in standings to match the exact order provided in context.standings
            # standings[0] is best player, standings[-1] is worst player
            self_idx = context.standings.index(self)
            other_idx = context.standings.index(other)

            b = self_idx < other_idx

        return bool(b)

    @override
    def __repr__(self, tokens=None, context: TournamentContext | None = None):
        if self.tour.tour_round is None or len(self.tour.tour_round.active_players) == 0:
            return ""
        if not tokens:
            tokens = self.FORMATTING
        parser_player = argparse.ArgumentParser()

        parser_player.add_argument(
            "-n", "--standi[n]g", dest="standing", action="store_true"
        )
        parser_player.add_argument("-i", "--id", dest="id", action="store_true")
        parser_player.add_argument("-w", "--win", dest="w", action="store_true")
        parser_player.add_argument(
            "-o", "--opponentwin", dest="ow", action="store_true"
        )
        parser_player.add_argument("-p", "--points", dest="p", action="store_true")
        parser_player.add_argument("-a", "--winr[a]te", dest="wr", action="store_true")
        parser_player.add_argument("-u", "--unique", dest="u", action="store_true")
        parser_player.add_argument(
            "-s", "--average_seat", dest="s", action="store_true"
        )
        parser_player.add_argument("-l", "--pod", dest="pod", action="store_true")
        parser_player.add_argument(
            "-r",
            "--round",
            dest="round",
            type=int,
            default=self.tour.tour_round.seq if self.tour.tour_round else 0,
        )
        """parser_player.add_argument(
            '-s', '--spaces',
            dest='spaces', type=int, default=0)"""
        # parser.add_argument('-n', '--notplayed',    dest='np', action='store_true')

        args, _ = parser_player.parse_known_args(tokens)

        fields = list()

        tsize = int(
            math.floor(math.log10(len(self.tour.tour_round.active_players))) + 1
        )
        if context is None:
            pname_size = max(
                len(p.display_name) for p in self.tour.tour_round.active_players
            )
        else:
            pname_size = context.name_width

        tour_round = self.tour.rounds[args.round]
        if context is None:
            standings = self.tour.get_standings(tour_round)
        else:
            standings = context.standings
        if args.standing:
            fields.append("#{:>{}}".format(self.standing(tour_round, standings), tsize))
        if args.id:
            fields.append(
                "[{:>{}}] {}".format(self.uid, tsize, self.display_name.ljust(pname_size))
            )
        else:
            fields.append(self.display_name.ljust(pname_size))

        if args.pod and len(tour_round.pods) > 0:
            max_pod_id = len(str(len(tour_round.pods)))  # tables are 1..N
            pod = self.pod(tour_round)
            player_result = self.result(self.tour.tour_round)
            if self in self.tour.tour_round.dropped_players:
                fields.append("Drop".ljust(max_pod_id + 4))
            elif pod:
                # find number of digits in max pod id
                fields.append(
                    "{}".format(
                        f"P{str(pod.table).zfill(max_pod_id)}/S{pod.players.index(self)}"
                        if pod
                        else ""
                    )
                )
            elif player_result == Player.EResult.LOSS:
                fields.append("Loss".ljust(max_pod_id + 4))
            elif player_result == Player.EResult.BYE:
                fields.append("Bye".ljust(max_pod_id + 4))
            else:
                fields.append("".ljust(max_pod_id + 4))
        if args.p:
            fields.append("rating: {}".format(self.rating(self.tour.tour_round)))
        if args.w:
            fields.append("w: {}".format(self.wins(tour_round)))
        if args.ow:
            fields.append("o.wr.: {:.2f}".format(self.opponent_pointrate(tour_round)))
        if args.u:
            fields.append("uniq: {}".format(len(self.played(tour_round))))
        if args.s:
            fields.append(
                "seat: {:02.00f}%".format(
                    self.average_seat(
                        [r for r in self.tour.rounds if r.seq <= args.round]
                    )
                    * 100
                )
            )
        # if args.np:
        #    fields.append(''.format())
        # OUTPUT_BUFFER.append('\t{}'.format(' | '.join(fields)))

        return " | ".join(fields)

    def serialize(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            #'tour': str(self._tour),
            "uid": str(self.uid),
            "name": self.name,
        }
        if self.decklist is not None:
            data["decklist"] = self.decklist
        return data

    @classmethod
    def inflate(cls, tour: Tournament, data: dict[str, Any]) -> Player:
        # assert tour.uid == UUID(data['tour'])
        uid = UUID(data["uid"])
        if uid in tour.PLAYER_CACHE:
            player = tour.PLAYER_CACHE[uid]
            player.name = data["name"]
            player.decklist = data.get("decklist")
            return player
        return cls(tour, data["name"], uid, data.get("decklist"))


class Pod(IPod):
    """
    Represents a single pod (table) in a round.

    Attributes:
        table (int): The table number.
        cap (int): The capacity of the pod (maximum number of players).
        _players (list[UUID]): List of player UUIDs in the pod.
    """

    def __init__(self, tour_round: Round, table: int, cap=0, uid: UUID | None = None):
        """Initializes a new Pod instance.

        Args:
            tour_round: The round the pod belongs to.
            table: The table number.
            cap: The player capacity of the pod.
            uid: Optional UUID.
        """
        self._tour = tour_round._tour
        self._round = tour_round.uid
        super().__init__(uid=uid)
        self.cap: int = cap
        self._players: list[UUID] = list()
        # The pod's whole-match report, in play order. Validated and
        # replaced as a unit by record_result - see IRuleset.validate_report.
        self._games: list[IGameResult] = list()
        # self._players: list[UUID] = list() #TODO: make references to players

    @property
    def table(self) -> int:
        """Returns the table number of the pod.
        The table number is determined by the pod's index in the round's pod list (+1).
        """
        try:
            return self.tour_round._pods.index(self.uid) + 1
        except ValueError:
            return -1

    @property
    def CACHE(self) -> dict[UUID, Pod]:
        return self.tour.POD_CACHE

    @staticmethod
    def get(tour: Tournament, uid: UUID) -> Pod:
        return tour.POD_CACHE[uid]

    @property
    def games(self) -> tuple[IGameResult, ...]:
        """This pod's whole-match report, in play order."""
        return tuple(self._games)

    def record_result(self, games: list[IGameResult]) -> None:
        """Validates and replaces this pod's whole match report.

        A new report always replaces any earlier one - see
        IRuleset.validate_report and docs/tournament-log-spec.md, "Match
        report".

        Args:
            games: The match's complete list of games, in play order.

        Raises:
            ValueError: If games is not a valid report for this pod, per
                this tournament's ruleset.
        """
        self.tour.ruleset.validate_report(self, games)
        self._games = list(games)

    def remove_result(self, player: Player):
        """Strips a player from every recorded game; drops any game entry
        that becomes empty as a result."""
        new_games: list[IGameResult] = []
        for game in self._games:
            winners = game.winners - {player.uid}
            if winners:
                scores = (
                    None
                    if game.scores is None
                    else tuple(kv for kv in game.scores if kv[0] != player.uid)
                )
                new_games.append(replace(game, winners=winners, scores=scores))
        self._games = new_games

    def reset_result(self):
        """Clears the pod's entire game history, reopening the match."""
        self._games.clear()

    @property
    def result(self) -> set[Player]:
        """Retrieves the players involved in the result of the pod (e.g., winners or drawers).

        Returns:
            set[Player]: A set of players.
        """
        return {Player.get(self.tour, x) for x in self._result}

    @property
    def _result(self) -> frozenset[UUID]:
        """Derived match-level outcome (empty=pending, one UID=won, two-or-
        more=drew), computed by the ruleset from the whole-match report -
        kept so every existing reader of pod._result keeps working
        unchanged. Only calls into the ruleset once games exist - see
        IRuleset.match_winners."""
        if not self._games:
            return frozenset()
        return self.tour.ruleset.match_winners(self)

    @property
    def result_type(self) -> Pod.EResult:
        winners = self._result
        if not winners:
            return Pod.EResult.PENDING
        return Pod.EResult.WIN if len(winners) == 1 else Pod.EResult.DRAW

    @property
    def done(self) -> bool:
        return self.result_type != Pod.EResult.PENDING

    @property
    def walkover(self) -> bool:
        """Whether the engine gave this result, not a report (see
        Round._award_walkovers)."""
        return any(g.walkover for g in self._games)

    @property
    def tour(self) -> Tournament:
        return Tournament.get(self._tour)

    @tour.setter
    def tour(self, tour: Tournament):
        self._tour = tour.uid

    @property
    def tour_round(self) -> Round:
        return Round.get(self.tour, self._round)

    @property
    def players(self) -> list[Player]:
        """Returns the list of players in the pod."""
        return [Player.get(self.tour, x) for x in self._players]

    @override
    def add_player(self, player: Player, manual=False, player_pod_map=None) -> bool:
        """Adds a player to the pod.

        Args:
            player: The player to add.
            manual: If True, allows exceeding the pod's capacity.
            player_pod_map: Optional map to update player locations (internal use).

        Returns:
            bool: True if the player was added, False otherwise (e.g., if full and not manual).
        """
        if len(self) >= self.cap and self.cap and not manual:
            return False
        if pod := player.pod(self.tour_round):
            pod.remove_player(player)
        self.tour_round._byes.discard(player.uid)
        self._players.append(player.uid)
        self.tour_round.player_locations_map[player.uid] = self
        # player.location = Player.ELocation.SEATED
        # player.pod = self  # Update player's pod reference
        return True

    def remove_player(self, player: Player, cleanup=True) -> Player | None:
        try:
            idx = self._players.index(player.uid)
        except ValueError:
            return None
        p = Player.get(self.tour, self._players.pop(idx))

        self.remove_result(player)
        del self.tour_round.player_locations_map[player.uid]
        # player.location = Player.ELocation.UNASSIGNED
        # player.pod = None  # Clear player's pod reference
        if len(self) == 0 and cleanup:
            self.tour_round.remove_pod(self)
        return player

    @property
    def average_seat(self) -> float:
        return np.average(
            [p.average_seat(self.tour.ended_rounds) for p in self.players]
        ).astype(float)

    @property
    def balance(self) -> np.ndarray:
        """
        Returns a list of count of players above 50% average seat and below 50% average seat
        """
        return np.array(
            [
                sum(
                    [1 for p in self.players if p.average_seat(self.tour.rounds) > 0.5]
                ),
                sum(
                    [1 for p in self.players if p.average_seat(self.tour.rounds) < 0.5]
                ),
            ]
        )

    @override
    def auto_assign_seats(self):
        """Assigns seats to players in the pod.

        Seat assignment attempts to balance seating positions based on players' history,
        giving preference to players who have had poor seat variance in the past.
        """
        # Average seating positions
        average_positions = [
            p.average_seat(self.tour.ended_rounds) for p in self.players
        ]
        n = len(average_positions)

        # partially sort players based on seating positions
        # those that have same average_seat should be randomly ordered
        seat_assignment = [0] * n
        for i in range(n):
            seat_assignment[i] = (
                sum([1 for x in average_positions if x < average_positions[i]]) + 1
            )
        # randomize players with same average_seat
        rng = self.tour_round.rng("seats", self.table)
        seat_assignment = [x + rng.random() for x in seat_assignment]
        # sort players based on seat assignment
        self._players[:] = np.take(self._players, np.argsort(seat_assignment))  # pyright: ignore[reportCallIssue, reportArgumentType]

        pass

    def reorder_players(self, order: list[int]) -> None:
        """Reorders the players in the pod.
        Passing range(len(self._players)) will result no change in the order.
        Passing [0, 1, 2, 3] will result no change in the order.
        Passing [3, 2, 1, 0] will reverse the order of the players.

        Args:
            order: A list of integers representing the new order of the players.
        """
        if len(order) != len(self._players):
            raise ValueError("Order must have the same length as the number of players")
        if any([x not in range(len(self._players)) for x in order]):
            raise ValueError("Order must contain all integers from 0 to n-1")
        if len(set(order)) != len(order):
            raise ValueError("Order must not contain duplicate integers")

        self._players[:] = np.take(self._players, order)

    def clear(self):
        """Clears the pod of all players.
        This method is called by the round when the pod is removed.
        """
        players = [p for p in self.players]
        for p in players:
            self.remove_player(p, cleanup=False)
        # self.players.clear()

    @property
    def name(self):
        """Returns the name of the pod.
        The name of the pod is "Pod {}".format(self.table).
        """
        return "Pod {}".format(self.table)

    @override
    def __repr__(self, context: TournamentContext | None = None):
        if not self.players:
            maxlen = 0
        else:
            maxlen = max([len(p.display_name) for p in self.players])
        # Middle seats need Commander's global_wr_seats (Player.average_seat);
        # games without it (Catan) show no seat average.
        seat = (
            ["-s"]
            if self.cap <= 2 or hasattr(self.tour.config, "global_wr_seats")
            else []
        )
        ret = "Pod {} with {}/{} players:\n\t{}".format(
            self.table,
            len(self),
            self.cap,
            "\n\t".join(
                [
                    "[{}] {}\t".format(
                        " "
                        if not self._result
                        else "W"
                        if self.result_type == Pod.EResult.WIN and p.uid in self._result
                        else "D"
                        if self.result_type == Pod.EResult.DRAW
                        and p.uid in self._result
                        else "L",
                        p.__repr__([*seat, str(maxlen), "-p"], context=context),
                    )
                    for _, p in zip(range(1, len(self) + 1), self.players)
                ]
            ),
        )
        return ret

    def serialize(self) -> dict[str, Any]:
        return {
            "uid": str(self.uid),
            "tour_round": str(self._round),
            "table": self.table,
            "cap": self.cap,
            "result": sorted([str(p) for p in self._result]),
            "games": [self._serialize_game(g) for g in self._games],
            "players": [str(p) for p in self._players],
        }

    @staticmethod
    def _serialize_game(g: IGameResult) -> dict[str, Any]:
        out: dict[str, Any] = {"winners": sorted(str(u) for u in g.winners)}
        if g.scores is not None:
            out["scores"] = [[str(u), v] for u, v in g.scores]
        if g.walkover:
            out["walkover"] = True
        return out

    @classmethod
    def inflate(cls, tour_round: Round, data: dict[str, Any]) -> Pod:
        assert tour_round.uid == UUID(data["tour_round"])
        uid = UUID(data["uid"])
        if uid in tour_round.tour.POD_CACHE:
            pod = tour_round.tour.POD_CACHE[uid]
        else:
            pod = cls(tour_round, data["table"], data["cap"], uid)
        pod._players = [UUID(x) for x in data["players"]]
        games = data.get("games")
        if games is not None:
            # A game entry is either {"winners": [...]} (this format) or a
            # bare UID array (an unreleased branch's format) - accept both.
            pod._games = [
                IGameResult(
                    frozenset(
                        UUID(x) for x in (g["winners"] if isinstance(g, dict) else g)
                    ),
                    (
                        tuple((UUID(u), v) for u, v in g["scores"])
                        if isinstance(g, dict) and g.get("scores") is not None
                        else None
                    ),
                    isinstance(g, dict) and g.get("walkover", False),
                )
                for g in games
            ]
        else:
            # Pre-"games" files: treat the legacy single "result" as this
            # pod's one game - reproduces old files' behavior exactly, since
            # this ruleset's report is always a single game absent
            # per-round overrides (never present in a pre-"games" file).
            legacy = frozenset(UUID(x) for x in data["result"])
            pod._games = [IGameResult(legacy)] if legacy else []
        return pod


class Round(IRound):
    """
    Represents a single round in the tournament.

    Attributes:
        seq (int): The sequence number of the round (0-indexed).
        stage (Stage): The stage of the round (Swiss, Top X).
        logic (IPairingLogic): The pairing logic used for this round.
        CACHE (dict[UUID, Round]): Global cache of round instances.
    """

    class Stage(Enum):
        SWISS = 0
        TOP_2 = 2
        TOP_4 = 4
        TOP_7 = 7
        TOP_8 = 8
        TOP_10 = 10
        TOP_13 = 13
        TOP_16 = 16
        TOP_40 = 40

        @staticmethod
        def is_playoff(stage: Round.Stage) -> bool:
            return stage != Round.Stage.SWISS

    def __init__(
        self,
        # Required
        tour: Tournament,
        seq: int,
        stage: Stage,
        pairing_logic: IPairingLogic,
        # Optional
        uid: UUID | None = None,
        dropped: set[UUID] | None = None,
        disabled: set[UUID] | None = None,
        byes: set[UUID] | None = None,
        game_loss: set[UUID] | None = None,
        seed: int | None = None,
    ):
        """Initializes a new Round instance.

        Args:
            tour: The tournament the round belongs to.
            seq: The sequence number of the round.
            stage: The stage of the round (e.g., Swiss, Top 4).
            pairing_logic: The logic used for pairing players in this round.
            uid: Optional UUID.
            dropped: Optional set of dropped player UUIDs; the round keeps a
                copy, so a later drop does not change an earlier round.
            disabled: Optional set of disabled player UUIDs, copied likewise.
            byes: Optional set of player UUIDs who have byes.
            game_loss: Optional set of player UUIDs who have game losses.
            seed: The seed this round is paired with, if known (see
                `create_pairings`).
        """
        self._tour: UUID = tour.uid
        super().__init__(uid=uid)
        self.tour.ROUND_CACHE[self.uid] = self
        self.seq: int = seq
        self.stage: Round.Stage = stage
        self.seed: int | None = seed
        # The seat rule that seated this round; None if none did, or the
        # ruleset has none (see the seat_rule ruleset param).
        self.seat_rule: str | None = None
        # The engine commit that paired this round; None if not known.
        self.engine_commit: str | None = None
        # Round 1 of a fixed schedule: the player with each number in it, None
        # for the bye. Every round is paired from this, not from round 1's pods.
        self.schedule: list[UUID | None] | None = None
        self._digest: str | None = None  # input_digest() while pairing

        self._pods: list[UUID] = list()

        self._logic = pairing_logic.name
        self._byes: set[UUID] = set() if byes is None else byes
        self._game_loss: set[UUID] = set() if game_loss is None else game_loss
        self._dropped: set[UUID] = set(dropped or ())
        # Out before this round's own cut: by an earlier cut, or by hand.
        self._disabled_before_cut: set[UUID] = set(disabled or ())
        # Everyone the cut left out, also if already disabled or dropped then;
        # None until a pairing makes the cut.
        self._cut: set[UUID] | None = None

        self.player_locations_map: dict[UUID, Pod] = {}

    def refresh_player_location_map(self):
        self.player_locations_map.clear()
        for pod in self.pods:
            for player in pod.players:
                self.player_locations_map[player.uid] = pod

    def get_location(self, player: Player) -> Pod | None:
        return self.player_locations_map.get(player.uid, None)

    def get_location_type(self, player: Player) -> Player.ELocation:
        if player.uid in self._game_loss:
            return Player.ELocation.GAME_LOSS
        if player.uid in self._byes:
            return Player.ELocation.BYE
        if player.uid in self.player_locations_map:
            return Player.ELocation.SEATED
        return Player.ELocation.UNASSIGNED

    @property
    def byes(self) -> set[Player]:
        return set(Player.get(self.tour, x) for x in self._byes)

    @property
    def game_loss(self) -> list[Player]:
        return [Player.get(self.tour, x) for x in self._game_loss]

    @property
    def CACHE(self) -> dict[UUID, Round]:
        return self.tour.ROUND_CACHE

    @staticmethod
    def get(tour: Tournament, uid: UUID) -> Round:
        return tour.ROUND_CACHE[uid]

    @property
    def logic(self) -> IPairingLogic:
        return self.tour.get_pairing_logic(self._logic)

    @logic.setter
    def logic(self, logic: IPairingLogic):
        self._logic = logic.name

    @property
    def players(self) -> set[Player]:
        return self.tour.players

    @property
    def active_players(self) -> set[Player]:
        return {
            Player.get(self.tour, x)
            for x in self.tour._players - self._dropped - self._disabled
        }

    def _enlisted(self, uids: set[UUID]) -> set[Player]:
        """The players with these uids, without any since deleted from the
        tournament: an earlier round's record can still name one."""
        return {Player.get(self.tour, x) for x in uids & self.tour._players}

    @property
    def dropped_players(self) -> set[Player]:
        return self._enlisted(self._dropped)

    @property
    def _disabled(self) -> set[UUID]:
        return (self._disabled_before_cut | (self._cut or set())) - self._dropped

    @property
    def disabled_players(self) -> set[Player]:
        return self._enlisted(self._disabled)

    @property
    def cut_players(self) -> set[Player]:
        """Everyone left out when this round's cut was made, also if they had
        already dropped; the disabled players if no cut is recorded."""
        return self._enlisted(self._disabled if self._cut is None else self._cut)

    @property
    def _cut_stands(self) -> bool:
        """Whether the cut is final: while a playoff round has pods, or only
        byes, nobody below it returns."""
        return self.stage != Round.Stage.SWISS and (
            bool(self._pods) or (bool(self._byes) and self._paired_without_pods)
        )

    @property
    def _paired_without_pods(self) -> bool:
        """Whether this is a playoff round whose cut is made and needs no table:
        each finalist has a bye or is out. A late player is no finalist."""
        return (
            self.stage != Round.Stage.SWISS
            and not self._pods
            and self._cut is not None
            and not any(self._played_before(p) for p in self.unassigned)
        )

    @property
    def pods(self) -> list[Pod]:
        return [Pod.get(self.tour, x) for x in self._pods]

    @property
    def tour(self) -> Tournament:
        return Tournament.get(self._tour)

    @property
    def cuts_field(self) -> bool:
        """Whether pairing this round first disables the players it cuts (a
        playoff round, or a ruleset with Swiss eliminations)."""
        return (
            self.stage != Round.Stage.SWISS
            or type(self.tour.ruleset).swiss_eliminations
            is not IRuleset.swiss_eliminations
        )

    @property
    def done(self):
        """Checks if the round is completed.

        A round is considered done if all pods within it have reported results
        (i.e., no pending pods remain). A playoff round whose remaining
        finalists all have byes is done once the round before it is. A round
        robin round of byes only is done once every active player is assigned.

        Returns:
            bool: True if the round is done, False otherwise.
        """
        if len(self._pods) == 0:
            if self.logic.FIXED_SCHEDULE:
                # Every remaining scheduled opponent may have dropped.
                return bool(self._byes) and self.all_players_assigned
            return (
                self._paired_without_pods
                and bool(self._byes - (self._cut or set()))
                and self.tour.rounds[self.seq - 1].done
            )
        for pod in self.pods:
            if not pod.done:
                return False
        return True

    @property
    def all_players_assigned(self):
        """Checks if every active player has a seat, a bye or a game loss.

        Returns:
            bool: True if no active player is unassigned, False otherwise.
        """
        return not self.unassigned

    @property
    def seated(self) -> set[Player]:
        """Returns the set of players who are currently assigned to pods.

        Returns:
            set[Player]: A set of Player instances that are assigned to pods.
        """
        return {p for p in self.active_players if p.pod(self)}

    @property
    def unassigned(self) -> set[Player]:
        """Returns the set of players who are not currently assigned to pods.

        Returns:
            set[Player]: A set of Player instances that are not assigned to pods.
        """
        seated_player_uids = set()
        for pod in self.pods:
            seated_player_uids.update(pod._players)

        return set(
            Player.get(self.tour, x)
            for x in (
                self.tour._players
                - self._dropped
                - self._disabled
                - self._byes
                - self._game_loss
                - seated_player_uids
            )
        )

    def advancing_players(self, standings) -> list[Player]:
        """Determines which players advance to the next round.

        This is primarily used for transitions from Swiss to Top Cut, or between Top Cut rounds.

        Args:
           standings: A list of players sorted by their current standing.

        Returns:
            list[Player]: The list of players who advance.
                - For Swiss rounds, typically all active players return.
                - For Top Cut rounds, bye holders, then table winners, then the
                  player in seat 1 of each drawn table (the next seat if that
                  player has a game loss). A player who has dropped since keeps
                  the place: nobody they beat comes back for it.
        """
        # Create index map for O(1) standings lookup instead of O(n) index() calls
        standings_index = {player: idx for idx, player in enumerate(standings)}

        if self.stage == Round.Stage.SWISS:
            return sorted(
                self.active_players,
                key=lambda x: standings_index.get(x, len(standings)),
            )
        else:
            cut = self.cut_players

            # Collect players in three groups to maintain proper ordering:
            # 1. Byes (sorted by standings)
            # 2. Wins (sorted by standings)
            # 3. Draws (one per draw pod, sorted by standings)
            bye_players: list[Player] = []
            win_players: list[Player] = []
            draw_players: list[Player] = []

            for p in standings:
                if p in cut:  # seated or given a bye by hand: not a finalist
                    continue

                # Handle byes
                if p in self.byes:
                    bye_players.append(p)
                    continue

                # Get pod once per player
                pod = p.pod(self)
                if pod is None:
                    continue

                # Handle WIN results
                if pod.done and pod.result_type == Pod.EResult.WIN:
                    if p in pod.result:
                        win_players.append(p)

                # Handle DRAW results
                elif pod.result_type == Pod.EResult.DRAW:
                    first = next(
                        (
                            x
                            for x in pod.players
                            if x in pod.result
                            and x not in cut
                            and x.uid not in self._game_loss
                        ),
                        None,
                    )
                    if p == first:
                        draw_players.append(p)

            # Sort each group by standings and concatenate in order
            bye_players.sort(key=lambda x: standings_index.get(x, len(standings)))
            win_players.sort(key=lambda x: standings_index.get(x, len(standings)))
            draw_players.sort(key=lambda x: standings_index.get(x, len(standings)))

            return bye_players + win_players + draw_players

    def repeat_pairings(self):
        prev_round = self.tour.rounds[-2]
        data = {}
        for pod in self.pods:
            # data[pod] = {
            #    sum(
            #        sum([
            #            0.5
            #            for p2 in pod.players
            #            if p2 in p1.played(prev_round)
            #        ])
            #    for p1 in pod.players)
            # }
            data[pod] = 0
            for i in range(len(pod.players) - 1):
                for j in range(i + 1, len(pod.players)):
                    p1 = pod.players[i]
                    p2 = pod.players[j]

                    if p2 in p1.played(prev_round):
                        # data[pod][p1].add(p2)
                        data[pod] += 1
        pass

        return data

    def delete(self) -> bool:
        """Deletes the current round if it's not completed.

        This method removes the current round from the tournament and clears all pods and bye list.

        Returns:
            bool: True if the round was deleted, False otherwise.
        """
        return self.tour.delete_round(self)

    def reset_pods(self) -> bool:
        """Resets all pods in the round, clearing their assignments.

        This method removes all players from all pods and clears the bye list.
        It is useful for resetting the round before creating new pairings.

        Returns:
            bool: True if the reset was successful, False otherwise.
        """
        pods = [Pod.get(self.tour, x) for x in self._pods]
        # if any([not pod.done for pod in pods]):
        #    return False
        self._byes.clear()
        self.seat_rule = None
        self.engine_commit = None
        if self.tour.last_round is self:
            self.schedule = None
        for pod in pods:
            self.remove_pod(pod)
        return True

    def remove_pod(self, pod: Pod) -> bool:
        """Removes a pod from the round, clearing its assignments.

        Args:
            pod: The pod to remove.

        Returns:
            bool: True if the pod was successfully removed, False otherwise.
        """
        # if not pod.done:
        pod.clear()
        self._pods.remove(pod.uid)
        return True
        # return False

    def create_pods(self) -> None:
        """Creates empty pod slots for the round.

        This method calculates the number and size of pods required based on the number of
        active players and the tournament configuration, then initializes these pods.
        """
        seats_required = len(self.unassigned) - sum(
            [max(0, pod.cap - len(pod)) for pod in self.pods if not pod.done]
        )
        if self.stage != Round.Stage.SWISS and not self._pods and self._cut is not None:
            # A playoff pairing keeps the stage's table plan: a finalist who is
            # out leaves their seat empty.
            prev_round = self.tour.previous_round(self)
            assert prev_round is not None
            places = max(
                len(self.tour._players - self._cut), min(self.tour.config.pod_sizes)
            )
            bye_seeds = self.logic.bye_seeds(
                self, cast(list[IPlayer], self.tour.get_standings(prev_round))
            )
            seats_required = places - len(
                (self._byes - self._cut) | {p.uid for p in bye_seeds}
            )
        if seats_required <= 0:
            return
        limit, given = self._bye_limit()
        pod_sizes = self.tour.get_pod_sizes(seats_required, limit - given)
        if pod_sizes is None:
            Log.log("Can not make pods.", level=Log.Level.WARNING)
            return None
        start_table = len(self._pods) + 1
        for i, size in enumerate(pod_sizes):
            pod = Pod(self, start_table + i, cap=size)
            self._pods.append(pod.uid)

    def _played_before(self, player: Player) -> bool:
        """Whether player had a seat, bye or game loss in an earlier round."""
        return any(
            r.get_location_type(player) != Player.ELocation.UNASSIGNED
            for r in self.tour.rounds[: self.seq]
        )

    def _finalists(
        self, standings: list[Player], placed: Container[Player] = ()
    ) -> list[Player]:
        """The players who hold a place in this playoff round, best first.

        The top cut is locked: a player who took part in the last Swiss round (a
        seat, bye or game loss) and drops keeps their place, unless they were
        disabled. One who dropped without taking part gets none. After the first
        playoff round the places belong to the previous round's winners and bye
        holders, dropped or not.

        Args:
            standings: The standings after the previous round.
            placed: Players who already have a seat, bye or game loss in this
                round; they made the cut.
        """
        prev_round = self.tour.previous_round(self)
        assert prev_round is not None
        if prev_round.stage == Round.Stage.SWISS:
            field = {
                p
                for p in standings
                if p.uid not in self._disabled_before_cut
                and self._played_before(p)
                and not (
                    p.uid in prev_round._dropped
                    and prev_round.get_location_type(p) == Player.ELocation.UNASSIGNED
                )
            }
        else:
            field = set(prev_round.advancing_players(standings))
        return sorted(
            (p for p in standings if p in field or p in placed),
            key=lambda p: p not in placed,
        )[: self.stage.value]

    def disable_topcut(self, standings: list[Player]):
        """Disable players who don't advance to top cut.
        They remain in the tournament but won't participate in top cut rounds."""
        prev_round = self.tour.previous_round(self)
        standings = self.tour.get_standings(prev_round)
        # Whoever has a seat, bye or game loss in a round already paired made
        # the cut.
        placed = {
            p
            for p in standings
            if self._pods and self.get_location_type(p) != Player.ELocation.UNASSIGNED
        }
        if self._cut is None:
            finalists = {p.uid for p in self._finalists(standings, placed)}
            self._cut = self.tour._players - finalists
        else:
            # The cut stands; whoever joined since is left out too.
            self._cut |= {
                p.uid
                for p in standings
                if p not in placed and not self._played_before(p)
            }

    def create_pairings(self, seed: int | None = None) -> None:
        """Executes the pairing logic to assign players to pods.

        This method uses the round's `pairing_logic` to determine match-ups and assigns
        players to the pods created by `create_pods`.

        On a round under way (late players, tables filled by hand) only the
        unassigned players are placed. Every table that already has players
        keeps its table number, and only the tables that receive a player are
        put in seat order: the others may already be playing.

        Args:
            seed: The seed for this round's random choices. If None, the
                round keeps the seed it was already paired with, else takes
                the previous round's seed; a first round (or one after a
                round without a seed) draws a new one from the global
                `random` generator.

        Raises:
            ValueError: If the unassigned players cannot be seated (see
                `_require_seats`, and the pairing logic's own checks). The
                round is then left as it was.
        """
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError(f"seed must be an int, not {type(seed).__name__}")
        prev_round = self.tour.previous_round(self)
        before = (
            self.seed,
            None if self._cut is None else set(self._cut),
            set(self._byes),
            self.seat_rule,
        )
        existing = set(self._pods)
        # A re-pair makes the cut again, so a stale one goes.
        if not self._cut_stands:
            self._cut = None
        if seed is not None:
            self.seed = seed
        elif self.seed is None:
            prev_seed = prev_round.seed if prev_round is not None else None
            self.seed = random.getrandbits(32) if prev_seed is None else prev_seed
        try:
            if self.stage != Round.Stage.SWISS:
                standings = self.tour.get_standings(prev_round)
                self.disable_topcut(standings)
                # Called for every playoff round, not just a hard-coded subset:
                # the base IPairingLogic.advance_topcut is a no-op, so a stage
                # whose pairing logic doesn't give seeded byes is unaffected.
                self.logic.advance_topcut(self, cast(list[IPlayer], standings))
            elif prev_round is not None and self.cuts_field:
                self._cut = {
                    p.uid
                    for p in self.tour.ruleset.swiss_eliminations(
                        self, self.tour.get_standings(prev_round)
                    )
                }

            seated = {pod.uid: len(pod) for pod in self.pods if len(pod)}
            self.create_pods()
            pods = [p for p in self.pods if all([not p.done, len(p) < p.cap])]
            self._require_seats(pods)

            # The inputs stay fixed while pairing, so digest them once for every
            # draw instead of once per draw (per pod for seats).
            self._digest = self.input_digest()
            self.logic.make_pairings(self, cast(set[IPlayer], self.unassigned), pods)
            if self.stage != Round.Stage.SWISS:
                # Tables whose finalists are all out.
                for pod in self.pods:
                    if pod.uid not in existing and not len(pod):
                        self.remove_pod(pod)
                pods = [p for p in pods if p.uid in self._pods]

            if self.seq < self.tour.config.n_rounds and self.tour.ruleset.SEAT_BALANCING:
                ruleset = self.tour.ruleset
                filled = [pod for pod in pods if len(pod) > seated.get(pod.uid, 0)]
                # While other tables keep their seats, so does the recorded rule.
                if len(filled) == len(self.pods) or (filled and self.seat_rule is None):
                    self.seat_rule = ruleset.params(self).get("seat_rule")
                for pod in filled:
                    ruleset.assign_seats(pod)
        except Exception:
            for pod in self.pods:
                if pod.uid not in existing and not len(pod):
                    self.remove_pod(pod)
            self.seed, self._cut, byes, self.seat_rule = before
            self._byes.clear()
            self._byes.update(byes)
            raise
        finally:
            self._digest = None

        self.engine_commit = ENGINE_COMMIT
        self.sort_pods(seated)
        self._award_walkovers()

    def _award_walkovers(self) -> None:
        """Gives a playoff table with one player left, the others dropped or
        with a game loss, to that player: one game won. Tables that reported
        keep their result."""
        if self.stage == Round.Stage.SWISS:
            return
        out = self._dropped | self._game_loss
        for pod in self.pods:
            left = [uid for uid in pod._players if uid not in out]
            if len(pod) > 1 and len(left) == 1 and not pod.done:
                pod._games = [IGameResult(frozenset(left), walkover=True)]

    def _bye_limit(self) -> tuple[int, int]:
        """The byes this pairing may reach, and those already given that count
        towards them.

        On a round with seated tables the byes given before count. A playoff
        round has no byes besides its seeded ones. A pairing logic that gives
        walkover byes has no limit.
        """
        config = self.tour.config
        if self.logic.WALKOVER_BYES:
            return len(self.unassigned), 0
        if self.stage != Round.Stage.SWISS:
            return 0, len(self._byes)
        limit = config.max_byes if config.allow_bye else 0
        return limit, len(self._byes) if any(len(pod) for pod in self.pods) else 0

    def _require_seats(self, pods: list[Pod]) -> None:
        """Raises ValueError if the open pods cannot seat the field with the
        byes the config allows, under a ruleset that forbids byes by default
        or on a round that already has seated tables.

        Core makes no pods for a field it cannot seat (e.g. 5 players at
        Catan tables of 3-4), and pairing would otherwise bench everyone.
        """
        live = any(len(pod) for pod in self.pods)
        if type(self.tour.ruleset).DEFAULT_ALLOW_BYE and not live:
            return
        players = len(self.unassigned)
        benched = players - sum(pod.cap - len(pod) for pod in pods)
        limit, given = self._bye_limit()
        if benched > max(0, limit - given):
            byes = f"up to {limit} byes" if limit else "no byes"
            if given:
                byes += f" ({given} already given)"
            raise ValueError(
                f"{players} players cannot be seated at tables of "
                f"{sorted(self.tour.config.pod_sizes)} with {byes}."
            )

    def sort_pods_by_power(self) -> None:
        """Sort pods by number of players and average rating to establish a power-level baseline."""
        ratings = self.tour.field_ratings(self)
        pods_sorted = sorted(
            self.pods,
            key=lambda x: (
                len(x.players),
                np.average([p.rating(self, ratings) for p in x.players]),
            ),
            reverse=True,
        )
        self._pods[:] = [pod.uid for pod in pods_sorted]

    def sort_pods(self, keep: Container[UUID] = ()) -> bool:
        """Try to apply table preferences for players. Pod index is table number.
        Preserves the relative power-sorted order of non-locked pods.
        Prioritizes maximizing the number of satisfied preferences.

        Args:
            keep: The uids of the pods that keep their table number.

        Returns:
            bool: True if table preferences were applied, False otherwise.
        """
        kept = {i: Pod.get(self.tour, u) for i, u in enumerate(self._pods) if u in keep}
        self.sort_pods_by_power()

        pods = self.pods  # Expect pods to be already sorted by power
        n = len(pods)
        if n == 0:
            return False

        result_pods = [kept.get(i) for i in range(n)]
        assigned_pod_uids = {pod.uid for pod in kept.values()}
        any_swapped = False

        # Pass 1: Handle Locked Pods (Best effort satisfaction)
        # We want to satisfy as many preferences as possible.
        # Primary priority: Number of players satisfied in that pod.
        # Secondary priority: Original power order (tie-breaker).

        possibilities = []
        for rank, pod in enumerate(pods):
            # Aggregated preferences for players in this pod (1-indexed)
            counts = {}
            for p in pod.players:
                for pref in p.table_preference:
                    target_idx = pref - 1  # Convert to 0-indexed
                    if 0 <= target_idx < n:
                        counts[target_idx] = counts.get(target_idx, 0) + 1
                    else:
                        Log.log(
                            f"Player {p.name} has invalid table preference: {pref}. Max table index is {n}",
                            level=Log.Level.WARNING,
                        )

            for target_idx, count in counts.items():
                # Sort key: (-count, rank, target_idx)
                # (Higher count first, then higher power first, then lower index first)
                possibilities.append((-count, rank, pod, target_idx))

        possibilities.sort()

        for _, _, pod, target_idx in possibilities:
            if pod.uid not in assigned_pod_uids and result_pods[target_idx] is None:
                result_pods[target_idx] = pod
                assigned_pod_uids.add(pod.uid)
                any_swapped = True

        # Pass 2: Fill gaps with remaining pods (Preserving relative power order)
        pod_iter = iter(pods)
        for i in range(n):
            if result_pods[i] is None:
                # Find the next pod that hasn't been assigned yet
                try:
                    while True:
                        next_pod = next(pod_iter)
                        if next_pod.uid not in assigned_pod_uids:
                            result_pods[i] = next_pod
                            break
                except StopIteration:
                    break  # Should not happen

        # Update the underlying UUID list
        self._pods[:] = [p.uid for p in result_pods if p is not None]

        return any_swapped

    def record_result(self, pod: Pod, games: list[IGameResult]) -> None:
        """Validates and records pod's whole match report, replacing any
        earlier one, then clears bye/game-loss flags for the winners (the
        side effect today's set_result has on reported players)."""
        pod.record_result(games)
        for uid in pod._result:
            self._byes.discard(uid)
            self._game_loss.discard(uid)

    def set_result(
        self, players: Player | list[Player], result: IPlayer.EResult
    ) -> None:
        if not isinstance(players, list):
            players = [players]

        for player in players:
            if result == IPlayer.EResult.BYE:
                self._byes.add(player.uid)
            else:
                self._byes.discard(player.uid)

            if result == IPlayer.EResult.LOSS:
                self._game_loss.add(player.uid)
            else:
                self._game_loss.discard(player.uid)

        if result in (IPlayer.EResult.WIN, IPlayer.EResult.DRAW):
            # Group by pod so a report spanning multiple pods (e.g. two
            # separate winners in one report_win call) still builds exactly
            # one report per pod, not one per player.
            by_pod: dict[Pod, list[Player]] = {}
            for player in players:
                if pod := player.pod(self):
                    by_pod.setdefault(pod, []).append(player)
                else:
                    raise ValueError("Player {} not in any pod".format(player.name))
            if result == IPlayer.EResult.WIN:
                for pod, pod_players in by_pod.items():
                    if len(pod_players) != 1:
                        raise ValueError(
                            "WIN must report exactly one winner per pod, got "
                            "{} for {}".format(len(pod_players), pod.name)
                        )
            ruleset = self.tour.ruleset
            reports = {
                pod: ruleset.report_from_winners(
                    pod, frozenset(p.uid for p in pod_players)
                )
                for pod, pod_players in by_pod.items()
            }
            # Validate every pod's report before recording any of them, so a
            # multi-pod call never leaves a half-applied result.
            for pod, games in reports.items():
                ruleset.validate_report(pod, games)
            for pod, games in reports.items():
                self.record_result(pod, games)

    def remove_result(self, player: Player):
        if pod := player.pod(self):
            pod.remove_result(player)

    def drop_player(self, player: Player):
        if self.done and self != self.tour.last_round:
            raise ValueError("Can't drop player in a completed round.")
        if (pod := self.get_location(player)) is not None:
            if pod.done and self != self.tour.last_round:
                raise ValueError(
                    "Can't drop player in a completed pod in a previous round."
                )
            # pod.remove_player(player)
        live = cast(Round, self.tour.last_round)
        live._dropped.add(player.uid)
        live._award_walkovers()

    def disable_player(self, player: Player, set_disabled: bool = True):
        if self.done and self != self.tour.last_round:
            raise ValueError("Can't disable player in a completed round.")
        if (pod := self.get_location(player)) is not None:
            if pod.done and self != self.tour.last_round:
                raise ValueError(
                    "Can't disable player in a completed pod in a previous round."
                )
            # pod.remove_player(player)
        live = cast(Round, self.tour.last_round)
        if set_disabled:
            live._disabled_before_cut.add(player.uid)
        else:
            live._disabled_before_cut.discard(player.uid)
            if live._cut is not None and not live._cut_stands:
                live._cut.discard(player.uid)

    @override
    def rng(self, *purpose: object) -> random.Random:
        """The generator for one random decision in this round.

        Keyed on the seed this round is paired with, its seq and stage,
        `input_digest()` and `purpose`. Identical inputs give the identical
        draw (pairing the round again gives the same result); any change in
        the inputs gives an independent draw.
        """
        key = (self.seed, self.seq, self.stage.value, self._digest or self.input_digest(), *purpose)
        return random.Random(":".join(map(str, key)))

    def input_digest(self) -> str:
        """A stable digest of what this round's pairing depends on.

        Covers the players taking part (sorted uids) and every earlier round's
        stage, pods (players in seat order), recorded games, byes, game
        losses, dropped and disabled players. Pods and rounds are described by
        their content, never by their own uids.
        """
        ids = lambda xs: sorted(str(x) for x in xs)  # noqa: E731
        history = [
            [
                r.seq,
                r.stage.value,
                ids(r._byes),
                ids(r._game_loss),
                ids(r._dropped),
                ids(r._disabled),
                [
                    [
                        [str(u) for u in pod._players],
                        [Pod._serialize_game(g) for g in pod._games],
                    ]
                    for pod in r.pods
                ],
            ]
            for r in self.tour.rounds[: self.seq]
        ]
        data = [ids(p.uid for p in self.active_players), history]
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16]

    def serialize(self) -> dict[str, Any]:
        cut: dict[str, Any] = {}
        if self.cuts_field or self._disabled_before_cut != self._disabled:
            cut["disabled_before_cut"] = [str(p) for p in self._disabled_before_cut]
        if self.cuts_field and self._cut is not None:
            cut["cut"] = [str(p) for p in self._cut]
        schedule = self.schedule and [None if p is None else str(p) for p in self.schedule]
        return {
            "tour": str(self._tour),
            "seq": self.seq,
            "stage": self.stage.value,
            "logic": self._logic,
            "uid": str(self.uid),
            "dropped": [str(p) for p in self._dropped],
            "disabled": [str(p) for p in self._disabled],
            "byes": [str(p) for p in self._byes],
            "game_loss": [str(p) for p in self._game_loss],
            "pods": [pod.serialize() for pod in self.pods],
        } | cut | {
            k: v
            for k, v in (
                ("seed", self.seed),
                ("engine_commit", self.engine_commit),
                ("seat_rule", self.seat_rule),
                ("schedule", schedule),
            )
            if v is not None
        }

    @classmethod
    def inflate(cls, tour: Tournament, data: dict[str, Any]) -> Round:
        assert tour.uid == UUID(data["tour"])
        tour.discover_pairing_logic()
        stage = Round.Stage(data["stage"])
        logic = tour.get_pairing_logic(data["logic"])
        uid = UUID(data["uid"])

        if uid in tour.ROUND_CACHE:
            new_round = tour.ROUND_CACHE[uid]
            new_round.seq = data["seq"]
            new_round._stage = stage
            new_round._logic = logic.name
            new_round._dropped = {UUID(x) for x in data["dropped"]}
            new_round._byes = {UUID(x) for x in data["byes"]}
            new_round._game_loss = {UUID(x) for x in data["game_loss"]}
            new_round.seed = data.get("seed")
        else:
            new_round = cls(
                tour,
                data["seq"],
                stage=stage,
                pairing_logic=logic,
                uid=uid,
                dropped={UUID(x) for x in data["dropped"]},
                disabled={UUID(x) for x in data["disabled"]},
                byes={UUID(x) for x in data["byes"]},
                game_loss={UUID(x) for x in data["game_loss"]},
                seed=data.get("seed"),
            )
        new_round.seat_rule = data.get("seat_rule")
        new_round.engine_commit = data.get("engine_commit")
        schedule = data.get("schedule")
        new_round.schedule = schedule and [None if x is None else UUID(x) for x in schedule]
        disabled = {UUID(x) for x in data["disabled"]}
        if "disabled_before_cut" in data:
            before = {UUID(x) for x in data["disabled_before_cut"]}
            cut = {UUID(x) for x in data["cut"]} if "cut" in data else None
        elif new_round.seq and new_round.cuts_field:
            # An older log: the cut is whoever the previous round did not disable.
            prev_round = cls.get(tour, tour._rounds[new_round.seq - 1])
            before, cut = disabled & prev_round._disabled, disabled
            if stage != Round.Stage.SWISS:
                # It did not list the players who had dropped before the pairing.
                seated = {UUID(x) for pod in data["pods"] for x in pod["players"]}
                cut = disabled | (
                    new_round._dropped - seated - new_round._byes - new_round._game_loss
                )
        else:
            before, cut = disabled, None
        new_round._disabled_before_cut, new_round._cut = before, cut
        pods = [Pod.inflate(new_round, pod) for pod in data["pods"]]
        new_round._pods = [pod.uid for pod in pods]
        new_round.refresh_player_location_map()
        return new_round

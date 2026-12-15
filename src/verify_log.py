"""Checks a tournament log against the engine, round by round.

    PYTHONPATH=. python -m src.verify_log event.json

Each round is paired again from the rounds before it, as the log records them,
with the round's own seed. The answer per round is "matches", "differs" or
"cannot check". See docs/verify-log.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, cast
from uuid import UUID, uuid4

from . import ENGINE_COMMIT
from .core import Player, Round, Tournament, TournamentConfiguration

MATCHES = "matches"
DIFFERS = "differs"
CANNOT_CHECK = "cannot check"

# A log can come from anyone, and the format sets no limits of its own.
MAX_BYTES = 20 * 1024 * 1024
MAX_PLAYERS = 2000
MAX_ROUNDS = 100

# The seated tables (players in seat order; table order does not count) and the
# players with a bye.
Seating = tuple[list[tuple[UUID, ...]], set[UUID]]


class LogError(Exception):
    """The file is not a tournament log that can be checked."""


class RoundCheck(NamedTuple):
    """The answer for one round; the reason of a match is a note, or empty."""

    seq: int
    status: str
    reason: str = ""


def load_log(path: str) -> Any:
    """Reads a log file.

    Raises:
        LogError: If it cannot be read, is too large or is not JSON.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read(MAX_BYTES + 1)
    except OSError as e:
        raise LogError(f"Cannot read {path}: {e.strerror}.") from e
    if len(raw) > MAX_BYTES:
        raise LogError(f"{path} is larger than {MAX_BYTES // 2**20} MB, the most this reads.")
    try:
        return json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise LogError(f"{path} is not valid JSON: {e}.") from e


def verify(log: Any) -> list[RoundCheck]:
    """Checks every round of a log.

    Args:
        log: The parsed log, see docs/tournament-log-spec.md.

    Raises:
        LogError: If `log` is not a valid tournament log, or is too large.
    """
    try:
        _check_shape(log)
        tour = _rebuild(log["config"], log["players"], log["rounds"])
    except LogError:
        raise
    except Exception as e:  # whatever a broken file makes the engine raise
        raise LogError(f"Not a valid tournament log ({type(e).__name__}: {e}).") from e
    try:
        return [RoundCheck(r.seq, *_check_round(log, tour, r)) for r in tour.rounds]
    finally:
        Tournament.CACHE.pop(tour.uid, None)


def _check_shape(log: Any) -> None:
    """Raises LogError for what the engine would accept and then misread."""
    players, rounds = log["players"], log["rounds"]
    if len(players) > MAX_PLAYERS:
        raise LogError(f"The log has {len(players)} players; at most {MAX_PLAYERS} can be checked.")
    if max(len(rounds), log["config"]["n_rounds"]) > MAX_ROUNDS:
        raise LogError(f"The log has more than {MAX_ROUNDS} rounds, the most that can be checked.")
    known = {UUID(p["uid"]) for p in players}
    if len(known) < len(players):
        raise LogError("The log lists a player twice.")
    for i, r in enumerate(rounds):
        if r["seq"] != i:
            raise LogError(f"Round {i + 1} of the log has seq {r['seq']}, not {i}.")
        seated = [UUID(u) for pod in r["pods"] for u in pod["players"]]
        if len(set(seated)) < len(seated):
            raise LogError(f"Round {i + 1} seats a player twice.")
        if not known.issuperset(seated + [UUID(u) for u in (*r["byes"], *r["game_loss"])]):
            raise LogError(f"Round {i + 1} names a player who is not in the log's player list.")


def _rebuild(
    config: Mapping[str, Any],
    players: Sequence[Mapping[str, Any]],
    rounds: Sequence[Mapping[str, Any]],
) -> Tournament:
    """A tournament from the parts of a log, without pairing anything.

    The tournament, its rounds and its pods get new uids: no pairing depends
    on them, and the engine would reuse an open tournament with the same one.
    """
    tour = Tournament(TournamentConfiguration.inflate(dict(config)))
    try:
        tour._players = {Player.inflate(tour, dict(p)).uid for p in players}
        for data in rounds:
            uid = uuid4()
            pods = [{**p, "uid": str(uuid4()), "tour_round": str(uid)} for p in data["pods"]]
            tour._rounds.append(uid)
            Round.inflate(tour, {**data, "uid": str(uid), "tour": str(tour.uid), "pods": pods})
            tour._round = uid
    except Exception:
        Tournament.CACHE.pop(tour.uid, None)
        raise
    return tour


def _seating(r: Round) -> Seating:
    return sorted(tuple(pod._players) for pod in r.pods if pod._players), set(r._byes)


def _placed(r: Round) -> set[UUID]:
    """Everyone with a seat, a bye or a game loss in the round."""
    return {u for pod in r.pods for u in pod._players} | r._byes | r._game_loss


def _check_round(log: Mapping[str, Any], tour: Tournament, r: Round) -> tuple[str, str]:
    """The status of one round and the reason for it."""
    if not r._pods and not r._byes:
        return CANNOT_CHECK, "the round is not paired"
    if r.seed is None:
        return CANNOT_CHECK, "the log has no seed for this round"
    if r.engine_commit is None:
        return CANNOT_CHECK, "the log does not say which engine commit paired this round"
    if ENGINE_COMMIT is None:
        return CANNOT_CHECK, (
            f"it was paired by engine commit {r.engine_commit}, and the commit of this "
            "engine is not known (no git checkout, or src/ has local changes)"
        )
    if r.engine_commit != ENGINE_COMMIT:
        return CANNOT_CHECK, (
            f"it was paired by engine commit {r.engine_commit}, and this is {ENGINE_COMMIT}"
        )
    if r.seq and not tour.rounds[r.seq - 1].done:
        return CANNOT_CHECK, f"round {r.seq} has a table without a result"

    earlier = tour.rounds[: r.seq]
    logged = [set(x._dropped) for x in earlier]
    gone = _gone(tour, r)
    try:
        paired = _pair_again(log, tour, r, logged, gone)
        if paired == _seating(r):
            return MATCHES, ""
        results = [paired]
        # A wrapper can pair with a player who left listed as dropped in every
        # round they played (FairPair does), where the log lists them only from
        # the round they left in. The drop lists key the random draws.
        seen: set[UUID] = set()
        resent = [set(seen := seen | (_placed(x) & gone)) for x in earlier]
        if resent != logged:
            results.append(_pair_again(log, tour, r, resent, seen))
            if results[1] == _seating(r):
                return MATCHES, (
                    "reproduced with FairPair's live drop lists, which list a dropped player "
                    "in every earlier round they played"
                )
    except Exception as e:  # e.g. a field the engine refuses, or a broken result
        return CANNOT_CHECK, f"the engine cannot pair it again ({type(e).__name__}: {e})"
    closest = min(results, key=lambda x: len(set(_seating(r)[0]) - set(x[0])))
    return DIFFERS, _difference(log["rounds"][r.seq], _seating(r), closest)


def _gone(tour: Tournament, r: Round) -> set[UUID]:
    """Players of earlier rounds, or on the drop list, who were out when the
    round was paired: a later drop leaves the player's seat or bye in place."""
    out = r._disabled_before_cut | (r._cut or set())
    played = {u for x in tour.rounds[: r.seq] for u in _placed(x)}
    return (r._dropped | (played - out)) - _placed(r)


def _pair_again(
    log: Mapping[str, Any],
    tour: Tournament,
    r: Round,
    dropped_before: Sequence[set[UUID]],
    dropped: set[UUID],
) -> Seating:
    """Pairs a round from the rounds before it.

    Args:
        log: The log.
        tour: The tournament the log holds.
        r: The round, as logged.
        dropped_before: The dropped players of each earlier round.
        dropped: The players dropped when the round was paired.
    """
    placed = _placed(r)
    disabled = r._disabled_before_cut
    if r._cut is None and r.cuts_field and r.seq:
        # The log does not tell this round's own cut from earlier ones, so
        # only who was out in the round before was out before the cut.
        disabled = tour.rounds[r.seq - 1]._disabled
    # Anyone else has joined since, or never played.
    field = placed | dropped | r._disabled_before_cut | (r._cut or set())
    field = field.union(*dropped_before, *(_placed(x) for x in tour.rounds[: r.seq]))
    seated = {u for pod in r.pods for u in pod._players}

    def uids(xs: set[UUID]) -> list[str]:
        return [str(x) for x in xs]

    history = [
        {**data, "dropped": uids(out)} for data, out in zip(log["rounds"], dropped_before)
    ]
    data = dict(log["rounds"][r.seq])
    for key in ("cut", "seat_rule", "schedule"):  # pairing makes these
        data.pop(key, None)
    data |= {
        "pods": [],
        "byes": [],
        # A player at a table got the game loss after the pairing.
        "game_loss": uids(r._game_loss - seated),
        "dropped": uids(dropped),
        "disabled": uids(disabled - placed - dropped),
        "disabled_before_cut": uids(disabled - placed),
    }
    again = _rebuild(
        _config_of(log["config"], r),
        [p for p in log["players"] if UUID(p["uid"]) in field],
        [*history, data],
    )
    try:
        live = cast(Round, again.last_round)
        live.create_pairings(r.seed)
        return _seating(live)
    finally:
        Tournament.CACHE.pop(again.uid, None)


def _config_of(config: Mapping[str, Any], r: Round) -> Mapping[str, Any]:
    """The config with the seat rule that seated the round, which the
    organizer can have changed since."""
    if r.seat_rule is None:
        return config
    rounds = [dict(x) for x in config.get("pairing_rounds", [])]
    rounds += [{} for _ in range(r.seq + 1 - len(rounds))]
    params = rounds[r.seq].get("ruleset_params", {})
    rounds[r.seq]["ruleset_params"] = {**params, "seat_rule": r.seat_rule}
    return {**config, "pairing_rounds": rounds}


def _difference(data: Mapping[str, Any], logged: Seating, paired: Seating) -> str:
    tables = [
        str(pod["table"])
        for pod in data["pods"]
        if pod["players"] and tuple(UUID(u) for u in pod["players"]) not in paired[0]
    ]
    parts = []
    if tables:
        parts.append(
            f"the engine does not make table {', '.join(tables)} "
            f"({len(tables)} of {len(logged[0])})"
        )
    if logged[1] != paired[1]:
        parts.append("the byes are not the engine's")
    return " and ".join(parts) or "the engine makes more tables"


def _printable(text: str) -> str:
    """One line, without the control characters a file can hold."""
    return "".join(c if c.isprintable() else "?" for c in text)


def main(argv: Sequence[str] | None = None) -> int:
    """Prints the answer for each round.

    Returns:
        0 if every round matches, 1 if any does not, 2 if the file cannot be
        checked.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.verify_log",
        description="Checks whether a tournament log's pairings are what the engine produces.",
    )
    parser.add_argument("log", help="a tournament log (JSON)")
    try:
        checks = verify(load_log(parser.parse_args(argv).log))
    except LogError as e:
        print(_printable(f"error: {e}"), file=sys.stderr)
        return 2
    if not checks:
        print("The log has no rounds.")
    for seq, status, reason in checks:
        print(_printable(f"Round {seq + 1}: {status}" + (f" - {reason}" if reason else "")))
    return int(any(c.status != MATCHES for c in checks))


if __name__ == "__main__":
    sys.exit(main())

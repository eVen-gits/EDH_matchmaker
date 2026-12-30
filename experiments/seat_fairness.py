"""Measures how fair the engine's seating is, and writes the docs page for it.

Simulated Commander tournaments are paired by the engine, once for every
setup in SETUPS, on the same seeds. The default setup's pods are also seated
at random, as the baseline. Rematches are counted too. Every seed is fixed,
so one engine commit always gives the same numbers.

    PYTHONPATH=. python experiments/seat_fairness.py
"""

from __future__ import annotations

import json
import os
import random
import statistics
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence
from uuid import UUID

from src.core import Tournament, TournamentAction, TournamentConfiguration
from src.interface import IGameResult

SEED = 1000
TOURNAMENTS = 100
ROUNDS = range(3, 9)
PLAYERS = (50, 60)
DRAW_RATE = 0.30
SCORING = {"win_points": 7, "draw_points": 1, "bye_points": 4}

# One player's seats so far: (seat index, 0 = first; table size) per game.
History = Sequence[tuple[int, int]]


def metrics(histories: Sequence[History], win_rates: Sequence[float]) -> dict:
    """Seat fairness over players' seat histories (tables of up to 4).

    Args:
        histories: One history per player.
        win_rates: Win rate per seat, seat 1 first.

    Returns:
        win_chance_spread_pp: standard deviation over players of the mean
            win-chance edge their seats gave them (seat's share of the
            table's win rates, minus 1/table size), in percentage points.
        never_first_pct: share of players who never sat first.
        even_seats_pct: share of players whose most and least used of seats
            1-4 differ by at most one.
    """
    edges, never_first, even = [], 0, 0
    for history in histories:
        counts = [0, 0, 0, 0]
        edge = 0.0
        for seat, size in history:
            counts[seat] += 1
            edge += win_rates[seat] / sum(win_rates[:size]) - 1 / size
        edges.append(100 * edge / len(history))
        never_first += counts[0] == 0
        even += max(counts) - min(counts) <= 1
    n = len(histories)
    return {
        "players": n,
        "win_chance_spread_pp": round(statistics.pstdev(edges), 3),
        "never_first_pct": round(100 * never_first / n, 2),
        "even_seats_pct": round(100 * even / n, 2),
    }


def rematch_pct(meetings: Sequence[Mapping[object, int]]) -> float:
    """Share of players (%) who met some opponent in two or more rounds.

    Args:
        meetings: One mapping per player, opponent to number of shared tables.
    """
    return round(100 * sum(any(c > 1 for c in m.values()) for m in meetings) / len(meetings), 2)


# Tournament settings per setup. Every setup replays the same seeds.
# "default" is random, snake, then default pairing, with the average_seat
# seat rule. "seat_counts" changes only the seat rule. "minimize_rematches"
# changes only the Swiss pairing, and is read for its rematches.
MINIMIZE_REMATCHES = {"logic": "PairingMinimizeRematches", "params": {"mode": "swiss"}}
SETUPS: dict[str, dict] = {
    "default": {},
    "seat_counts": {"seat_rule": "seat_counts"},
    "minimize_rematches": {
        "pairing_rounds": [MINIMIZE_REMATCHES] * max(ROUNDS),
    },
}


def simulate(tournaments: int, rounds: range, seed: int) -> dict:
    """Plays the tournaments once per setup and measures them after each round count.

    One tournament of max(rounds) rounds is measured after every count in
    `rounds`: the Swiss pairing does not depend on how many rounds are still
    to come, so this equals separate runs at a fraction of the cost. The one
    exception is minimize rematches, which snakes round 2 only when 3 or more
    rounds are planned; that holds for every measured count (3 to 8).

    Every setup uses the same per-tournament seeds. Random seating reseats the
    default setup's tables, and is stored under "random".
    """
    TournamentAction.LOGF = False
    modes = ("engine", "random")
    histories = {
        name: {r: {m: [] for m in modes} for r in rounds} for name in SETUPS
    }
    rematched = {name: {r: [] for r in rounds} for name in SETUPS}
    win_rates: list[float] = []
    for name, extra in SETUPS.items():
        for i in range(tournaments):
            rng = random.Random(f"{seed}:{i}")
            reseat = random.Random(f"{seed}:{i}:reseat")
            t = Tournament(
                TournamentConfiguration(
                    pod_sizes=[4, 3],
                    allow_bye=False,
                    n_rounds=max(rounds),
                    auto_export=False,
                    scoring_params=dict(SCORING),
                    **extra,
                )
            )
            win_rates = list(t.config.global_wr_seats)  # type: ignore[attr-defined]
            # Player uids are pairing inputs, so they are fixed too.
            players = t.add_player(
                [
                    (f"P{j}", UUID(int=(i << 32) + j + 1))
                    for j in range(rng.randint(*PLAYERS))
                ]
            )
            seats = {m: {p.uid: [] for p in players} for m in modes}
            met = {p.uid: Counter() for p in players}
            round_seed = rng.getrandbits(32)
            for r in range(1, max(rounds) + 1):
                if not t.create_pairings(seed=round_seed if r == 1 else None):
                    raise RuntimeError(
                        f"pairing failed: {name}, tournament {i}, round {r}"
                    )
                tour_round = t.tour_round
                assert tour_round is not None
                if sum(len(p.players) for p in tour_round.pods) != len(players):
                    raise RuntimeError(
                        f"players unseated: {name}, tournament {i}, round {r}"
                    )
                for pod in tour_round.pods:
                    engine = [p.uid for p in pod.players]
                    for mode, order in (
                        ("engine", engine),
                        ("random", reseat.sample(engine, len(engine))),
                    ):
                        for seat, uid in enumerate(order):
                            seats[mode][uid].append((seat, len(order)))
                    for a in engine:
                        met[a].update(b for b in engine if b != a)
                    if rng.random() < DRAW_RATE:
                        winners = frozenset(engine)
                    else:
                        winners = frozenset({rng.choice(engine)})
                    tour_round.record_result(pod, [IGameResult(winners)])
                if r in rounds:
                    for mode, by_uid in seats.items():
                        histories[name][r][mode] += [list(h) for h in by_uid.values()]
                    rematched[name][r] += [dict(m) for m in met.values()]
            Tournament.CACHE.pop(t.uid, None)

    def measured(name: str, r: int, mode: str = "engine") -> dict:
        out = metrics(histories[name][r][mode], win_rates)
        if mode == "engine":
            out["rematch_players_pct"] = rematch_pct(rematched[name][r])
        return out

    return {
        "settings": {
            "seed": seed,
            "tournaments": tournaments,
            "players_per_tournament": list(PLAYERS),
            "pod_sizes": [4, 3],
            "draw_rate": DRAW_RATE,
            "scoring": SCORING,
            "seat_win_rates": win_rates,
            "setups": SETUPS,
        },
        "rounds": {
            str(r): {
                **{name: measured(name, r) for name in SETUPS},
                "random": measured("default", r, "random"),
            }
            for r in rounds
        },
    }


def render(data: dict) -> str:
    """The "Seat fairness" docs page for a result."""
    s = data["settings"]
    rates = ", ".join(f"{100 * w:.2f} %" for w in s["seat_win_rates"])
    lines = [
        "# Seat fairness",
        "",
        "How fairly the engine hands out seats in Commander, measured on the "
        "current code. The Engine column is the default setup: random, snake, "
        "then default pairing, with the average_seat seat rule. The Seat counts "
        "column is the same setup with the "
        "[seat_counts](minimize-rematches.md#seat-rule-seat_counts) seat rule. The "
        "same tables of the default setup are also seated at random, for "
        "comparison.",
        "",
        f"- Engine commit: [`{data['commit'][:10]}`]"
        f"(https://github.com/eVen-gits/EDH_matchmaker/commit/{data['commit']})",
        f"- Measured: {data['date']}",
        f"- Sample: {s['tournaments']} simulated tournaments of "
        f"{s['players_per_tournament'][0]} to {s['players_per_tournament'][1]} "
        f"players, tables of 4 and 3, no byes, seed {s['seed']}",
        f"- Draws: {100 * s['draw_rate']:.0f} % of tables; otherwise a random "
        "player wins",
        f"- Win rate per seat (seat 1 first): {rates}",
        "- [Raw numbers (JSON)](seat-fairness.json)",
        "",
        "To check a tournament log against the engine, reproduce its rounds as "
        "described in [Reproducibility](tournament-log-spec.md#reproducibility).",
    ]
    for key, title, note in (
        (
            "win_chance_spread_pp",
            "Win-chance spread",
            "How much players differ in the win chance their seats gave them, "
            "using the win rates above: the standard deviation of each player's "
            "average edge, in percentage points. Lower is fairer.",
        ),
        (
            "never_first_pct",
            "Never sat first",
            "Share of players who never had seat 1. Lower is fairer.",
        ),
        (
            "even_seats_pct",
            "Even seats",
            "Share of players whose most and least used seat (of seats 1 to 4) "
            "differ by at most one. A table of 3 has no seat 4. Higher is fairer.",
        ),
    ):
        unit = " pp" if key.endswith("_pp") else " %"
        lines += [
            "",
            f"## {title}",
            "",
            note,
            "",
            "| Rounds | Engine (default setup) | Seat counts | Random seating |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {r} | {m['default'][key]:.2f}{unit} "
            f"| {m['seat_counts'][key]:.2f}{unit} | {m['random'][key]:.2f}{unit} |"
            for r, m in data["rounds"].items()
        ]
    lines += [
        "",
        "## Rematches",
        "",
        "Share of players who met an opponent in two or more rounds. Lower is "
        "better. [Minimize rematches](minimize-rematches.md) uses the pairing "
        "logic of that name in mode swiss for every round, with the default "
        "seat rule. It reduces rematches without promising none.",
        "",
        "| Rounds | Default pairing | Minimize rematches |",
        "|---|---|---|",
    ]
    lines += [
        f"| {r} | {m['default']['rematch_players_pct']:.2f} % "
        f"| {m['minimize_rematches']['rematch_players_pct']:.2f} % |"
        for r, m in data["rounds"].items()
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    commit = os.environ.get("GITHUB_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    data = {
        "commit": commit,
        "date": datetime.now(timezone.utc).date().isoformat(),
        **simulate(TOURNAMENTS, ROUNDS, SEED),
    }
    docs = Path("docs")
    (docs / "seat-fairness.json").write_text(json.dumps(data, indent=2) + "\n")
    (docs / "seat-fairness.md").write_text(render(data))


if __name__ == "__main__":
    main()

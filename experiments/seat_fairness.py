"""Measures how fair the engine's seating is, and writes the docs page for it.

Simulated Commander tournaments are paired by the engine. The same pods are
also seated at random, as the baseline. Every seed is fixed, so one engine
commit always gives the same numbers.

    PYTHONPATH=. python experiments/seat_fairness.py --out docs
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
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


def simulate(tournaments: int, rounds: range, seed: int) -> dict:
    """Plays the tournaments and measures them after each round count.

    One tournament of max(rounds) rounds is measured after every count in
    `rounds`: the engine's Swiss pairing does not depend on how many rounds
    are still to come, so this equals separate runs at a fraction of the cost.
    """
    TournamentAction.LOGF = False
    histories = {r: {"engine": [], "random": []} for r in rounds}
    win_rates: list[float] = []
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
        seats = {m: {p.uid: [] for p in players} for m in ("engine", "random")}
        round_seed = rng.getrandbits(32)
        for r in range(1, max(rounds) + 1):
            if not t.create_pairings(seed=round_seed if r == 1 else None):
                raise RuntimeError(f"pairing failed: tournament {i}, round {r}")
            tour_round = t.tour_round
            assert tour_round is not None
            if sum(len(p.players) for p in tour_round.pods) != len(players):
                raise RuntimeError(f"players unseated: tournament {i}, round {r}")
            for pod in tour_round.pods:
                engine = [p.uid for p in pod.players]
                for mode, order in (
                    ("engine", engine),
                    ("random", reseat.sample(engine, len(engine))),
                ):
                    for seat, uid in enumerate(order):
                        seats[mode][uid].append((seat, len(order)))
                if rng.random() < DRAW_RATE:
                    winners = frozenset(engine)
                else:
                    winners = frozenset({rng.choice(engine)})
                tour_round.record_result(pod, [IGameResult(winners)])
            if r in rounds:
                for mode, by_uid in seats.items():
                    histories[r][mode] += [list(h) for h in by_uid.values()]
        Tournament.CACHE.pop(t.uid, None)
    return {
        "settings": {
            "seed": seed,
            "tournaments": tournaments,
            "players_per_tournament": list(PLAYERS),
            "pod_sizes": [4, 3],
            "draw_rate": DRAW_RATE,
            "scoring": SCORING,
            "seat_win_rates": win_rates,
        },
        "rounds": {
            str(r): {m: metrics(h, win_rates) for m, h in modes.items()}
            for r, modes in histories.items()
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
        "current code. The same tables are also seated at random, for comparison.",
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
            "| Rounds | Engine | Random seating |",
            "|---|---|---|",
        ]
        lines += [
            f"| {r} | {m['engine'][key]:.2f}{unit} | {m['random'][key]:.2f}{unit} |"
            for r, m in data["rounds"].items()
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("docs"))
    parser.add_argument("--tournaments", type=int, default=TOURNAMENTS)
    args = parser.parse_args()
    commit = os.environ.get("GITHUB_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    data = {
        "commit": commit,
        "date": datetime.now(timezone.utc).date().isoformat(),
        **simulate(args.tournaments, ROUNDS, SEED),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "seat-fairness.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.out / "seat-fairness.md").write_text(render(data))


if __name__ == "__main__":
    main()

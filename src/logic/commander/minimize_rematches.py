"""Table forming and seat order that minimize rematches.

Derived from Grindin Station (https://github.com/KAKAHPT/grindin-station,
commit e5aff574), rewritten in Python. Players are ranked and grouped by
their win-draw record instead of by points, so it works with any scoring.

MIT License

Copyright (c) 2023-2026 Fábio Batista (Canivete) and cEDH PT (Grindin Station)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import combinations, permutations
from typing import Any

from ...interface import IPlayer, IRound

# How many draws one win is worth when two records are compared for closeness.
# Wins still come first: record_base() grows past the most draws possible.
DRAWS_PER_WIN = 7
# Cost weight of each seat, seat 1 first; later seats repeat the last one.
SEAT_WEIGHTS = (3, 1, 1, 2, 2)


@dataclass(eq=False)
class Entrant:
    """What the completed rounds say about one player."""

    uid: Any
    wins: int = 0  # a bye counts as a win
    draws: int = 0
    played: int = 0  # rounds with a result
    short: int = 0  # byes plus games at a table below the preferred size
    record: int = 0  # wins, then draws, as one number; see record_base()
    seats: Counter = field(default_factory=Counter)  # seat (1-based) -> times
    opponents: list = field(default_factory=list)  # one entry per table shared
    beaten: set = field(default_factory=set)


def record_base(seq: int) -> int:
    """The record value of one win in the round with index `seq`."""
    return max(DRAWS_PER_WIN, seq + 1)


def entrants(tour_round: IRound, preferred_size: int) -> dict[Any, Entrant]:
    """Every player's facts from the rounds before `tour_round`, by uid."""
    tour: Any = tour_round.tour
    base = record_base(tour_round.seq)  # pyright: ignore[reportAttributeAccessIssue]
    facts = {p.uid: Entrant(p.uid) for p in tour.players}
    for r in tour.rounds[: tour_round.seq]:  # pyright: ignore[reportAttributeAccessIssue]
        for uid in r._byes:
            e = facts[uid]
            e.wins += 1
            e.played += 1
            e.short += 1
        for uid in r._game_loss:
            facts[uid].played += 1
        for pod in r.pods:
            if not pod.done:
                continue
            seated, winners = pod._players, pod._result
            for seat, uid in enumerate(seated, 1):
                e = facts[uid]
                others = [u for u in seated if u != uid]
                e.seats[seat] += 1
                e.opponents += others
                e.short += len(seated) < preferred_size
                if uid in r._game_loss:
                    continue
                e.played += 1
                if uid in winners:
                    if len(winners) == 1:
                        e.wins += 1
                        e.beaten.update(others)
                    else:
                        e.draws += 1
    for e in facts.values():
        e.record = e.wins * base + e.draws
    return facts


def rank(
    field_: Iterable[Entrant], facts: dict, lots: dict, base: int
) -> list[Entrant]:
    """Highest first: record, opponents' win rate, opponents beaten, different
    opponents, then the player's lot. Equal keys keep uid order."""
    floor = 1 / base
    rate = {
        u: max(e.record / (e.played * base), floor) if e.played else floor
        for u, e in facts.items()
    }

    def key(e: Entrant) -> tuple:
        opp = [rate[o] for o in e.opponents]
        avg = math.fsum(opp) / len(opp) if opp else 0.0
        return (
            e.record,
            math.floor(avg * 10000 + 0.5),
            len(e.beaten),
            len(set(e.opponents)),
            lots[e.uid],
        )

    return sorted(sorted(field_, key=lambda e: e.uid), key=key, reverse=True)


def _deal(group: list[Entrant], size: int) -> list[Entrant]:
    """Reorders equal records so seat needs spread over the tables."""
    hands = -(-len(group) // size)
    need = lambda e: min(range(1, size + 1), key=lambda s: (e.seats[s], s))
    order = sorted(group, key=lambda e: (need(e), e.seats[1]))
    return [e for j in range(hands) for e in order[j::hands]]


def _fill(tables: list[list], caps: Sequence[int], order: list, snake: bool) -> None:
    """Seats `order` in the free seats: table by table, or snaking."""
    n = len(tables)
    if not snake:
        queue = iter(order)
        for table, cap in zip(tables, caps):
            table.extend(e for _, e in zip(range(cap - len(table)), queue))
        return
    for i, e in enumerate(order):
        while True:
            j = i % n if (i // n) % 2 == 0 else n - 1 - i % n
            if len(tables[j]) < caps[j]:
                break
            i += 1
        tables[j].append(e)


def _met(e: Entrant, table: Iterable[Entrant]) -> int:
    return sum(o.uid in e.opponents for o in table)


def _pairs_met(table: Sequence[Entrant]) -> int:
    return sum(b.uid in a.opponents for a, b in combinations(table, 2))


def _rematch_repair(tables: list[list], held: list[int], gap: float) -> int:
    """Swaps players to remove rematches, between records at most `gap` apart.

    The first `held[i]` players of table i never move. Returns the rematch
    pairs left.
    """

    def find() -> tuple[int, int, int, int] | None:
        for i, table in enumerate(tables):
            for a in range(len(table) - 1, held[i] - 1, -1):
                p = table[a]
                mine = _met(p, table)
                if not mine:
                    continue
                rest = table[:a] + table[a + 1 :]
                others = (j for j in range(len(tables)) if j != i)
                for j in sorted(others, key=lambda j: (abs(j - i), j)):
                    o = tables[j]
                    movable = range(held[j], len(o))
                    for b in sorted(
                        movable, key=lambda b: (abs(o[b].record - p.record), b)
                    ):
                        q = o[b]
                        if abs(p.record - q.record) > gap:
                            continue
                        after = _met(q, rest) + _met(p, o[:b] + o[b + 1 :])
                        if after < mine + _met(q, o):
                            return i, a, j, b
        return None

    for _ in range(20 * len(tables)):
        swap = find()
        if not swap:
            break
        i, a, j, b = swap
        tables[i][a], tables[j][b] = tables[j][b], tables[i][a]
    return sum(map(_pairs_met, tables))


def _short_repair(
    small: list[list],
    small_held: list[int],
    large: list[list],
    large_held: list[int],
    gap: float,
) -> int:
    """Moves players who sat short before off the short tables, never adding
    a rematch. Returns how many of them are still there."""

    def find() -> tuple[int, int, int, int] | None:
        for i in range(len(small) - 1, -1, -1):
            table = small[i]
            for a in range(len(table) - 1, small_held[i] - 1, -1):
                p = table[a]
                if p.short <= 0:
                    continue
                for j in sorted(
                    range(len(large)), key=lambda j: (abs(len(large) + i - j), j)
                ):
                    o = large[j]
                    for b in sorted(
                        range(large_held[j], len(o)),
                        key=lambda b: (abs(o[b].record - p.record), b),
                    ):
                        q = o[b]
                        if q.short >= p.short or abs(p.record - q.record) > gap:
                            continue
                        after = _pairs_met(table[:a] + table[a + 1 :] + [q])
                        after += _pairs_met(o[:b] + o[b + 1 :] + [p])
                        if after <= _pairs_met(table) + _pairs_met(o):
                            return i, a, j, b
        return None

    for _ in range(20 * (len(small) + len(large))):
        swap = find()
        if not swap:
            break
        i, a, j, b = swap
        small[i][a], large[j][b] = large[j][b], small[i][a]
    return sum(p.short > 0 for table in small for p in table)


def form_tables(
    ranked: list[Entrant],
    caps: Sequence[int],
    seated: Sequence[Sequence[Entrant]],
    *,
    number: int,
    total: int,
    mode: str,
    preferred_size: int,
    base: int,
) -> tuple[list[list[Entrant]], list[Entrant]]:
    """Puts `ranked` (highest first) into the open seats of the tables.

    Args:
        ranked: The players to place; in `random` mode, already shuffled.
        caps: Each table's size.
        seated: Who already sits at each table; they never move.
        number: The round's number, from 1.
        total: The planned number of Swiss rounds.
        mode: `swiss`, `power` or `random`.
        preferred_size: Tables below this size are short.
        base: The record value of one win (record_base).

    Returns:
        The tables (seated players first, not yet in seat order) and the byes.
    """
    tables = [list(t) for t in seated]
    held = [len(t) for t in tables]
    rest, byes = list(ranked), []
    for _ in range(len(rest) - sum(c - h for c, h in zip(caps, held))):
        bye = min(reversed(rest), key=lambda e: e.short)
        rest.remove(bye)
        byes.append(bye)

    if mode == "random":
        order = _deal(rest, preferred_size)
    else:
        groups: list[list[Entrant]] = []
        for e in rest:
            if not groups or groups[-1][-1].record != e.record:
                groups.append([])
            groups[-1].append(e)
        order = [e for g in groups for e in _deal(g, preferred_size)]
    _fill(tables, caps, order, mode == "swiss" and number == 2 and total >= 3)

    if mode == "random":
        rematch_limits = short_limits = [math.inf]
    else:
        # In record steps: none, a draw, one win, two wins ...
        wins = [c * base for c in range(1, number)]
        rematch_limits = [0, 1, *wins, math.inf]
        short_limits = [0, 1, base]
    for gap in rematch_limits:
        if not _rematch_repair(tables, held, gap):
            break

    short = [i for i, cap in enumerate(caps) if cap < preferred_size]
    full = [i for i, cap in enumerate(caps) if cap >= preferred_size]
    if short:
        small, large = [tables[i] for i in short], [tables[i] for i in full]
        for gap in short_limits:
            if not _short_repair(
                small, [held[i] for i in short], large, [held[i] for i in full], gap
            ):
                break
    return tables, byes


def seat_order(seats: Sequence[Counter], rng: random.Random) -> list[int]:
    """The seat order for one table.

    Seat 1 goes to someone who has had it least; among those orders, the one
    with the lowest sum of seat weight x (times already in that seat) squared.
    Ties are drawn with `rng`.

    Args:
        seats: Per player, how often they sat in each seat (1-based). Give
            the players in a fixed order, so the draw is reproducible.
        rng: The draw between equally good orders.

    Returns:
        Indexes into `seats`, seat 1 first.
    """
    weights = [SEAT_WEIGHTS[min(s, len(SEAT_WEIGHTS) - 1)] for s in range(len(seats))]
    fewest = min(s[1] for s in seats)
    orders = [o for o in permutations(range(len(seats))) if seats[o[0]][1] == fewest]
    costs = [
        sum(w * seats[i][n] ** 2 for n, (w, i) in enumerate(zip(weights, o), 1))
        for o in orders
    ]
    best = min(costs)
    tied = [o for o, c in zip(orders, costs) if c == best]
    return list(tied[rng.randrange(len(tied))])


def assign_seats_by_count(pod: Any) -> None:
    """Orders pod's players by seat_order over the earlier completed rounds."""
    tour_round = pod.tour_round
    players: list[IPlayer] = sorted(pod.players, key=lambda p: p.uid)
    if not players:
        return
    seats = {p.uid: Counter() for p in players}
    for r in tour_round.tour.rounds[: tour_round.seq]:
        for earlier in r.pods:
            if not earlier.done:
                continue
            for seat, uid in enumerate(earlier._players, 1):
                if uid in seats:
                    seats[uid][seat] += 1
    order = seat_order(
        [seats[p.uid] for p in players], tour_round.rng("seats", pod.table)
    )
    pod._players[:] = [players[i].uid for i in order]

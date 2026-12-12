"""PairingMinimizeRematches and the seat_counts seat rule."""

import hashlib
import json
import random
import time
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path
from unittest import mock
from uuid import UUID

from src.core import Round, Tournament, TournamentAction, TournamentConfiguration
from src.interface import IGameResult
from src.logic.commander import minimize_rematches as rules
from src.logic.commander.matching import PairingMinimizeRematches
from src.logic.commander.minimize_rematches import entrants, seat_order

TournamentAction.LOGF = False  # type: ignore

OPTION = "PairingMinimizeRematches"
FIXTURES = Path(__file__).parent / "fixtures" / "minimize_rematches_parity.json"


def event(n=0, rounds=4, mode=None, logic=OPTION, uids=None, **config):
    """A tournament with fixed player uids whose every round uses `logic`."""
    params = {"mode": mode} if mode else {}
    config.setdefault("allow_bye", True)
    tour = Tournament(
        TournamentConfiguration(
            auto_export=False,
            n_rounds=rounds,
            pairing_rounds=[{"logic": logic, "params": params}] * rounds,
            **config,
        )
    )
    for i, uid in enumerate(uids or [UUID(int=i + 1) for i in range(n)]):
        tour.add_player(f"P{i}", uid=uid)
    return tour


def pair(tour, seed=1):
    tour.new_round()
    tour.create_pairings(seed)
    return tour.tour_round


def report(tour, rng, draw_rate=0.3):
    for pod in tour.tour_round.pods:
        if pod.done:
            continue
        players = sorted(pod.players, key=lambda p: p.uid)
        if rng.random() < draw_rate:
            tour.report_draw(players)
        else:
            tour.report_win(rng.choice(players))


def layout(tour_round):
    """Tables (players in seat order) and byes, by player uid."""
    return (
        sorted(tuple(p.uid.int for p in pod.players) for pod in tour_round.pods),
        sorted(p.uid.int for p in tour_round.byes),
    )


def rematch_pairs(table, met):
    return sum(b in met[a] for a, b in combinations(table, 2))


def met_before(tour, seq):
    met = {p.uid: set() for p in tour.players}
    for r in tour.rounds[:seq]:
        for pod in r.pods:
            for p in pod.players:
                met[p.uid] |= {o.uid for o in pod.players} - {p.uid}
    return met


def swap_removable(tables, met):
    """Rematch pairs that single swaps between two tables can still remove."""
    tables = [list(t) for t in tables]
    removed = 0
    while True:
        for x, y in combinations(range(len(tables)), 2):
            a, b = tables[x], tables[y]
            before = rematch_pairs(a, met) + rematch_pairs(b, met)
            best = None
            for i in range(len(a)):
                for j in range(len(b)):
                    na, nb = a[:i] + [b[j]] + a[i + 1 :], b[:j] + [a[i]] + b[j + 1 :]
                    gain = before - rematch_pairs(na, met) - rematch_pairs(nb, met)
                    if gain > 0:
                        best = (gain, na, nb)
            if best:
                removed += best[0]
                tables[x], tables[y] = best[1], best[2]
                break
        else:
            return removed


class TestSizesAndByes(unittest.TestCase):
    def test_3_to_60_players(self):
        for allow_bye in (True, False):
            for n in range(3, 61):
                if n == 5 and not allow_bye:
                    continue  # core cannot seat 5 without a bye
                fours, rest = divmod(n, 4)
                if rest == 0:
                    want = [4] * fours, 0
                elif rest in (1, 2) and allow_bye and n > 3:
                    want = [4] * fours, rest
                else:
                    threes = 4 - rest
                    want = [4] * ((n - 3 * threes) // 4) + [3] * threes, 0
                with self.subTest(n=n, allow_bye=allow_bye):
                    r = pair(event(n, allow_bye=allow_bye))
                    sizes = sorted((len(p.players) for p in r.pods), reverse=True)
                    self.assertEqual((sizes, len(r.byes)), want)
                    seated = [p for pod in r.pods for p in pod.players] + list(r.byes)
                    self.assertEqual(Counter(seated), Counter(r.tour.players))

    def test_byes_rotate(self):
        tour = event(5, rounds=5)
        rng = random.Random(0)
        had = []
        for _ in range(5):
            (bye,) = pair(tour).byes
            had.append(bye)
            report(tour, rng)
        self.assertEqual(set(had), tour.players)

    def test_13_players_give_a_new_bye_in_round_2(self):
        tour = event(13)
        (first,) = pair(tour).byes
        report(tour, random.Random(0))
        (second,) = pair(tour).byes
        self.assertNotEqual(first, second)


class TestRecords(unittest.TestCase):
    def test_wins_before_draws_and_a_bye_is_a_win(self):
        tour = event(9, rounds=4)
        r = pair(tour)
        (bye,) = r.byes
        winner = r.pods[0].players[0]
        tour.report_win(winner)
        drawers = r.pods[1].players
        tour.report_draw(drawers)
        tour.new_round()
        facts = entrants(tour.tour_round, 4)
        self.assertEqual((facts[bye.uid].wins, facts[bye.uid].short), (1, 1))
        self.assertEqual(facts[bye.uid].record, facts[winner.uid].record)
        self.assertGreater(facts[winner.uid].record, facts[drawers[0].uid].record)
        self.assertEqual(facts[drawers[0].uid].draws, 1)

    def test_game_loss_at_a_table_is_one_lost_round(self):
        tour = event(12)
        r = pair(tour)
        won, drawn, lost = r.pods
        tour.report_win(won.players[0])
        tour.report_draw(drawn.players)
        tour.report_win(lost.players[0])
        penalized = [won.players[0], drawn.players[0], lost.players[1]]
        tour.toggle_game_loss(penalized)
        tour.new_round()
        facts = entrants(tour.tour_round, 4)
        for p in penalized:
            with self.subTest(player=p.name):
                self.assertEqual(p.result(r), p.EResult.LOSS)
                e = facts[p.uid]
                self.assertEqual((e.wins, e.draws, e.played), (0, 0, 1))
                self.assertEqual(e.beaten, set())
                self.assertEqual(len(e.opponents), 3)
                self.assertEqual(e.seats.total(), 1)
        self.assertEqual(facts[lost.players[0].uid].wins, 1)
        self.assertEqual(facts[drawn.players[1].uid].draws, 1)

    def test_scoring_logic_does_not_change_the_pairing(self):
        """Also: it runs under wager scoring, where points are not steps."""
        kwargs = dict(n=22, rounds=4, seat_rule="seat_counts")
        a = event(**kwargs)
        b = event(**kwargs, scoring_logic="ScoringHareruya")
        rng_a, rng_b = random.Random(3), random.Random(3)
        # Core numbers tables by average points, which would differ and so
        # change the order the results are reported in below.
        with mock.patch.object(Round, "sort_pods", lambda self, keep=(): False):
            for _ in range(4):
                self.assertEqual(layout(pair(a)), layout(pair(b)))
                report(a, rng_a)
                report(b, rng_b)
        ratings = b.field_ratings(b.tour_round)
        self.assertNotEqual(ratings, a.field_ratings(a.tour_round))


class TestLots(unittest.TestCase):
    # `printf '7-00000000-0000-0000-0000-00000000000N' | md5sum`, as an
    # integer, modulo 10000.
    SEED_7 = {
        1: 7800, 2: 2303, 3: 2640, 4: 424, 5: 7527,
        6: 1215, 7: 5327, 8: 7889, 9: 580,
    }

    def lots(self, tour):
        r = tour.tour_round
        drawn = r.logic.lots(r, [p.uid for p in tour.players])
        return {uid.int: lot for uid, lot in drawn.items()}

    def test_fixed_for_the_event(self):
        tour = event(9)
        first = pair(tour, 7)
        self.assertEqual(self.lots(tour), self.SEED_7)
        report(tour, random.Random(0), draw_rate=0)
        pair(tour, 8)
        self.assertEqual(self.lots(tour), self.SEED_7)
        pod = first.pods[0]
        winner = next(p for p in pod.players if p not in pod.result)
        tour.report_match(pod, [IGameResult(frozenset({winner.uid}))])
        self.assertEqual(self.lots(tour), self.SEED_7)
        report(tour, random.Random(0))
        tour.drop_player(min(tour.players, key=lambda p: p.uid))
        pair(tour, 9)
        self.assertEqual(self.lots(tour), self.SEED_7)

    def test_first_round_without_a_seed(self):
        tour = event(9)
        pair(tour, 1).seed = None
        report(tour, random.Random(0))
        pair(tour, 7)
        self.assertEqual(self.lots(tour), self.SEED_7)


class TestRematches(unittest.TestCase):
    def test_four_drawn_tables_re_pair_without_rematch(self):
        tour = event(16)
        r = pair(tour)
        for pod in r.pods:
            tour.report_draw(pod.players)
        r = pair(tour)
        met = met_before(tour, 1)
        for pod in r.pods:
            self.assertEqual(rematch_pairs([p.uid for p in pod.players], met), 0)

    def test_random_events(self):
        short_repair = rules._short_repair
        for seed in range(30):
            rng = random.Random(seed)
            n = rng.randint(12, 45)
            mode = rng.choice(["swiss", "power", "random"])
            tour = event(n, rounds=4, mode=mode, allow_bye=rng.random() < 0.5)
            for seq in range(4):
                with self.subTest(seed=seed, n=n, mode=mode, round=seq + 1):
                    before_short = []

                    def spy(small, small_held, large, large_held, gap):
                        if not before_short:
                            before_short.extend(
                                [e.uid for e in t] for t in small + large
                            )
                        return short_repair(small, small_held, large, large_held, gap)

                    with mock.patch.object(rules, "_short_repair", spy):
                        r = pair(tour, seed)
                    tables = [[p.uid for p in pod.players] for pod in r.pods]
                    everyone = [u for t in tables for u in t]
                    everyone += [p.uid for p in r.byes]
                    self.assertEqual(
                        Counter(everyone), Counter(p.uid for p in tour.players)
                    )
                    # The rematch repair leaves nothing a swap could fix. The
                    # short-table repair runs after it and, as in Grindin, may
                    # reopen a swap, but never adds a rematch.
                    met = met_before(tour, seq)
                    repaired = before_short or tables
                    self.assertEqual(swap_removable(repaired, met), 0)
                    self.assertLessEqual(
                        sum(rematch_pairs(t, met) for t in tables),
                        sum(rematch_pairs(t, met) for t in repaired),
                    )
                report(tour, rng)

    def test_same_seed_same_result(self):
        def play(seed):
            tour = event(23, seat_rule="seat_counts")
            rng = random.Random(9)
            out = []
            for _ in range(4):
                out.append(layout(pair(tour, seed)))
                report(tour, rng)
            return out

        random.seed(1)
        first = play(5)
        random.seed(2)  # the global generator must play no part
        self.assertEqual(first, play(5))
        self.assertNotEqual(first, play(6))


class TestSeatRule(unittest.TestCase):
    def test_one_legal_seat_1(self):
        seats = [Counter({1: 1}), Counter({1: 1}), Counter({2: 1}), Counter({1: 2})]
        for seed in range(10):
            self.assertEqual(seat_order(seats, random.Random(seed))[0], 2)

    def test_cheapest_order(self):
        # Each player once in another seat: all can take a new one.
        seats = [Counter({s: 1}) for s in (1, 2, 3, 4)]
        for seed in range(10):
            order = seat_order(seats, random.Random(seed))
            self.assertNotEqual(order[0], 0)
            self.assertTrue(all(seats[i][n] == 0 for n, i in enumerate(order, 1)))

    def test_works_with_any_table_forming(self):
        for logic in ("PairingDefault", OPTION):
            tour = event(16, rounds=4, logic=logic, seat_rule="seat_counts")
            rng = random.Random(2)
            for _ in range(4):
                r = pair(tour)
                first = {p.uid: 0 for p in tour.players}
                for earlier in tour.rounds[: r.seq]:
                    for pod in earlier.pods:
                        first[pod.players[0].uid] += 1
                for pod in r.pods:
                    with self.subTest(logic=logic, round=r.seq + 1, table=pod.table):
                        self.assertEqual(
                            first[pod.players[0].uid],
                            min(first[p.uid] for p in pod.players),
                        )
                report(tour, rng)

    def test_each_rule_puts_its_own_player_in_seat_1(self):
        # Player 0 sat first once and last three times: the worst seats on
        # average. Player 1 is the only one who never sat first.
        history = [(0, 2, 3, 1), (2, 1, 3, 0), (2, 1, 3, 0), (3, 1, 2, 0)]
        for config, expected in (
            ({}, 0),
            ({"seat_rule": "average_seat"}, 0),
            ({"seat_rule": "seat_counts"}, 1),
        ):
            for seed in range(5):
                with self.subTest(config=config, seed=seed):
                    tour = event(4, rounds=5, **config)
                    for seats in history:
                        (pod,) = pair(tour, seed).pods
                        now = [p.uid.int - 1 for p in pod.players]
                        pod.reorder_players([now.index(i) for i in seats])
                        tour.report_draw(pod.players)
                    (pod,) = pair(tour, seed).pods
                    self.assertEqual(pod.players[0].uid.int - 1, expected)


class TestConfig(unittest.TestCase):
    def test_saved_and_reloaded(self):
        tour = event(9, mode="power", seat_rule="seat_counts")
        pair(tour)
        data = json.loads(json.dumps(tour.serialize()))
        self.assertEqual(data["config"]["seat_rule"], "seat_counts")
        self.assertEqual(data["rounds"][0]["logic"], OPTION)
        self.assertEqual(data["config"]["pairing_rounds"][0]["params"], {"mode": "power"})
        loaded = Tournament.inflate(data)
        self.assertEqual(loaded.config.seat_rule, "seat_counts")

    def test_unknown_values_are_refused(self):
        with self.assertRaises(ValueError):
            event(8, seat_rule="fair")
        with self.assertRaises(ValueError):
            pair(event(8, mode="Power"))

    def test_not_offered_with_tables_of_5(self):
        offered = Tournament.selectable_pairing_logics
        self.assertIn(OPTION, offered([4, 3], "CommanderRuleset"))
        self.assertNotIn(OPTION, offered([4, 5, 3], "CommanderRuleset"))


class TestPartialFields(unittest.TestCase):
    def test_hand_filled_tables_stay(self):
        tour = event(15)
        rng = random.Random(0)
        pair(tour)
        report(tour, rng)
        tour.new_round()
        players = sorted(tour.players, key=lambda p: p.uid)
        full, partial = players[:4], players[4:6]
        tour.manual_pod(full)
        tour.manual_pod(partial)
        tour.create_pairings(1)
        r = tour.tour_round
        tables = [set(pod.players) for pod in r.pods]
        self.assertIn(set(full), tables)
        self.assertTrue(any(set(partial) <= t for t in tables))
        seated = [p for pod in r.pods for p in pod.players] + list(r.byes)
        self.assertEqual(Counter(seated), Counter(tour.players))

    def test_repair_moves_only_unreported_tables(self):
        for mode in ("pods", "open"):
            with self.subTest(mode=mode):
                tour = event(21, seat_rule="seat_counts")
                rng = random.Random(4)
                first = pair(tour)
                report(tour, rng, draw_rate=0)
                live = pair(tour)
                done = live.pods[0]
                tour.report_win(done.players[0])
                kept = [p.uid for p in done.players]
                tables = [(p.table, p.cap) for p in live.pods]
                moved = [live.pods[1].players[0], live.pods[2].players[0]]
                winner = next(p for p in first.pods[0].players if p not in first.pods[0].result)
                tour.report_match(
                    first.pods[0], [IGameResult(frozenset({winner.uid}))]
                )
                plan = tour.repair_pairings(moved, mode=mode, apply=True)
                self.assertNotIn(done.table, plan.tables)
                self.assertEqual([p.uid for p in done.players], kept)
                self.assertEqual([(p.table, p.cap) for p in live.pods], tables)
                seated = [p for pod in live.pods for p in pod.players] + list(live.byes)
                self.assertEqual(Counter(seated), Counter(tour.players))
                self.assertTrue(all(len(p.players) == p.cap for p in live.pods))


class RubyRandom:
    """Ruby's Random.new(seed): MT19937 with Ruby's seeding and bounded draw,
    so the parity test draws what Grindin drew."""

    def __init__(self, seed):
        self.r = random.Random()
        if seed < 2**32:  # Ruby: one word -> init_genrand
            mt = [seed]
            for i in range(1, 624):
                mt.append((1812433253 * (mt[-1] ^ (mt[-1] >> 30)) + i) & 0xFFFFFFFF)
            self.r.setstate((3, tuple(mt) + (624,), None))
        else:
            self.r.seed(seed)

    def randrange(self, n):
        limit = n - 1
        while limit:
            v = self.r.getrandbits(32) & ((1 << limit.bit_length()) - 1)
            if v <= limit:
                return v
        return 0

    def shuffle(self, xs):
        for i in range(len(xs), 1, -1):
            j = self.randrange(i)
            xs[i - 1], xs[j] = xs[j], xs[i - 1]


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _grindin_rng(tour_round, purpose, *args):
    seed, number = tour_round.seed, tour_round.seq + 1
    if purpose == "seats":
        return RubyRandom(int(_sha(f"{seed}-{number}-{args[0]}"), 16))
    return RubyRandom(int(_sha(f"{seed}:{number}:pairing")[:8], 16))


class TestGrindinParity(unittest.TestCase):
    """Rounds paired by Grindin Station's own code (commit e5aff574) on a copy
    of it, replayed through the engine: same tables, seats and byes.

    Grindin orders two players with the same lot at random. `tie_first` names
    the player it happened to put first in the saved rounds.
    """

    def test_saved_rounds(self):
        differ = []
        total = 0
        with (
            mock.patch.object(Round, "rng", _grindin_rng),
            # Core renumbers tables by average points; Grindin does not.
            mock.patch.object(Round, "sort_pods", lambda self, keep=(): False),
        ):
            for index, ev in enumerate(json.loads(FIXTURES.read_text())):
                differ += [(index, n) for n in self.replay(ev)]
                total += len(ev["rounds"])
        self.assertEqual(total, 57)
        self.assertEqual(differ, [])

    def replay(self, ev):
        uids = [UUID(u) for u in ev["players"]]
        tour = event(
            uids=uids,
            rounds=ev["n_rounds"],
            mode=ev["mode"],
            allow_bye=ev["uneven"] == "byes",
            max_byes=ev["n_rounds"],
            seat_rule="seat_counts",
        )
        by_uid = {p.uid: p for p in tour.players}
        players = [by_uid[u] for u in uids]
        first = {uids[i] for i in ev.get("tie_first", [])}

        real_lots = PairingMinimizeRematches.lots

        def lots(logic, tour_round, ids):
            drawn = real_lots(logic, tour_round, ids)
            return {u: lot + (u in first) / 2 for u, lot in drawn.items()}

        out = set()
        for number, want in enumerate(ev["rounds"], 1):
            tour.new_round()
            for i in set(want["out"]) - out:
                tour.drop_player(players[i])
            out |= set(want["out"])
            with mock.patch.object(PairingMinimizeRematches, "lots", lots):
                tour.create_pairings(ev["seed"])
            r = tour.tour_round
            tables = [[players[i].uid for i in t] for t in want["tables"]]
            byes = {players[i] for i in want["byes"]}
            if [[p.uid for p in pod.players] for pod in r.pods] != tables or r.byes != byes:
                yield number
                # Carry on from Grindin's round, so later rounds still compare.
                r._byes = {p.uid for p in byes}
                for pod, table in zip(r.pods, tables):
                    pod._players[:] = table
                r.refresh_player_location_map()
            for pod, winners in zip(r.pods, want["winners"]):
                won = [players[i] for i in winners]
                (tour.report_win if len(won) == 1 else tour.report_draw)(won)


class TestTiming(unittest.TestCase):
    def test_100_players(self):
        tour = event(100, rounds=7, seat_rule="seat_counts")
        rng = random.Random(1)
        for _ in range(7):
            start = time.perf_counter()
            pair(tour)
            # A round takes well under a second; the margin is for busy CI.
            self.assertLess(time.perf_counter() - start, 10)
            report(tour, rng)


if __name__ == "__main__":
    unittest.main()

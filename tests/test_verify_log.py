"""python -m src.verify_log: a log's rounds match, differ or cannot be checked."""

import contextlib
import io
import json
import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from uuid import UUID

import src
from src import core, verify_log
from src.core import Round, Tournament, TournamentAction, TournamentConfiguration
from src.interface import IGameResult
from src.verify_log import CANNOT_CHECK, DIFFERS, MATCHES, LogError, verify
from tests.test_reproducibility import GAMES, SEED, _new, play

TournamentAction.LOGF = False  # type: ignore

COMMIT = "c" * 40


def statuses(log: dict) -> list[str]:
    return [c.status for c in verify(log)]


def swap_seats(log: dict, seq: int) -> None:
    players = log["rounds"][seq]["pods"][0]["players"]
    players[0], players[1] = players[1], players[0]


class FairPair:
    """An event as FairPair runs it: every pairing request rebuilds the
    tournament, with a player who left listed as dropped in every round they
    played (engineRequest in its backend/services/engineService.js). The
    export lists them from the round they left in (droppedByRound there)."""

    def __init__(self, config: dict, n_players: int):
        self.config = config
        self.players = [UUID(int=i + 1) for i in range(n_players)]
        self.left: dict[UUID, int] = {}  # player -> round they left in
        self.rounds: list[dict] = []

    def _tournament(self, players: list[UUID], dropped: list[set[UUID]]) -> Tournament:
        t = Tournament(TournamentConfiguration(auto_export=False, **self.config))
        t.add_player([(str(u), u) for u in players])
        for d, out in zip(self.rounds, dropped):
            r = Round(
                t, d["seq"], d["stage"], t.get_pairing_logic(d["logic"]),
                byes=set(d["byes"]), game_loss=set(d["game_loss"]), dropped=out,
                disabled=set(d["disabled"]), seed=d["seed"],
            )
            r.engine_commit = d["commit"]
            t._rounds.append(r.uid)
            t._round = r.uid
            for i, (uids, games) in enumerate(d["pods"]):
                pod = core.Pod(r, i + 1, len(uids))
                r._pods.append(pod.uid)
                for u in uids:
                    pod.add_player(core.Player.get(t, u))
                pod.record_result(games)
            r.refresh_player_location_map()
        return t

    def pair(self) -> None:
        seen: set[UUID] = set()
        dropped = []
        for d in self.rounds:
            played = {u for uids, _ in d["pods"] for u in uids} | d["byes"] | d["game_loss"]
            seen = seen | (played & self.left.keys())
            dropped.append(seen)
        t = self._tournament([u for u in self.players if u not in self.left or u in seen], dropped)
        assert t.create_pairings(seed=SEED)
        t.random_results()
        r = t.tour_round
        assert r is not None
        self.rounds.append({
            "seq": r.seq, "stage": r.stage, "logic": r.logic.name, "seed": r.seed,
            "commit": r.engine_commit, "byes": set(r._byes), "game_loss": set(r._game_loss),
            "disabled": set(r._disabled),
            "pods": [(list(p._players), list(p.games)) for p in r.pods],
        })

    def drop(self, uid: UUID) -> None:
        """During the latest round."""
        self.left[uid] = len(self.rounds)

    def export(self) -> dict:
        return self._tournament(self.players, [
            {u for u, left in self.left.items() if left <= d["seq"] + 1} for d in self.rounds
        ]).serialize()


class TestVerifyLog(unittest.TestCase):
    def setUp(self):
        for module in (core, verify_log):
            patch = mock.patch.object(module, "ENGINE_COMMIT", COMMIT)
            patch.start()
            self.addCleanup(patch.stop)

    def test_engine_log_matches_on_every_round(self):
        for game, (_, _, n_rounds) in GAMES.items():
            with self.subTest(game=game):
                self.assertEqual(statuses(play(game)["saved"]), [MATCHES] * n_rounds)

    def test_round_robin_matches(self):
        for n in (5, 6):
            with self.subTest(n=n):
                rounds = n - 1 + n % 2
                logic = [{"logic": "PairingRoundRobin"}] * rounds
                t = _new(dict(ruleset="Mtg1v1Ruleset", n_rounds=rounds, pairing_rounds=logic), n)
                for _ in range(rounds):
                    t.create_pairings()
                    t.random_results()
                self.assertEqual(statuses(t.serialize()), [MATCHES] * rounds)

    def test_engine_log_with_drops_late_players_losses_and_settings_changes_matches(self):
        for game, (config, n_players, n_rounds) in GAMES.items():
            with self.subTest(game=game):
                random.seed(SEED)
                t = _new(config, n_players)
                for i in range(n_rounds):
                    t.create_pairings(seed=SEED if i == 0 else None)
                    t.random_results()
                    live = t.tour_round
                    assert live is not None
                    if i == 0:
                        t.add_player("Late", uid=UUID(int=99))
                        t.drop_player(live.pods[0].players[0])
                        if game == "commander":
                            t.config.seat_rule = "seat_counts"  # type: ignore
                    elif i == 1:
                        # Dropped after the round was made, before it is paired.
                        t.new_round()
                        t.drop_player(live.pods[0].players[-1])
                    elif i == 2:
                        t.drop_player(t.get_standings()[0])  # a finalist
                self.assertEqual(statuses(t.serialize()), [MATCHES] * n_rounds)

    def test_swapped_seats_differ(self):
        for game, (config, n_players, n_rounds) in GAMES.items():
            with self.subTest(game=game, swapped="live"):
                # By hand in the live round: later rounds were paired after it.
                random.seed(SEED)
                t = _new(config, n_players)
                for i in range(n_rounds):
                    t.create_pairings(seed=SEED if i == 0 else None)
                    if i == 1:
                        assert t.tour_round is not None
                        players = t.tour_round.pods[0]._players
                        players[0], players[1] = players[1], players[0]
                    t.random_results()
                checks = verify(t.serialize())
                self.assertEqual(
                    [c.status for c in checks], [MATCHES, DIFFERS] + [MATCHES] * (n_rounds - 2)
                )
                self.assertIn("table 1 (1 of", checks[1].reason)
            with self.subTest(game=game, swapped="file"):
                # In the file: later rounds are compared with the edited history.
                log = play(game)["saved"]
                swap_seats(log, 1)
                with mock.patch.object(
                    verify_log, "_pair_again", wraps=verify_log._pair_again
                ) as pair_again:
                    checks = verify(log)
                self.assertEqual([c.status for c in checks[:2]], [MATCHES, DIFFERS])
                self.assertNotIn(CANNOT_CHECK, [c.status for c in checks])
                self.assertLessEqual(n_rounds, pair_again.call_count)

    def test_changed_bye_differs(self):
        log = play("commander")["saved"]
        r = log["rounds"][0]
        pod = r["pods"][0]
        r["byes"][0], pod["players"][0] = pod["players"][0], r["byes"][0]
        pod["games"] = [{"winners": [pod["players"][0]]}]
        check = verify(log)[0]
        self.assertEqual(check.status, DIFFERS)
        self.assertIn("byes", check.reason)

    def test_no_seed_or_another_commit_cannot_be_checked(self):
        log = play("commander")["saved"]
        # Even where the seating was changed by hand.
        for seq in range(3):
            swap_seats(log, seq)
        del log["rounds"][0]["seed"]
        del log["rounds"][1]["engine_commit"]
        log["rounds"][2]["engine_commit"] = "d" * 40
        checks = verify(log)
        self.assertEqual([c.status for c in checks[:3]], [CANNOT_CHECK] * 3)
        for check, word in zip(checks, ("seed", "does not say", "d" * 40)):
            self.assertIn(word, check.reason)
        with mock.patch.object(verify_log, "ENGINE_COMMIT", None):
            self.assertEqual(set(statuses(log)), {CANNOT_CHECK})

    def test_unfinished_rounds_cannot_be_checked(self):
        config, n_players, _ = GAMES["commander"]
        t = _new(config, n_players)
        t.create_pairings(seed=SEED)
        t.random_results()
        t.create_pairings()
        assert t.last_round is not None
        self.assertEqual(statuses(t.serialize()), [MATCHES, MATCHES])
        t.rounds[0].pods[0].reset_result()
        self.assertEqual(statuses(t.serialize()), [MATCHES, CANNOT_CHECK])
        t.last_round.reset_pods()
        self.assertIn("not paired", verify(t.serialize())[1].reason)

    def test_round_seated_by_hand_cannot_be_checked(self):
        t = _new(dict(ruleset="Mtg1v1Ruleset", n_rounds=3), 4)
        players = list(t.players)
        t.manual_pod(players[:2])
        t.manual_pod(players[2:])
        self.assertIn("no seed", verify(t.serialize())[0].reason)
        assert t.last_round is not None
        t.last_round.reset_pods()
        t.create_pairings(seed=SEED)
        self.assertEqual(statuses(t.serialize()), [MATCHES])
        t.last_round.reset_pods()
        t.manual_pod(players[:2])
        t.manual_pod(players[2:])
        check = verify(t.serialize())[0]
        self.assertEqual(check.status, CANNOT_CHECK)
        self.assertIn("does not say which engine commit", check.reason)

    def test_undone_correction_leaves_the_live_round_checkable(self):
        t = _new(dict(
            ruleset="CatanRuleset", n_rounds=3, top_cut=0,
            pairing_rounds=[{}, {}, {"ruleset_params": {"eliminate_below_wins": 1}}],
        ), 12)

        def report(pod: core.Pod, winner: core.Player) -> None:
            points = tuple((p.uid, 10 if p is winner else 2) for p in pod.players)
            t.report_match(pod, [IGameResult(frozenset({winner.uid}), points)])

        t.create_pairings(seed=SEED)
        first = t.tour_round
        assert first is not None
        winners = [pod.players[0] for pod in first.pods]
        others = [p for pod in first.pods for p in pod.players[1:]]
        for pod, winner in zip(first.pods, winners):
            report(pod, winner)
        for i, winner in enumerate(winners):
            t.manual_pod([winner, *others[3 * i:3 * i + 3]])
        second = t.tour_round
        assert second is not None
        report(second.pods[0], second.pods[0].players[1])
        report(second.pods[1], winners[1])
        report(second.pods[2], winners[2])
        t.create_pairings()
        before = t.serialize()
        self.assertEqual(statuses(before)[2], MATCHES)
        # A fifth player with a win: tables of 3 and 4 cannot seat five.
        with self.assertRaises(ValueError):
            report(second.pods[1], second.pods[1].players[1])
        after = t.serialize()
        self.assertEqual(after["rounds"][2], before["rounds"][2])
        self.assertEqual(statuses(after)[2], MATCHES)

    def test_fairpair_export_with_a_drop(self):
        """Drop, bye, game loss and top cut, see FairPair above."""
        random.seed(SEED)
        # A bye each Swiss round, so also one for a player who then leaves.
        event = FairPair(dict(pod_sizes=[4], max_byes=3, n_rounds=4, top_cut=4), 15)
        event.pair()
        event.rounds[0]["game_loss"] = {event.rounds[0]["pods"][0][0][3]}
        event.pair()
        event.drop(event.rounds[1]["pods"][1][0][1])
        event.pair()
        event.pair()
        event.pair()
        log = event.export()
        self.assertEqual([len(r["dropped"]) for r in log["rounds"]], [0, 1, 1, 1, 1])
        self.assertTrue(log["rounds"][0]["byes"])
        self.assertTrue(log["rounds"][0]["game_loss"])
        self.assertEqual(log["rounds"][4]["stage"], 4)
        checks = verify(log)
        # The top cut is seated by standings alone, so the drop lists do not matter.
        self.assertEqual([c.status for c in checks], [MATCHES] * 5)
        self.assertEqual(["FairPair" in c.reason for c in checks], [False, False, True, True, False])
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(d, "log.json")
            path.write_text(json.dumps(log))
            self.assertEqual(verify_log.main([str(path)]), 0)
        self.assertIn("Round 3: matches - reproduced with FairPair's live drop lists", out.getvalue())
        # A seat changed by hand after the drop is still found.
        swap_seats(log, 3)
        check = verify(log)[3]
        self.assertEqual(check.status, DIFFERS)
        self.assertIn("table 1 (1 of 3)", check.reason)

    def test_fairpair_player_who_left_before_round_one(self):
        random.seed(SEED)
        event = FairPair(dict(n_rounds=3), 16)
        event.left[event.players[0]] = 1
        for _ in range(3):
            event.pair()
        checks = verify(event.export())
        self.assertEqual([c.status for c in checks], [MATCHES] * 3)
        self.assertEqual([bool(c.reason) for c in checks], [False, True, True])

    def test_leaves_no_tournament_behind(self):
        log = play("mtg")["saved"]
        before = set(Tournament.CACHE)
        verify(log)
        log["rounds"][1]["pods"][0]["games"] = 1
        with self.assertRaises(LogError):
            verify(log)
        self.assertEqual(set(Tournament.CACHE), before)


class TestBadFiles(unittest.TestCase):
    def _run(self, content: bytes | None) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "log.json")
            if content is not None:
                path.write_bytes(content)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = verify_log.main([str(path)])
        return code, out.getvalue(), err.getvalue()

    def test_broken_files_give_one_line_errors(self):
        good = play("commander")["saved"]

        def broken(change) -> bytes:
            log = json.loads(json.dumps(good))
            change(log)
            return json.dumps(log).encode()

        cases = {
            "missing": (None, "Cannot read"),
            "empty": (b"", "not valid JSON"),
            "cut off": (json.dumps(good).encode()[:500], "not valid JSON"),
            "binary": (b"\xff\xfe\x00", "not valid JSON"),
            "deep": (b"[" * 200_000, "not valid JSON"),
            "a list": (b"[]", "Not a valid tournament log"),
            "other JSON": (b'{"a": 1}', "Not a valid tournament log"),
            "no config": (broken(lambda x: x.pop("config")), "Not a valid tournament log"),
            "bad uid": (broken(lambda x: x["players"][0].update(uid="x")), "Not a valid"),
            "stranger": (broken(lambda x: x["players"].pop()), "player list"),
            "seated twice": (
                broken(lambda x: x["rounds"][0]["pods"].append(x["rounds"][0]["pods"][0])),
                "seats a player twice",
            ),
            "round missing": (broken(lambda x: x["rounds"].pop(0)), "has seq 1"),
            "too many rounds": (broken(lambda x: x["config"].update(n_rounds=10**9)), "rounds"),
        }
        for name, (content, message) in cases.items():
            with self.subTest(name):
                code, out, err = self._run(content)
                self.assertEqual((code, out, err.count("\n")), (2, "", 1))
                self.assertIn(message, err)

    def test_huge_file(self):
        with mock.patch.object(verify_log, "MAX_BYTES", 2**20):
            code, _, err = self._run(b" " * (2**20 + 1))
        self.assertEqual(code, 2)
        self.assertIn("larger than 1 MB", err)
        with mock.patch.object(verify_log, "MAX_PLAYERS", 5):
            code, _, err = self._run(json.dumps(play("commander")["saved"]).encode())
        self.assertEqual(code, 2)
        self.assertIn("13 players", err)

    def test_command_output(self):
        with mock.patch.object(core, "ENGINE_COMMIT", COMMIT), mock.patch.object(
            verify_log, "ENGINE_COMMIT", COMMIT
        ):
            log = play("mtg")["saved"]
            code, out, _ = self._run(json.dumps(log).encode())
            self.assertEqual((code, out), (0, "".join(f"Round {i}: matches\n" for i in range(1, 6))))
            swap_seats(log, 4)
            code, out, _ = self._run(json.dumps(log).encode())
            self.assertEqual(code, 1)
            self.assertIn("Round 5: differs - the engine does not make table 1 (1 of 1)\n", out)
            log["rounds"][0]["engine_commit"] = "\x1b[2J\nRound 1: matches"
            _, out, _ = self._run(json.dumps(log).encode())
            self.assertIn("Round 1: cannot check - it was paired by engine commit ?[2J?Round", out)
            self.assertEqual(out.count("\n"), 5)


class TestEngineCommit(unittest.TestCase):
    def test_only_a_clean_checkout_of_the_engine_names_its_commit(self):
        def git(*args: str) -> str:
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
            return subprocess.run(
                ["git", "-C", root, *identity, *args],
                env=env, capture_output=True, text=True, check=True,
            ).stdout.strip()

        with tempfile.TemporaryDirectory() as root:
            module = Path(root, "src", "__init__.py")
            module.parent.mkdir()
            module.write_text("")
            env = {k: v for k, v in os.environ.items() if k != "EDH_ENGINE_COMMIT"}
            with mock.patch.object(src, "__file__", str(module)), mock.patch.dict(
                os.environ, env, clear=True
            ):
                self.assertIsNone(src._engine_commit())  # no repository
                git("init", "-q")
                git("add", ".")
                git("commit", "-qm", "x")
                self.assertEqual(src._engine_commit(), git("rev-parse", "HEAD"))
                Path(root, "notes.txt").write_text("not engine code")
                self.assertEqual(src._engine_commit(), git("rev-parse", "HEAD"))
                module.write_text("changed = 1")
                self.assertIsNone(src._engine_commit())
                os.environ["EDH_ENGINE_COMMIT"] = "given"
                self.assertEqual(src._engine_commit(), "given")
            # A copy of the engine inside another project's repository.
            vendored = Path(root, "vendor", "src", "__init__.py")
            vendored.parent.mkdir(parents=True)
            vendored.write_text("")
            git("add", ".")
            git("commit", "-qm", "y")
            with mock.patch.object(src, "__file__", str(vendored)), mock.patch.dict(
                os.environ, env, clear=True
            ):
                self.assertIsNone(src._engine_commit())


if __name__ == "__main__":
    unittest.main()

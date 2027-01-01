"""Plays the engine-made logs that e2e.mjs checks in the docs page.

    EDH_ENGINE_COMMIT=<commit> PYTHONPATH=. python tests/docs_log_check/make_logs.py

The commit must be on the engine's master branch and be the code that runs, so
that the page, which fetches the engine from GitHub at that commit, pairs each
round as this did. See README.md in this directory.
"""
import random
import sys
from pathlib import Path
from uuid import UUID

from src.core import Tournament, TournamentAction, TournamentConfiguration

OUT = Path(__file__).parent / "fixtures"


def commander() -> None:
    TournamentAction.LOGF = str(OUT / "commander.json")
    random.seed(7)  # only simulated results use the global generator
    t = Tournament(TournamentConfiguration(auto_export=False, pod_sizes=[4, 3], allow_bye=True, n_rounds=3, top_cut=4))
    t.add_player([(f"P{i:02d}", UUID(int=i + 1)) for i in range(13)])
    for i in range(4):
        t.create_pairings(seed=4242 if i == 0 else None)
        t.random_results()


def one_v_one() -> None:
    TournamentAction.LOGF = str(OUT / "one-v-one.json")
    random.seed(11)
    t = Tournament(TournamentConfiguration(auto_export=False, ruleset="Mtg1v1Ruleset", n_rounds=4, top_cut=8))
    t.add_player([(f"M{i:02d}", UUID(int=100 + i)) for i in range(21)])
    while t.create_pairings(seed=99 if not t.rounds else None):
        t.random_results()
        if len(t.rounds) >= 7:
            break


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (commander if sys.argv[1:] != ["1v1"] else one_v_one)()

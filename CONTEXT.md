# Context

This file is the project's ubiquitous language: terms that would otherwise
trip up a reader because the code's usage is narrower, stricter, or just
different from the plain-English word. It is vocabulary, not design — for
how the pieces fit together see `CLAUDE.md`'s Architecture section.

Entries without an `Invariant:` line have nothing non-obvious to add, so
they aren't listed — this is not a full data dictionary, only terms with a
genuine trap get an entry.

## Pod

A group of players paired to play a match together in a given round.
See [Usage](README.md#usage) for Commander's configuration restrictions.
A match is one or more games (see "Game vs. match" below), with exactly
one game for Commander.

**Lives in:** `src/core.py` (`Pod`), `src/interface.py` (`IPod`)
**Invariant:** `config.pod_sizes` is an ordered preference list, not a set —
earlier sizes are preferred over later ones (Commander defaults to `[4, 3]`,
so 4 is preferred and 3 is the fallback; 1v1 tournaments use `[2]`).
`Tournament.get_pod_sizes()` walks that order depth-first, taking as much of
the earliest size as it can before trying the next; when the remaining
players are fewer than the smallest configured size, it uses a bye (if
`config.allow_bye` and the shortfall fits `config.max_byes`) rather than
backtrack to a later, evenly-dividing size — so a 6-player Commander event
configured as `[4, 3]` pairs one pod of 4 plus 2 byes, while `[3, 4]` pairs
two pods of 3, because the leading size decides before the bye limit does.
List order must survive the config dialog, the CLI, and saved-tournament
JSON unchanged — never sort `pod_sizes`. A pairing algorithm must also
declare which sizes it supports via `SUPPORTED_POD_SIZES` — see that entry
below.

## Game vs. match

A **match** is a round's pod-level outcome — what standings, pairing, and
scoring see (`Pod.result_type`/`Pod.done`). A **game** is one hand played to
a single win/draw/loss. `Pod.games` (a tuple of `IGameResult`) is the
match's whole report, validated and set as a unit by
`Pod.record_result()`/`Tournament.report_match()` — see "Match report"
below. There is no per-game append API: a new report always **replaces**
the pod's previous one, it never appends to it.

Whether a match needs more than one game to decide it is a **ruleset**
question, not a pairing-logic one — see "Ruleset" below.
`Mtg1v1Ruleset.games_to_win` (`src/logic/mtg/Mtg1v1Ruleset.params.yaml`,
default `2`, best-of-3) is a per-round `ruleset_params` override
(`config.pairing_rounds[seq].ruleset_params` /
`config.playoff_rounds[stage].ruleset_params`), read through
`IRuleset._param(tour_round, "games_to_win")`. `CommanderRuleset` has no
such parameter at all: every Commander pod's report is exactly one game,
so `Pod.result_type` is just that one game's outcome.

Do not confuse this with `Round._game_loss` (also spelled "game_loss" in
the JSON format's `rounds[].game_loss`) — that's an unrelated, round-level
*match*-loss penalty (e.g. a no-show) with zero games played, despite the
name.

**Lives in:** `src/core.py` (`Pod.games`, `Pod.record_result`,
`Pod.result_type`), `src/interface.py` (`IGameResult`),
`src/logic/mtg/Mtg1v1Ruleset.params.yaml`

## Match report

The complete, whole-match content of `Pod.games`, set in one call to
`Pod.record_result()` (or the `Tournament.report_match()` /
`report_win()` / `report_draw()` actions that go through it). Reporting a
match again — correcting a mistake, or replacing an in-progress report —
**replaces** the previous report outright; there is no way to append one
game to an existing report. `IRuleset.validate_report()` decides whether a
given report is valid for a pod (seat count, per-game winners, a ruleset's
own rules like `games_to_win`); `IRuleset.match_winners()` derives the
match's winner(s) from an already-valid report.

**Lives in:** `src/core.py` (`Pod.record_result`, `Round.record_result`,
`Tournament.report_match`), `src/interface.py`
(`IRuleset.validate_report`, `IRuleset.match_winners`)

## Correction and repair

A **correction** is a match report, a result reset or a game-loss toggle for a
pod in the round *before* the last one
(`Tournament.report_match`/`reset_result`/`toggle_game_loss` refuse anything
older).
Standings are never cached, so it moves them at once. It goes through the
pod's own round, never `tour_round`: `Round.record_result` also clears the
winners' bye and game loss in the round it is called on. When the last
round's field came from the corrected standings (a later playoff round, or a
ruleset's `swiss_eliminations`) and the correction changes that field or
its seeding, the correction pairs that round again in full, and is refused
once any of its tables has reported (a
[walkover](docs/tournament-log-spec.md#drops-and-game-losses-in-playoffs) is
not a report). A correction that leaves the field and
seeding as they were leaves the round alone.

While a top cut stands (its round has tables, or only byes), Swiss results are
**locked**: every edit of a Swiss round's results (corrections,
`report_win`, `report_draw`, `toggle_bye`, `random_results`, `delete_pod`,
`toggle_game_loss`, `move_player_to_pod`, `bench_players`) raises `ValueError`
naming the top cut, via `Tournament._check_swiss_unlocked`. Resetting the cut
round's pods or deleting it unlocks them again, and pairing again remakes the
cut from the current standings. A leaver of a top cut redo stays disabled
before the cut either way.

A **top cut redo** is `Tournament.redo_top_cut(players)`, the organizer's
explicit choice when a player goes home as the cut starts: the leaver drops
and is disabled before the cut, and the cut is made again from the final
Swiss standings, so the next-ranked player comes in. It is allowed only until a
table of the cut's first round reports (a walkover is not a report), and it
is logged as `dropped` plus `disabled_before_cut`, nothing else. A plain drop
never brings anyone in. In Commander and 1v1 it breaks MTR 2.10, so its
**integrity warning** (an `IntegrityWarning`: code, summary, reason, rule; see the
log spec's "Integrity warnings") quotes the rule. The engine refuses the redo
until the warning's code is passed in `confirmed`, and the app asks as a
"Tournament integrity warning".

A **repair** is `Tournament.repair_pairings(players, mode, apply)`: after a
correction, it moves as few players as possible in an ordinary Swiss last
round (never a round robin, whose pairings ignore results). Only players at
unreported tables, or with a bye, move, and table numbers stay. Modes are
`REPAIR_MODES`. `apply=False` returns the `RepairPlan` and leaves the round unchanged. The `pods` and `open` modes
hand a *partial* field to the round's own pairing logic, so a pairing
logic must pair only the `players` it is given, never
`tour_round.active_players`.

**Lives in:** `src/core.py` (`Tournament._correct`,
`Tournament.repair_pairings`, `RepairPlan`)

## Ruleset

The plugin kind that owns one game's rules: which match reports are
valid, how a match's winner is derived, the default Swiss pairing logic, whether and
how seats get auto-balanced (`SEAT_BALANCING`, `assign_seats`), and the playoff plan for
a given `top_cut`. Selected by
`config.ruleset` (default `"CommanderRuleset"`); the discovery mechanism
is identical to `IPairingLogic`/`IScoringLogic` — see that entry below.

**Lives in:** `src/interface.py` (`IRuleset`), `src/logic/<game>/rules.py`
**Invariant:** A tournament's ruleset is fixed once it has any pods, byes,
or game losses (`Tournament.__validate_config` rejects a config-setter
change past that point) — a result must never be re-read under a
different game's rules mid-tournament.
For standings ownership, see the `IPairingLogic` / `IScoringLogic` /
`IRuleset` entry below.

## Victory points (VP)

The score each player gets in a Catan game, stored per player in
`IGameResult.scores`. The winner must reach `victory_points` (default 10) and
everyone else must finish below it. Only the Catan ruleset requires them.

**Lives in:** `src/interface.py` (`IGameResult.scores`),
`src/logic/catan/rules.py` (`CatanRuleset.validate_report`)

## Finishing place

A player's rank in one Catan game, by victory points (1st = most). Tied
players share the better place. `ScoringCatan` counts a player's 2nd and 3rd
places as tiebreakers.

**Lives in:** `src/logic/catan/scoring.py` (`finishing_places`)

## VP%

A Catan tiebreaker: the sum over a player's games of their VP divided by the
table's VP total, kept as an exact `Fraction` (the rules ask for 16 decimals, so
near-ties must not flip). A 3-player table adds a dummy fourth score, the mean of
the three rounded half-up (Python's `round()` rounds half to even, so do not use
it). It uses the reported VP, while the VP tiebreaker before it caps each game at
`victory_points`.

**Lives in:** `src/logic/catan/scoring.py` (`vp_share`, `dummy_score`)

## Preliminary schedule

Catan's games 1-3 (rule 1.1.6). `PairingCatanPrelim` plans them together at
game 1, ignoring results: different opponents first, then rotating play order.
Each round seats its game from the plan. The plan is not saved; it is
recomputed from the seed of the plan's first round, that round and its
seated players.

**Lives in:** `src/logic/catan/matching.py` (`PairingCatanPrelim.plan`)
**Invariant:** A plan holds only while the seated players stay the same and
every round is seated as planned. A drop, a late player or a hand change to
seating (a swap, pods filled by hand) re-plans the remaining games, with the
actual earlier seating as history. The plan's params come from its first
round. Every
random choice uses the seeded `random.Random`, never the global one, or a
reload gives a different plan.

## Elimination

Catan's cut before game 4 of an event with 80 or more players (rule 1.1.5):
on a Swiss round whose `eliminate_below_wins` ruleset param is set (1 on game
4), players with fewer game wins are disabled before the round is paired. It is
not a top-cut stage: how many continue varies, the round still counts as a
preliminary game toward wins, VP and VP%, and eliminated players keep their
Swiss rank instead of dropping below the players who continue.

**Lives in:** `src/logic/catan/rules.py` (`CatanRuleset.swiss_eliminations`),
`src/core.py` (`Round.create_pairings` calls the hook)
**Invariant:** An eliminated player is disabled, never dropped: they stay in
the standings and their history stays. The round keeps its eliminations apart
from the players disabled earlier or by hand, and pairing it again replaces
only the eliminations.

## Stage

`Round.stage` / `config.top_cut`'s non-zero values are the number of
players still in contention when that stage begins (`TOP_4`, `TOP_8`,
…) — not a size specific to any one game. The same stage value produces a
different pod layout per ruleset: Commander's `TOP_4` is one 4-player pod
(`PairingTopCut`); MTG's `TOP_4` is two 2-player pods, a semifinal
(`PairingBracket`). Which stage values a ruleset accepts as `top_cut` is
that ruleset's `PLAYOFFS` mapping's keys.

**Lives in:** `src/core.py` (`Round.Stage`, `TournamentConfiguration.TopCut`)

## Round

One full cycle of pairing every active player into pods and recording
results, before standings are recomputed.

**Lives in:** `src/core.py` (`Round`), `src/interface.py` (`IRound`)

## Bye

A player who could not be seated in a pod this round (odd player count, or a
scheduled opponent who is out) and receives bye points instead of playing.

**Lives in:** `src/core.py` (`TournamentConfiguration.allow_bye`,
`max_byes`)
**Invariant:** `max_byes` caps the byes one Swiss round may give, not the byes
one player gets across the tournament — exceeding it changes pairing
behavior, it isn't just a display limit. It does not limit a pairing logic
that sets `WALKOVER_BYES` (`src/interface.py`).

## `IHashable` / `CACHE`

The base class every core domain object (`Player`, `Pod`, `Round`,
`Tournament`, …) inherits from, giving it a UUID (`uid`) and O(1) lookup by
that UUID.

**Lives in:** `src/interface.py` (`IHashable`)
**Invariant:** `CACHE` is a **class-level** dict (`dict[UUID, IHashable]`),
shared across every subclass unless a subclass redeclares it — instantiating
an object registers it in `CACHE` as a side effect of `__init__`, it isn't
opt-in.

## `TournamentAction`

The decorator (`@TournamentAction.action()`) that wraps every mutating
`Tournament` method to auto-persist the tournament's state to JSON after the
method runs.

**Lives in:** `src/core.py` (`TournamentAction`)
**Invariant:** `TournamentAction.LOGF` is a *class attribute*, not
per-instance — it's global mutable state for "where to write the log."
Tests that build a `Tournament` must set `TournamentAction.LOGF = False` at
module top, or a real log file gets written under `logs/` during the test
run. By default (`None`) each tournament logs to its own file,
`Tournament.log_path` or `logs/tournament_<uid>.json`; the GUI sets it to
`DEFAULT_LOGF = "logs/default.json"`.

## `IPairingLogic` / `IScoringLogic` / `IRuleset`

The three extension points for tournament behavior: how players get
grouped into pods (`IPairingLogic`), how results become points and standings
with scoring-specific tiebreakers (`IScoringLogic`), and how one game's rules decide what a valid
result is, who won, and the Swiss/playoff structure (`IRuleset` — see the
"Ruleset" entry above). All three are auto-discovered — for each game
directory under `src/logic/`, a `matching.py`/`scoring.py`/`rules.py`
module is picked up without touching core or GUI code.

The [`IScoringLogic` interface](src/interface.py) defines the standings
extension contract. For each algorithm's standings behavior, see
[Scoring logic](docs/tournament-log-spec.md#scoring-logic).

**Lives in:** `src/interface.py`, `src/logic/<game>/matching.py`,
`src/logic/<game>/scoring.py`, `src/logic/<game>/rules.py`
**Invariant:** A new implementation is *not* offered to the config GUI
unless `IS_COMPLETE = True` is set — an in-progress algorithm left at the
default `IS_COMPLETE = False` stays invisible rather than half-working.
**Invariant:** Game directories never import from each other. Code two
games share (`CommonPairing`, `CommonScoring`, `FixedPointsScoring`) lives
in `src/logic/common/` (`tests/test_logic_layout.py` enforces this).

## `SUPPORTED_POD_SIZES`

A tuple on a pairing-logic or scoring-logic class limiting which pod sizes
(3, 4, 5, …) it will be offered for; `None` means "any size." Both
`IPairingLogic` and `IScoringLogic` carry it independently — a scoring
formula tied to 1v1 (e.g. `Scoring1v1`) and a pairing algorithm tied to 1v1
(e.g. `Pairing1v1`) each declare their own tuple, so neither leaks into a
tournament of the wrong pod size on its own.

**Lives in:** `src/interface.py` (`IPairingLogic.SUPPORTED_POD_SIZES`,
`IScoringLogic.SUPPORTED_POD_SIZES`, `supports_pod_sizes()` on each)
**Invariant:** Must be set deliberately for any algorithm that can't handle
every pod size — the adaptive default pairing logic checks this to decide
what it's allowed to fall back to, and the config GUI checks both
`Tournament.selectable_pairing_logics()`/`selectable_scoring_logics()` to
filter their dropdowns, so leaving it `None` on an algorithm that actually
can't handle 3-player pods is a silent correctness bug, not just a GUI
omission.

## `RULESETS`

A tuple of ruleset names on a pairing-logic or scoring-logic class: the
algorithm is offered only under those rulesets. `None` (the default) means
every ruleset. A game's own logic sets it so it stays out of other games'
selector lists even when the pod sizes match (Catan's logics, for 3-4 player
pods, set `("CatanRuleset",)` and so never show for Commander).

**Lives in:** `src/interface.py` (`IPairingLogic.RULESETS`,
`IScoringLogic.RULESETS`), filtered by
`Tournament.selectable_pairing_logics()`/`selectable_scoring_logics()`
**Invariant:** It filters what is offered, not what runs: a name set
explicitly in the config, or picked by a ruleset's `swiss_pairing_logic` or
`PLAYOFFS`, is still looked up by name. With no ruleset given, a logic that
sets `RULESETS` is never offered.

## `SELECTABLE`

Whether a pairing-logic class is offered as a user choice, in the config GUI
and in `param_catalog`'s `pairing_logics`.

**Lives in:** `src/interface.py` (`IPairingLogic.SELECTABLE`)
**Invariant:** Top-cut pairing logic (`PairingTopCut`) sets
`SELECTABLE = False` — it's chosen automatically by tournament stage, not by
the user, even though `IS_COMPLETE = True`. Don't add a top-cut algorithm to
a user-facing picker; that's the tournament stage's job.

## `<ClassName>.params.yaml` sidecar

The YAML file next to a scoring/pairing/ruleset class that is the source
of truth for that algorithm's (or ruleset's) parameter names, defaults,
types, ranges, and GUI widget hints — a ruleset's sidecar works exactly
like a pairing or scoring one, e.g. `Mtg1v1Ruleset.params.yaml`'s
`games_to_win`. Tournament configuration fields have one too:
`src/TournamentConfiguration.params.yaml` for the shared fields, and each
game's `CONFIG_CLASS` sidecar (e.g. `CommanderConfiguration.params.yaml`)
for its game fields. `python -m src.param_catalog` prints every spec as JSON.

**Lives in:** `src/param_spec.py`, `src/logic/<game>/<ClassName>.params.yaml`
**Invariant:** A hardcoded default inside the Python class is *not*
authoritative once a sidecar exists — the sidecar is what the config GUI
reads to build widgets, so a param added only in code without updating the
sidecar won't be configurable and may silently diverge from what's shown.

_Avoid:_ don't restate sidecar values in `CLAUDE.md` or other docs — they
drift; point at the sidecar file instead.

## `<Ruleset>.setup.yaml` setup profile

The YAML file next to a ruleset class that tells a front end (FairPair) how
to set up an event of that ruleset: its category, formats, round timer,
byes, points, report kind and table companion. Loaded into
`IRuleset.SETUP_PROFILE` and exported by `python -m src.param_catalog`.

**Lives in:** `src/setup_profile.py`, `src/logic/<game>/<Ruleset>.setup.yaml`
**Invariant:** A category is a profile field, not a game directory: `mtg`
spans `commander/` and `mtg/`. The loader rejects a profile whose `byes`
disagree with the ruleset's `BYES_REQUIRED`/`DEFAULT_ALLOW_BYE` or whose
structure names a top cut missing from `PLAYOFFS`.

# Tournament Log Format Specification

This page specifies the JSON file format that EDH_matchmaker uses to save
and load tournament state. Any program can use this page to read or write
compatible files, without reading the EDH_matchmaker source code.

## Status of this document

This page describes format version `1.4`, the format that EDH_matchmaker
writes today. [Known gaps](#known-gaps-and-open-decisions) lists the parts
of the format that a stricter cross-software standard must still decide.

### Requirement words

This page uses two words for requirements:

- **must** — a conforming file has to include the field or follow the
  rule.
- **optional** — a field can be absent. Each optional field states its
  default when absent.

## File semantics

A tournament log file is a full snapshot of one tournament. It is not an
event log or a change history.

Each save overwrites the complete file with the current state. The file
holds no record of earlier states.

### Write procedure

A writer must not write the target path directly. Direct writes leave a
truncated, unreadable file if the process stops mid-write.

A writer must use this procedure instead:

1. Write the full JSON document to a temporary file in the same
   directory as the target path.
2. Rename the temporary file onto the target path with an atomic
   rename operation (for example, POSIX `rename()`, or Python's
   `os.replace()`).

This format defines no file-locking or multi-writer protocol. If two
processes write the same path at the same time, the last rename wins and
the other writer's update is lost silently. Treat each file path as
having a single writer.

## Top-level object

| Field | Type | Required | Description |
|---|---|---|---|
| `format_version` | string | optional (default `"1.0"`) | The format version this file follows. See [Format versioning](#format-versioning). |
| `generator` | object | optional | Identifies the software that wrote the file. See below. |
| `created_at` | string (ISO 8601) | optional | When the tournament was first created. Absent in files written before format `1.0`. |
| `updated_at` | string (ISO 8601) | optional | When this file was last written. |
| `uid` | string (UUID) | must | The tournament's unique ID. |
| `config` | object | must | Tournament rules and settings. See [The config object](#the-config-object). |
| `players` | array of object | must | Every player in the tournament. See [Player objects](#player-objects). |
| `rounds` | array of object | must | Every round played, in order. See [Round objects](#round-objects). |

`generator`, when present, is an object with these fields:

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | must (within `generator`) | Name of the software that wrote the file, for example `"EDH_matchmaker"`. |
| `version` | string | optional | Version of the software that wrote the file. EDH_matchmaker writes its engine version (`src.__version__`, for example `"4.1.0.dev0"`) from format `1.4` on. See [Reproducibility](#reproducibility). |

### Format versioning

A reader must accept a file with no `format_version` field as `"1.0"`.

A reader must not reject a file whose `format_version` is a known older
version (`"1.0"`, `"1.1"`, `"1.2"`, `"1.3"`) - attempt to read it without warning, since
format changes are expected to stay additive (new optional fields) for
the foreseeable future. Only a `format_version` this reader does not
recognize at all warrants a warning. A breaking change bumps
`format_version` and documents the break on this page.

#### `1.0` → `1.1`

`config.win_points`, `bye_points`, `draw_points`, `wager_percent`,
`wagering_starting_points`, `draw_redistribution_fraction`,
`draw_distribution_shape`, `redistribute_discarded_draw_points`, and
`draw_discard_pod_fraction` moved from flat `config` fields into
`config.scoring_params`, nested by whichever scoring algorithm reads them.
See [The `config` object](#the-config-object) and [Scoring
logic](#scoring-logic). A `1.1` reader must also accept a `1.0` file with
these nine fields still flat on `config` (see [Scoring
logic](#scoring-logic) for exactly which fields belong to which
algorithm) and treat them as the equivalent `scoring_params` entries. A
`1.1` writer always writes the nested form.

#### `1.1` → `1.2`

Purely additive - a `1.1` file is already a valid `1.2` file:

- `config.ruleset`, `config.playoff_rounds`, and
  `pairing_rounds[].ruleset_params` (see [The `config`
  object](#the-config-object) and [Rulesets](#rulesets)).
- `pods[].games` entries changed shape, from a bare UID array to
  `{"winners": [...]}` (see [Pod objects](#pod-objects)) - never released
  before this version, so no compatibility burden.
- New `top_cut` / `stage` values `2` (`TOP_2`) and `8` (`TOP_8`) - see
  [`top_cut` and `stage` values](#top_cut-and-stage-values). A `1.1`
  reader would reject these two values; a `1.2` reader must accept them.
- `config.snake_pods` is deprecated as of `1.2`: still readable, never
  written. A `1.2` writer instead pins round 2's Swiss pairing explicitly
  via `pairing_rounds[1].logic` when it needs `PairingDefault` there -
  round 2 defaults to `PairingSnake` otherwise. See `snake_pods` in
  [The `config` object](#the-config-object).

#### `1.2` → `1.3`

Purely additive - a `1.2` file is already a valid `1.3` file. Every saved
file now carries `format_version` `"1.3"`, whether or not it uses the new
field:

- `pods[].games[].scores`: optional per-player score for that game (see
  [Pod objects](#pod-objects)). Commander and 1v1 MTG never write it.
- `players[].decklist` is now optional: a writer omits it when no decklist is
  recorded, and no longer writes `null`. A reader still accepts a missing key
  and `null` as the same thing.

#### `1.3` → `1.4`

Purely additive - a `1.3` file is already a valid `1.4` file. Every saved
file now carries `format_version` `"1.4"`:

- `rounds[].seed` and `generator.version` (see
  [Reproducibility](#reproducibility)). A file without round seeds still
  loads; its next pairing draws a new seed.
- `rounds[].engine_commit` (see [Reproducibility](#reproducibility)).
- `rounds[].seat_rule` (see [Seat rule](#seat-rule)).
- `rounds[].schedule` (see [`PairingRoundRobin`](#pairingroundrobin)).
- `rounds[].disabled_before_cut` and `rounds[].cut` (see [Round
  objects](#round-objects)).
- `walkover` on a game object (see [Pod objects](#pod-objects)).

### Reproducibility

With the same engine code, `config`, `players` (with their `uid`s), the `rounds`
played so far (each with its `seed`, and round 1 with its `schedule` if it has
one) and the next round's seed are enough to
reproduce the next round's pairing. No other state is needed: a program can
build a new tournament from these fields alone, rebuild the earlier rounds
from their pods, results and seeds without pairing them, and pair the next
round with its seed, and it gets the same pods, seat order and byes as the
run that wrote the file. Pairing the same round again (for example after
undoing it) with the same seed and inputs also gives the same result.
Reproduction needs the same engine code, since a later version may pair
differently. `generator.version` is too coarse for that: it stays the same
between releases, and it names the program that wrote the file, not the one that
paired each round. So each round also records the git commit of the engine that
last paired it, as a full hash (`rounds[].engine_commit`). EDH_matchmaker writes
it if it runs from a git checkout without changes in `src/`. Elsewhere, set the
environment variable `EDH_ENGINE_COMMIT` to the commit before the start. If the
commit is not known, the field is absent. A program that stores rounds itself
and rebuilds them to write a log must store this field with each round.

[Check a tournament log](verify-log.md) describes the command that pairs each
round of a log again and compares the result.

The seed belongs to a round, not to the tournament: there is no top-level
seed. Each round records the seed it was paired with (`rounds[].seed`). (A
[`PairingRoundRobin`](#pairingroundrobin) reads only the seed of the round that
makes its draw.) The
seed for a pairing comes from the caller, or else from this rule:

1. If the caller passes a seed, the round uses it. Passing a different seed
   gives a different pairing.
2. If not, a round that already has a seed (it is being paired again) keeps
   it.
3. If not, the round takes the previous round's seed.
4. If there is no previous round, or it has no seed (a file written before
   format `1.4`), a new seed is drawn at random.

Each random choice in a round (byes, shuffles, seat tie-breaks, MTG
tie-breaks) uses its own `random.Random`, seeded with a string made of the
round's `seed` and stable keys only: the round's `seq` and `stage`, a digest of
the round's inputs, and the choice's purpose (for a seat tie-break, also the
table). The digest covers the players taking part (their sorted `uid`s) and
every earlier round's stage, pods (players in seat order), games, byes, game
losses, dropped and disabled players. Identical inputs give the identical
draw. Any change, such as a player added or dropped or a result changed, gives
an independent draw, not a slightly shifted one. There are two exceptions. The
lots of [`PairingMinimizeRematches`](#pairingminimizerematches) depend only on
the first saved round `seed` and the player's `uid`, so they stay the same for
the whole event, whatever seed a later round has. The Catan preliminary plan
has its own seed, made from the `seed` of the plan's first round, that
round and its field, and ignores results by rule. A round whose `seed`
differs from the previous round's starts a new plan; a
carried-forward seed does not (see [`PairingCatanPrelim`](#pairingcatanprelim)).
No choice depends on how many draws came before it, and players are always
taken in `uid` order before a random choice or a tie-break, never in the
order they were added.

The pairing depends on the players' `uid`s, which are inputs, and never on
the `uid`s of the tournament, its pods or its rounds, which are random
UUIDs. A player added without a `uid` also gets a random UUID, so two fresh
runs that add the same names are not identical. Reproduce from the log, or
from inputs that include each player's `uid`. Seating is deterministic for a
given seed and inputs.

In Python:

- **Next round:** pass the seed when you pair, with
  `tournament.create_pairings(seed=n)`. Without `seed=`, the rule above
  applies.
- **Stateless rebuild:** add each player with its logged `uid`
  (`tournament.add_player(name=..., uid=UUID(...))`). Rebuild each earlier
  round with its logged seed (`Round(..., seed=rounds[k]["seed"])`). For a round
  robin, also set round 1's `schedule` attribute from the log. Then call
  `create_pairings(seed=...)` for the next round.

### Minimal example

```json
{
  "format_version": "1.1",
  "generator": {"name": "EDH_matchmaker"},
  "created_at": "2026-08-21T10:00:00+00:00",
  "updated_at": "2026-08-21T10:05:00+00:00",
  "uid": "11111111-1111-1111-1111-111111111111",
  "config": {
    "pod_sizes": [2],
    "allow_bye": true,
    "n_rounds": 1,
    "max_byes": 1,
    "auto_export": false,
    "standings_export": {
      "fields": [0, 2, 4],
      "format": 0,
      "dir": "./logs/standings.txt"
    },
    "global_wr_seats": [0.2470, 0.1928, 0.1672, 0.1458],
    "top_cut": 0,
    "scoring_logic": "ScoringDefault",
    "scoring_params": {
      "win_points": 3,
      "bye_points": 3,
      "draw_points": 1
    }
  },
  "players": [
    {"uid": "aaaaaaaa-0000-0000-0000-000000000001", "name": "Alice"},
    {"uid": "aaaaaaaa-0000-0000-0000-000000000002", "name": "Bob"}
  ],
  "rounds": [
    {
      "tour": "11111111-1111-1111-1111-111111111111",
      "seq": 0,
      "stage": 0,
      "logic": "PairingRandom",
      "uid": "bbbbbbbb-0000-0000-0000-000000000001",
      "dropped": [],
      "disabled": [],
      "byes": [],
      "game_loss": [],
      "pods": [
        {
          "uid": "cccccccc-0000-0000-0000-000000000001",
          "tour_round": "bbbbbbbb-0000-0000-0000-000000000001",
          "table": 1,
          "cap": 2,
          "result": ["aaaaaaaa-0000-0000-0000-000000000001"],
          "players": [
            "aaaaaaaa-0000-0000-0000-000000000001",
            "aaaaaaaa-0000-0000-0000-000000000002"
          ]
        }
      ]
    }
  ]
}
```

This example holds two players, one round, and one pod. Alice won the
pod (see [Pod objects](#pod-objects) for how `result` encodes a win, a
draw, or a pending game).

## The `config` object

| Field | Type | Description |
|---|---|---|
| `pod_sizes` | array of int | The tournament's pod sizes, ordered (first = most preferred), for example `[4, 3]`. The pairing logic fills pods at the first size before falling back to the next. These sizes also decide which pairing logics a round may use - see [Pairing logic](#pairing-logic). |
| `allow_bye` | bool | If `true`, a leftover player can receive a bye instead of a pod. |
| `snake_pods` | bool | **Deprecated** (read, never written): old logs used this to choose round 2's Swiss pairing. Round 2 is always `PairingSnake` now (`CommanderRuleset.swiss_pairing_logic`); a reader encountering `snake_pods: false` in an old file should treat round 2 as `PairingDefault` instead (this implementation pins it via `pairing_rounds[1].logic` on load). Absent in files written by this version. |
| `n_rounds` | int | Number of Swiss rounds. |
| `max_byes` | int | Most byes a Swiss round may give when `allow_bye` is `true`, counting the byes already given when late players are paired into it. It does not limit the byes one player gets across the tournament, nor the byes of a [`PairingRoundRobin`](#pairingroundrobin). |
| `auto_export` | bool | If `true`, the writer also produces the plain-text exports described in [Adjacent outputs](#adjacent-outputs-not-part-of-this-format). Does not affect this JSON format. |
| `standings_export` | object | See below. |
| `global_wr_seats` | array of float | `CommanderRuleset` only; optional, default in `CommanderConfiguration` (`src/logic/commander/rules.py`). Win rate per seat, seat 1 first; `1 - sum` is the draw rate. Drives simulated results and seat balancing. Older writers stored it for every ruleset; other rulesets ignore it. |
| `seat_rule` | string | `CommanderRuleset` only; optional, default `"average_seat"`. The tournament-wide way Swiss tables are put in seat order: `average_seat` or `seat_counts`. A round may override it with `pairing_rounds[].ruleset_params.seat_rule`; what seated each round is `rounds[].seat_rule`. See [Seat rule](#seat-rule). A reader that predates it ignores it and seats by `average_seat`. |
| `match_wr_seats` | array of float | `Mtg1v1Ruleset` only; optional, default in `Mtg1v1Configuration` (`src/logic/mtg/rules.py`). Relative chance each seat (play, draw) wins a decided simulated match. |
| `match_draw_rate` | float | `Mtg1v1Ruleset` only; optional, default in `Mtg1v1Configuration`. Chance a simulated Swiss match ends drawn (playoff matches never draw). |
| `seat_win_rates` | array of float | `CatanRuleset` only; optional, default in `CatanConfiguration` (`src/logic/catan/rules.py`). Relative chance each seat (play order, first player first) wins a simulated game; a 3-player pod uses the first three entries. |
| `top_cut` | int | The playoff cut size. See [`top_cut` and `stage` values](#top_cut-and-stage-values). `0` means no playoff cut (Swiss only). |
| `scoring_logic` | string | optional, default `"ScoringDefault"`. Which algorithm computes player points and standings tiebreakers. See [Scoring logic](#scoring-logic). |
| `scoring_params` | object | optional, default `{}`. Parameters for whichever algorithm `scoring_logic` names - field names, types, and defaults are owned by that algorithm, not by this format. See [Scoring logic](#scoring-logic) for the fields each shipped algorithm reads. |
| `pairing_rounds` | array of object | optional, default `[]`. The pairing configuration per Swiss round, one object per round: `{"logic": <name or null>, "params": {<field>: value}, "ruleset_params": {<field>: value}}`. `logic` is the pairing-logic name (or `null` / a missing/short list to use the ruleset's adaptive default - see [Rulesets](#rulesets)). `params` holds that pairing logic's overrides; a missing field uses the logic's default. `ruleset_params` holds the tournament's ruleset's overrides for this round (for example a per-round match format); a missing field uses the ruleset's default, except `seat_rule` (see [Seat rule](#seat-rule)). A configured `logic` should support the tournament's `pod_sizes` - see [Pairing logic](#pairing-logic). Top-cut rounds ignore `logic`/`params`, but not `ruleset_params` - see `playoff_rounds`. |
| `ruleset` | string | optional, default `"CommanderRuleset"`. Which class owns this tournament's game rules: match-report validation, match winners, and the playoff plan. See [Rulesets](#rulesets). |
| `playoff_rounds` | object | optional, default `{}`. Ruleset param overrides per playoff stage, keyed by stage value as a string (see [`top_cut` and `stage` values](#top_cut-and-stage-values)): `{"<stage>": {"ruleset_params": {<field>: value}}}`. A stage not in the ruleset's current playoff plan is ignored. |

`standings_export` fields:

| Field | Type | Description |
|---|---|---|
| `fields` | array of int | Which standings columns to include. See [`StandingsExport.Field` values](#standingsexportfield-values). |
| `format` | int | Output format for the standings export. See [`DataExport.Format` values](#dataexportformat-values). |
| `dir` | string | File path for the standings export. Not part of this JSON format — see [Adjacent outputs](#adjacent-outputs-not-part-of-this-format). |

These values are this implementation's defaults, given for reference.
A conforming file must set every `config` field explicitly, except
`scoring_params` keys - each is optional and defaults per-algorithm
(see [Scoring logic](#scoring-logic)); a reader must not assume a
default for a missing `config` field otherwise.

## Player objects

Each entry in the top-level `players` array:

| Field | Type | Description |
|---|---|---|
| `uid` | string (UUID) | The player's unique ID. Unique within this file. |
| `name` | string | Display name. |
| `decklist` | string or `null` (optional) | Omitted when no decklist is recorded; older files may write `null`, which readers must accept. Free text, commonly a URL to the player's decklist. This format places no constraint on its content. See [Known gaps](#known-gaps-and-open-decisions). |

A player object holds no per-round state. Seating, results, byes, drops,
and game losses all live on the round and pod objects instead. To find a
player's status in a given round, search that round's `dropped`,
`disabled`, `byes`, and `game_loss` arrays, and that round's `pods`
arrays, for the player's `uid`.

## Round objects

Each entry in the top-level `rounds` array:

| Field | Type | Description |
|---|---|---|
| `tour` | string (UUID) | The parent tournament's `uid`. |
| `seq` | int | Round number, starting at `0`. |
| `stage` | int | Which stage of the tournament this round belongs to. See [`top_cut` and `stage` values](#top_cut-and-stage-values). |
| `logic` | string | Name of the pairing algorithm that built this round's pods. See [`logic` values](#logic-values). |
| `uid` | string (UUID) | The round's unique ID. Unique within this file. |
| `dropped` | array of string (UUID) | Players who left the tournament as of this round, before the next round was created. A later drop is not added to earlier rounds. Files from older versions can list a later drop in earlier rounds too. |
| `disabled` | array of string (UUID) | Players still in the tournament but not eligible to play this round, for example players eliminated from a playoff cut. |
| `disabled_before_cut` | array of string (UUID) | Optional. Written for playoff rounds, for every round of a ruleset with Swiss eliminations, and for any other round in which a disabled player has dropped. Players disabled before this round's own cut: by an earlier round's cut, or by hand. Unlike `disabled`, it also lists those who dropped afterwards. Pairing the round again keeps them disabled. If absent, a reader takes the players in `disabled`; for a round that makes a cut, only those that the previous round also disabled. |
| `cut` | array of string (UUID) | Optional, absent until a pairing makes the round's cut. Everyone that the cut left out. Where a playoff cut leaves out players who had already dropped or were already disabled, it lists them too. A finalist who dropped after the cut was locked is not left out. If absent together with `disabled_before_cut`, a reader takes `disabled`, and for a playoff round also the dropped players who have no seat, bye or game loss in it. |
| `byes` | array of string (UUID) | Players who received a bye this round instead of a pod. |
| `game_loss` | array of string (UUID) | Players who received a game loss this round. |
| `seed` | integer | Optional. The seed this round was paired with. Absent before format `1.4`, and for a round not paired yet. See [Reproducibility](#reproducibility). |
| `engine_commit` | string | Optional. The git commit of the engine that paired this round; absent if not known. See [Reproducibility](#reproducibility). |
| `seat_rule` | string | Optional, `CommanderRuleset` Swiss rounds only. The seat rule that seated this round: `average_seat` or `seat_counts`. See [Seat rule](#seat-rule). |
| `schedule` | array of string (UUID) or null | Optional, round 1 of a [`PairingRoundRobin`](#pairingroundrobin) only, absent until it is drawn. The player with each number in the round robin; `null` is the bye. |
| `pods` | array of object | The pods played this round. See [Pod objects](#pod-objects). |

### Pod objects

Each entry in a round's `pods` array:

| Field | Type | Description |
|---|---|---|
| `uid` | string (UUID) | The pod's unique ID. Unique within this file. |
| `tour_round` | string (UUID) | The parent round's `uid`. |
| `table` | int | Table number, for display and seating. |
| `cap` | int | Maximum number of players this pod holds. |
| `result` | array of string (UUID) | The pod's *match* outcome, derived from `games`. See below. |
| `games` | array of object | optional, default `[]`. The pod's whole match report: one object per completed game, in play order, `{"winners": [<uid>, ...]}`. A new report always **replaces** the previous one - see [Match report](#match-report) below. |
| `players` | array of string (UUID) | Players seated at this pod, in seat order. |

A game object may also hold `scores`, optional and absent by default: an
array of `[<uid>, <int>]` pairs, one per scored player, sorted by UID
(for example victory points in a game that scores them). A reader must
accept a game without `scores`. When a player is removed from a pod's
report, that player's pair is removed too.

A game object may also hold `walkover`, optional and absent by default:
`true` if the software gave the win because every other player at the table was
out (see [Drops and game losses in
playoffs](#drops-and-game-losses-in-playoffs)). A reported game never has it.

Each game object's `winners` array encodes that game's outcome by how many
player UIDs it holds (`minItems: 1` - an empty array is not a valid game;
"no game played yet" is simply an empty `games` array):

- **One UID** — that player won the game.
- **Two or more UIDs** — a draw among those players.

`result` is the pod's *match* outcome — what standings, pairing, and
scoring read — derived from `games` by the tournament's ruleset (see
[Rulesets](#rulesets)): under `CommanderRuleset`, `games` always holds
exactly one game and `result` is simply that game's `winners`. An empty
`games` array means the match is pending, and `result` is empty. A reader
that only needs the final outcome can read `result` directly and ignore
`games` entirely, since `result` is always kept consistent with it.

#### Match report

A **match report** is the complete, whole-match content of `games` set in
one write. Reporting a match again (correcting a mistake, or replacing an
in-progress report) **replaces** `games` outright - this format does not
support appending one game to an existing report. Game order within one
report carries no meaning beyond what the ruleset assigns it.

A player UID listed in the round's `byes` array does not need to appear
in any pod that round.

## Rulesets

`config.ruleset` names the class (a `src/logic/<game>/rules.py` `IRuleset`
implementation) that owns this tournament's game-specific rules: which
match reports are valid for a pod (`games`, see [Pod objects](#pod-objects)
above), how a match's winners are derived from a report, and the playoff
plan for a given `top_cut`. A reader that only displays `pods[].result`
and `rounds[].byes`/`game_loss` does not need to know the ruleset.
Replaying a playoff plan depends on the ruleset. Swiss standings order
and tiebreaker export columns belong to the selected scoring logic.

A ruleset can also opt in to three shared hooks. Each default keeps core's
existing behaviour, so Commander and 1v1 Magic are unchanged:

- `DEFAULT_ALLOW_BYE` (default `true`) is the `config.allow_bye` default of a
  new tournament under that ruleset, and what the GUI configuration dialog
  resets the allow-bye checkbox to when the game is changed.
- `playoff_standings(tour, tour_round)` (default `None`) is asked first by
  `Tournament.get_standings` for a playoff round. A returned list is the
  standings; `None` runs core's built-in playoff ordering.
- `swiss_eliminations(tour_round, standings)` (default: no one) is called
  when a Swiss round after the first is paired, with the previous round's
  standings. Returned players are disabled like a top-cut cut: they sit out
  the round but stay ranked. Pairing the round again replaces its
  eliminations. As with top cut, a player disabled or enabled by hand stays
  so, except that a new cut can leave out a player enabled by hand. The cut of
  a playoff round that has pods, or whose remaining finalists all have byes,
  stands: enabling a player it left out takes effect when the round is paired
  again in full.

A round that makes such a cut saves it in `disabled_before_cut` and `cut`.

### Drops and game losses in playoffs

The top cut is locked when the last Swiss round ends. A player in the top cut
who took part in the last Swiss round (a seat, a bye or a game loss) and then
drops keeps their place: nobody is brought in or moved up, also when the pods
are reset and the round is paired again. A player who dropped and has no seat,
bye or game loss in the last Swiss round gets no place, and the next player
takes it. The same applies to a player who was disabled, also if they dropped
afterwards. After the first playoff round the places belong to the winners and
bye holders of the previous round; a player who lost never returns. Under
`CommanderRuleset` and `Mtg1v1Ruleset` (the engine's built-in playoff order),
every player the top cut left out ranks below every player who holds a place
in it in the standings after a playoff round, in Swiss order, also if their
Swiss rank was inside the cut. `CatanRuleset` orders its playoff standings as
described under [`CatanRuleset`](#catanruleset).

An organizer can redo the top cut with `Tournament.redo_top_cut(players)`
(the desktop app's "Redo top cut without ..." on a cut player). Each named
player must hold a place in the cut; they drop and are disabled before the cut
(in the round's `dropped` and `disabled_before_cut`; there is no other record,
and the log format does not change). The cut is then made again from the final
Swiss standings: the next-ranked player who took part in the last Swiss round
comes in, passing over any player below the cut who has already dropped (a
dropped player cannot come back in; such a player is listed in
`disabled_before_cut` too), the seeds below move up and the tables are drawn again. It is
allowed from the end of the Swiss until a table of the first playoff round
reports; a walkover is not a report, so a plain drop can still become a
redo. After that, in a later playoff round, or for a player with no place, it
raises `ValueError` and changes nothing. A plain drop keeps the lock described
above. The leaver ranks first among the players the cut left out.

The redo is an [integrity warning](#integrity-warnings) action, code
`top_cut_redo`: `Tournament.preview_redo_top_cut(players)` returns its warning,
and `redo_top_cut(players, confirmed=["top_cut_redo"])` refuses with
`IntegrityWarningUnconfirmed` until it is confirmed. Commander and 1v1 cite
MTR 2.10 in it (`IRuleset.INTEGRITY_RULES`); Catan cites no rule.

If a playoff table is drawn, the player in seat 1 of that table (the first UID
in the pod's `players`) takes the place, or wins the event if the table is the
final. Only a game loss passes the place to the next seat among the drawn
players. If every drawn player has a game loss, nobody advances from that
table. A drop never passes the place on: it stays with that seat, and is empty
in the next round. Players who advance by a draw are seeded after the bye
holders and the table winners in the next round.

A finalist who is out (dropped, or with a game loss) when a round is paired
leaves their seat empty. The other places do not change, and a player left
alone at a table gets a bye. When a paired table has only one player who has
not dropped and has no game loss, and it has no report yet, that player wins
it: `games` gets one game with that UID as its only winner, no `scores` and
`walkover: true`, under every ruleset. A later report replaces it. Taking back
the game loss that caused it clears it, and so does a game loss for its winner:
if everyone at the table is out, the table has no result. A winner who only
drops keeps it. A playoff round whose remaining
finalists all have byes has no pods. It is finished when the round before it
is. Once the cut stands, Swiss results are locked, so a correction to the last Swiss round is refused until the cut round's tables are reset or deleted; the round before a later pod-less playoff round can still be corrected and pair it again.

### `CommanderRuleset`

The default (`config.ruleset` absent or `"CommanderRuleset"`).
The loader validates configuration before cache reuse on every load attempt.
See [Usage](../README.md#usage) for Commander configuration restrictions.
These restrictions do not reject saved two-player pods from manual edits.

Every pod's `games` holds exactly one game. That game's `winners` is the
match `result` directly. Standings follow the selected
[scoring logic](#scoring-logic).

### `Mtg1v1Ruleset`

Rules for 1v1 Magic tournaments (`config.ruleset: "Mtg1v1Ruleset"`), pod
size `2` only. `games_to_win` (default `2`, best of three) is a
`ruleset_params` field for this ruleset - see the `config` table and
`src/logic/mtg/Mtg1v1Ruleset.params.yaml` for its default, range, and
description; it can be overridden per Swiss round
(`pairing_rounds[i].ruleset_params`) or per playoff stage
(`playoff_rounds[stage].ruleset_params`).

A pod's `games` is that match's whole report: each game's `winners` holds
one UID (that player won the game) or both seated UIDs (a draw). A valid
report has at least one game, no player's single-game win count exceeding
`games_to_win`, and not both players reaching it - a report may end below
`games_to_win` when a round's time limit is called (a `1-0` at the time
limit is valid; a `2-2` tied outcome at `games_to_win: 2` is not, and
neither is an over-cap `3-0`). The match `result` is derived by tallying
single-winner games: the sole leader is the match winner; a tied leader
count (including an all-drawn report) is a match draw.

`src/logic/mtg/mtr-1v1-spec.md` has the full Magic Tournament Rules
citations this implements; this page states only what changes the wire
format's validity, not the rules text itself.

### `CatanRuleset`

Rules for Catan tournaments (`config.ruleset: "CatanRuleset"`), pod sizes
`3` and `4` only (default `[4, 3]`, no seat balancing, `allow_bye` defaults to
`false` because 3-player pods absorb remainders). Its default scoring logic is
[`ScoringCatan`](#scoringcatan). Its default Swiss pairing is
[`PairingCatanPrelim`](#pairingcatanprelim), or
[`PairingCatanSerpentine`](#pairingcatanserpentine) for a round whose
`eliminate_below_wins` is set.

`victory_points` (default `10`) and `eliminate_below_wins` (default `0`, off)
are `ruleset_params` fields; see `src/logic/catan/CatanRuleset.params.yaml`.
`seat_win_rates` is a `config` field that only drives simulated results
(`src/logic/catan/CatanConfiguration.params.yaml`).

A pod's `games` holds exactly one game with exactly one UID in `winners`;
there are no draws. The game's `scores` is required and lists every seated
player's victory points (VP), and no one else. A valid report has the winner at
`victory_points` or more and every other player below it. A win reported
without VP (`report_win`) is refused. The match `result` is the game's
`winners`. The one exception is a playoff table won because every other
player at it is out (see [Drops and game losses in
playoffs](#drops-and-game-losses-in-playoffs)): its game has no `scores`.

#### Catan structure

The organizer sets `n_rounds`, `top_cut` and any elimination round in the
config; nothing is derived from the player count. `recommended_structure` in
`src/logic/catan/rules.py` gives the structure of rules 1.1.3 and 1.1.5, and
pairing game 1 logs a warning when the event has fewer than 12 players or its
config differs from it. The warning comes from the Catan pairing logics
(`PairingCatanPrelim`, `PairingCatanSerpentine`), once per tournament and set of
warnings, so re-pairing game 1 does not repeat it. A generic pairing logic picked
by hand for game 1 (e.g. `PairingRandom`) skips the check:

| Players | `n_rounds` | Elimination | `top_cut` | Playoffs |
|---|---|---|---|---|
| 12-28 | `3` | none | `4` | A final of the top 4. |
| 29-79 | `3` | none | `16` | Serpentine semifinals of the top 16, then a final of the four semifinal winners. |
| 80+ | `4` | `eliminate_below_wins: 1` on round 4 (`pairing_rounds[3].ruleset_params`) | `16` | As for 29-79. |

28 players follow rule 1.1.5 ("12-28"), not rule 1.1.12 ("12 to 27"). The
variant format with several preliminary events (rule 1.2) is not supported:
run each preliminary event as its own tournament and seed the top-16 event by
hand.

**Elimination.** On a Swiss round whose `eliminate_below_wins` is above `0`,
every active player with fewer game wins than that in the earlier rounds is
disabled before the round is paired (the `swiss_eliminations` hook, see
[Rulesets](#rulesets)). An eliminated player is listed in the round's
`disabled` set, sits out every later round and stays in the standings, ranked
by the Swiss scoring. The round is seated by
[`PairingCatanSerpentine`](#pairingcatanserpentine) and still counts as a
preliminary game for wins, VP and VP%.

**Playoffs.** `top_cut` accepts `4`, `7`, `10`, `13` and `16`. All use the `PairingTopCut`
logic (the one `CommanderRuleset` uses, named in `PLAYOFFS`). At `TOP_16` it
seats the semifinals in a snake by rank: Table 1 = ranks 1, 8, 9, 16 ...
Table 4 = ranks 4, 5, 12, 13 (rule 1.1.10). At `TOP_4` all four players share
one pod. Seat order in `players` is the standings order, the order players
pick seats (rule 1.1.12). The winner of each semifinal table advances to the
final. Top cuts 7, 10 and 13 are not in the rules; they copy
`CommanderRuleset`: a play-in round (`TOP_7`, `TOP_10` or `TOP_13`) where the
top 3, 2 or 1 seeds have a bye, then a final of the four who advance. Tables
are seeded as in Commander (top 7: 4, 5, 6, 7; top 10: 3, 6, 7, 10 and 4, 5, 8,
9; top 13: 2, 7, 8, 13 and 3, 6, 9, 12 and 4, 5, 10, 11). A field smaller than
the cut still pairs, with smaller tables. The rule 1.1.5 warning still reports
these cuts as off the recommended structure.

**Playoff standings (rule 1.4.4).** After a playoff round, the players seated
in it come first, grouped by their finishing place at their table: after the
semifinals, places 1-4 are the winners, 5-8 the 2nds, 9-12 the 3rds and 13-16
the 4ths; after the final, places 1-4 follow the final table. Players tied on
VP at a table share the better place, so a group can be larger and the next
one smaller. A finalist with a bye counts as a winner and ranks ahead of the round's
winners, in seed order, so seed 1 picks its final seat first. After a play-in or semifinal round,
players tied on a final place keep the earlier round's order (the play-in
winners' extra game would otherwise lift them above the top seeds). Otherwise, within a place, the rule 1.4.2 tiebreakers (total VP, VP%, 2nds,
3rds, then the UID order as the lot) over the preliminary and playoff games so
far decide; a final-table game adds the same to every player tied on it.
Everyone else keeps the previous round's order, so after the final, places
5-16 stay as the semifinals set them. Until every table of the playoff round
has reported, the previous round's standings stand. A semifinalist who drops
from a table ranks after the players who played.

## Integrity warnings

An action the engine allows but an official rule may forbid is guarded by an
integrity warning, so an organizer decides knowingly and no interface can skip
it. The warning is an `IntegrityWarning` (`src/interface.py`):

| Field | Meaning |
|---|---|
| `code` | Stable name of the kind of warning, e.g. `top_cut_redo`. |
| `summary` | What will happen, in a sentence. |
| `reason` | Why it is a warning; quotes the rule when one is broken. |
| `rule` | The `IntegrityRule` (`id`, `text`) it breaks, or none. |

`to_dict()` gives the JSON form (those fields plus `title`, always "Tournament
integrity warning"), for wrappers such as FairPair. A ruleset names the rule a
code breaks in `IRuleset.INTEGRITY_RULES`; a code with no entry still warns,
without a rule. A guarded action has a preview method returning its warnings
(and raising `ValueError` when the action is refused), and the action takes
`confirmed`, the codes the organizer confirmed. If a warning's code is missing,
it raises `IntegrityWarningUnconfirmed` (a `ValueError` with the `warnings`)
and changes nothing. The engine logs each confirmed warning at warning level.
Warnings are not saved in the tournament log. The only guarded action so far
is the top cut redo (see Drops and game losses in playoffs).

## Enum reference

The fields below carry integer values over the wire. A reader must
treat each value as fixed: renumbering any of them is a breaking change
that requires a new `format_version`.

### `top_cut` and `stage` values

`config.top_cut` and `rounds[].stage` share one value set. `top_cut`
names its zero value `NONE`; `stage` names the same value `SWISS`. A
non-zero value is the number of players still in contention when that
playoff stage begins - not a Commander-specific size. Each ruleset
accepts only some of these values as `top_cut` (its `PLAYOFFS` plan's
keys - see [Rulesets](#rulesets)); `rounds[].stage` can hold any of them,
whichever the tournament's ruleset produced.

| Value | `top_cut` name | `stage` name | Meaning | Accepted by |
|---|---|---|---|---|
| 0 | `NONE` | `SWISS` | No playoff cut / a Swiss round. | every ruleset |
| 2 | `TOP_2` | `TOP_2` | Top-2 (final) playoff. | `Mtg1v1Ruleset` |
| 4 | `TOP_4` | `TOP_4` | Top-4 playoff. | `CommanderRuleset`, `Mtg1v1Ruleset`, `CatanRuleset` |
| 7 | `TOP_7` | `TOP_7` | Top-7 playoff. | `CommanderRuleset`, `CatanRuleset` |
| 8 | `TOP_8` | `TOP_8` | Top-8 playoff. | `Mtg1v1Ruleset` |
| 10 | `TOP_10` | `TOP_10` | Top-10 playoff. | `CommanderRuleset`, `CatanRuleset` |
| 13 | `TOP_13` | `TOP_13` | Top-13 playoff. | `CommanderRuleset`, `CatanRuleset` |
| 16 | `TOP_16` | `TOP_16` | Top-16 playoff. | `CommanderRuleset`, `Mtg1v1Ruleset`, `CatanRuleset` |
| 40 | `TOP_40` | `TOP_40` | Top-40 playoff: 8 byes (seeds 1-8) and 8 pods of 4; the 8 byes and 8 pod winners form `TOP_16`. | `CommanderRuleset` |

### `StandingsExport.Field` values

Column identifiers used in `config.standings_export.fields`:

| Value | Name |
|---|---|
| 0 | `STANDING` |
| 1 | `ID` |
| 2 | `NAME` |
| 3 | `RECORD` |
| 4 | `RATING` |
| 5 | `WINS` |
| 6 | `OPP_BEATEN` |
| 7 | `OPP_POINTRATE` |
| 8 | `UNIQUE` |
| 9 | `POINTRATE` |
| 10 | `GAMES` |
| 11 | `SEAT_HISTORY` |
| 12 | `AVG_SEAT` |

These values only affect the plain-text standings export (see
[Adjacent outputs](#adjacent-outputs-not-part-of-this-format)). They do
not change how this JSON format itself is read.

### `DataExport.Format` values

Used in `config.standings_export.format`:

| Value | Name |
|---|---|
| 0 | `PLAIN` |
| 2 | `CSV` |
| 3 | `JSON` |

Value `1` is not assigned. Reserve it; do not assign it a new meaning.

### Derived result values

These two value sets are not stored anywhere in the file as integers.
They describe the outcomes a reader computes from `pods[].result` and
the round's `byes`/`game_loss` arrays, given here so implementations
agree on names when they report results back to a user.

Per-pod result, derived from `pods[].result` as described in
[Pod objects](#pod-objects):

| Name | Meaning |
|---|---|
| `PENDING` | `result` is empty. |
| `WIN` | `result` holds exactly one UID. |
| `DRAW` | `result` holds two or more UIDs. |

Per-player result for one round, derived by checking, in order, whether
the player's UID appears in that round's `game_loss` array, any pod's
`result` array, the round's `byes` array, or none of those:

| Name | Meaning |
|---|---|
| `LOSS` | Player UID is in the round's `game_loss` array, or is seated in a pod but not in that pod's `result` array once the pod has a result. |
| `DRAW` | Player UID is in a pod's `result` array alongside one or more other UIDs. |
| `WIN` | Player UID is the sole entry in a pod's `result` array. |
| `BYE` | Player UID is in the round's `byes` array. |
| `PENDING` | The player's pod has an empty `result` array. |

### `logic` values

`rounds[].logic` names the pairing algorithm that built the round, for
example `"PairingRandom"` or `"PairingSnake"`. This format treats it as
a vendor-extension string: a reader can display or log it, but must not
depend on values beyond the two shown here matching any specific
behavior. See [Known gaps](#known-gaps-and-open-decisions).

## Identifiers

Every `uid` field is a UUID, given as a string in canonical
8-4-4-4-12 hyphenated form (for example
`"aaaaaaaa-0000-0000-0000-000000000001"`).

A conforming file must give every player, pod, and round a `uid` that
is unique within that file. The tournament's own top-level `uid` must
be unique across every file a reader expects to handle at once, since
files are commonly compared or merged by tournament ID.

This format defines no required relationship between a `uid` and any
previously seen file, database row, or in-memory object. One existing
implementation (EDH_matchmaker) additionally keeps a process-wide cache
that reuses an existing in-memory tournament object when it encounters
a `uid` it has already loaded, updating that object in place instead of
building a new one. That behavior is an implementation detail of one
codebase, not a requirement of this format. A conforming reader can
build a fresh object graph on every load.

## Scoring logic

A player's point total is never stored directly in the file (see
[Player objects](#player-objects)). A reader recomputes it from
`pods[].result`, `rounds[].byes`, and the `config` fields below, using
one of the formulas selected by `config.scoring_logic`. All formulas
only accumulate points for Swiss-stage rounds
(`stage` / `rounds[].stage` value `0`, see
[`top_cut` and `stage` values](#top_cut-and-stage-values)); a
non-Swiss round ends the accumulation.

The selected scoring logic also defines the Swiss standings order:

- `ScoringDefault`: points, games played, opponent point rate, players
  beaten, then lower average seat advantage. Its `standings_keys` method in
  `src/logic/commander/scoring.py` defines this order.
- `Scoring1v1`: points, then the MTR OMW/GW/OGW chain and percentage floor
  specified in [the MTR reference](../src/logic/mtg/mtr-1v1-spec.md#3-standings-and-tiebreakers-31-appendix-c).
  Its standings exports include OMW, GW, and OGW columns.
- `ScoringCatan`: wins, then total VP, VP%, 2nd places and 3rd places, as in
  [`ScoringCatan`](#scoringcatan). Its standings exports include VP, VP%, 2nd
  and 3rd columns.
- `ScoringHareruya` and `ScoringModifiedHareruya`: points only, without
  competitive tiebreakers.

All shipped scoring systems use UID order to keep exact ties stable,
not as a competitive tiebreaker.

### `ScoringDefault`

The default. `scoring_params` fields:

| Field | Type | Default | Description |
|---|---|---|---|
| `win_points` | int | `7` | Points awarded for a pod win. |
| `bye_points` | int | `7` | Points awarded for a bye. |
| `draw_points` | int | `1` | Points awarded to each player in a draw. |

A player's rating is the sum, over every Swiss round up to and
including the round in question, of:

- `scoring_params.win_points` for a round the player won.
- `scoring_params.draw_points` for a round the player drew.
- `scoring_params.bye_points` for a round the player received a bye.
- `0` for a round the player lost or has pending.

This is independent per player: no player's score affects any other
player's.

### `Scoring1v1`

Identical points formula to `ScoringDefault`: both inherit `FixedPointsScoring`
from `src/logic/common/scoring.py`. The pod win/draw/bye results that a round's
rating sums over are unchanged. Only the `scoring_params` defaults differ, matching the
Magic Tournament Rules' match points (Appendix C) instead of Commander's:

| Field | Type | Default | Description |
|---|---|---|---|
| `win_points` | int | `3` | Points awarded for a pod (match) win. |
| `bye_points` | int | `3` | Points awarded for a bye (an automatic match win). |
| `draw_points` | int | `1` | Points awarded to each player in a draw. |

### `ScoringCatan`

Scoring for `CatanRuleset` (`src/logic/catan/scoring.py`), for pod sizes `3`
and `4`. Like `ScoringDefault` it inherits `FixedPointsScoring`, so a player's
rating is `win_points` per game won plus `bye_points` per bye. `scoring_params` fields:

| Field | Type | Default | Description |
|---|---|---|---|
| `win_points` | int | `1` | Points awarded for a game win, so the rating is a win count (rule 1.4.1). |
| `bye_points` | int | `0` | Points awarded for a forced bye. A bye adds no VP and no VP%. |
| `draw_points` | int | `0` | Unused: a Catan game has no draws. |

Players with equal ratings are ordered by these keys, in order (rule 1.4.2).
Only Swiss rounds count, and only games with a reported `scores` list:

1. Total VP over all games, at most `victory_points` per game.
2. VP%: the sum over games of the player's VP divided by the table's VP total
   (rule 1.4.3). It uses the reported VP, not the capped VP, and is computed
   with exact fractions. A 3-player table adds a dummy fourth score to its
   total: the mean of the three scores, rounded half-up (8, 10, 7 gives 8;
   a `.5` rounds up, a `.4` down).
3. More 2nd-place finishes, then more 3rd-place finishes. A game's places come
   from VP (1st = most VP); players tied on VP share the better place, so two
   players on 7 VP behind the winner both finish 2nd and nobody finishes 3rd.
4. The stable UID order, which stands in for the drawing of lots.

Export columns: `VP`, `VP%` (the exact sum, written with 4 decimals), `2nd` and
`3rd`.

### `ScoringHareruya`

`scoring_params` fields:

| Field | Type | Default | Description |
|---|---|---|---|
| `wager_percent` | float | `0.07` | Fraction of a player's current stack wagered per pod. |
| `wagering_starting_points` | float | `1000` | Starting stack, before round 1. |
| `draw_redistribution_fraction` | float, 0-1 | `1.0` | `R` below - fraction of a draw's pot actually paid out to the drawers. |
| `draw_distribution_shape` | float, 0-1 | `1.0` | `S` below - even split (`1`) vs. wager-proportional split (`0`) of a draw payout. |
| `redistribute_discarded_draw_points` | bool | `false` | If `true`, the pot left over after `draw_redistribution_fraction` is applied is reclaimed instead of discarded. |
| `draw_discard_pod_fraction` | float, 0-1 | `1.0` | `P` below - only used when `redistribute_discarded_draw_points` is `true`. |

Each player carries a running point stack, seeded at
`scoring_params.wagering_starting_points` before round 1. For every pod a
player is seated in, once that pod has a result:

1. Every seated player wagers `scoring_params.wager_percent × their current
   stack`, deducted immediately. The **pot** is the sum of every
   seated player's wager. The pot uses the real seated players only. A
   pod smaller than the largest `config.pod_sizes` value has fewer
   wagers, so a smaller pot and a smaller reward. No phantom or
   placeholder player is added to a short pod.
2. **Win** (`pods[].result` holds one UID): that player receives the
   full pot. Every other seated player has already lost their wager
   and receives nothing further.
3. **Draw** (`pods[].result` holds two or more UIDs, the *drawers*):
   any seated player not listed is a loser under the same rule as
   step 2. Their wager stays in the pot, and they receive nothing.
   The pot (drawers' wagers plus any losers' forfeited wagers) is
   then split among the *N* drawers. For drawer *i*, whose own wager
   was `w_i`:
   ```
   payout_i = R × ( S × (pot / N) + (1 − S) × w_i )
   ```
   where `R` = `scoring_params.draw_redistribution_fraction` and `S` =
   `scoring_params.draw_distribution_shape`, each `0`-`1`. At `R = 1, S = 1`
   the pot splits evenly regardless of individual wager size. At
   `R = 1, S = 0` each drawer gets exactly their own wager back, with
   no net change. At `R = 0` every drawer's wager is lost regardless
   of `S`.

   By default, `(1 − R) × pot` — whatever `payout_i` above never
   pays out — leaves the economy entirely: it is not returned to the
   original wagerers. If `scoring_params.redistribute_discarded_draw_points`
   is `true`, that amount is reclaimed instead of discarded, split by
   `scoring_params.draw_discard_pod_fraction` (`P`, `0`-`1`):
   ```
   discarded    = (1 − R) × pot
   pod_share    = P × discarded
   global_share = discarded − pod_share
   ```
   `pod_share` is paid to the same *N* drawers only (not the pod's
   other seated losers), as a bonus on top of `payout_i`, split by the
   same `S` shape but normalized to each drawer's share of the total
   drawer wager `w_i / Σw_j` rather than the raw wager `w_i`:
   ```
   bonus_i = pod_share × ( S × (1 / N) + (1 − S) × (w_i / Σw_j) )
   ```
   `global_share` is paid out as an equal per-capita dividend to every
   player in the tournament — including this pod's own drawers, and
   including players not seated in this round at all (a bye recipient
   this round included, per step 4). At `P = 1` all of `discarded`
   goes to `bonus_i`; at `P = 0` all of it goes to the dividend.
   Either way, `bonus_i` and the dividend sum back to exactly
   `discarded`, so the total ever paid out on a draw
   (`Σ payout_i + discarded`) never exceeds `pot`.
4. **Bye** (player listed in `rounds[].byes`): receiving the bye
   itself is a no-op — no wager, no `bye_points`. It does not exempt
   the player from step 3's per-capita dividend, if any other pod in
   the round has a redistributed draw this round.
5. **Pending** (`pods[].result` is empty): no wager is assessed for
   that pod this round.

A win's payout depends on every other seated player's current stack.
Because of this, one player's rating cannot be computed from that
player's own history alone. Computing it requires replaying every
player's stack up to the round in question. A reader implementing
this must build the whole tournament's running stacks together, not
player by player.

`pointrate` (a player statistic, not a Hareruya standings tiebreaker) has no exact
`0`-`1` bound under this formula, since a single win is not capped at
a fixed maximum the way `ScoringDefault`'s is. EDH_matchmaker's
reference implementation approximates it as
`rating / (wagering_starting_points × (round number + 1))`. This is
shaped like the default formula, but it is not a strict bound. Treat
it as a rough ordering signal, not a percentage.

### `ScoringModifiedHareruya`

`ScoringHareruya` depends on the round order. Each wager is a
percentage of the current stack, so the stack compounds. The record
`WDD` gives a different total than `DDW`. The round order is arbitrary,
so this dependency is unwanted.

`ScoringModifiedHareruya` removes the dependency on round order. It runs
the `ScoringHareruya` economy once for each permutation of the Swiss
round order. Then it averages each player's final stack across all
permutations. For 3 rounds, it averages the 6 orders.

A pod result does not change with the round order. Only the stack
values change. So a reader extracts each pod result one time, then
replays the wager math for each order.

The permutation count is the factorial of the round count. For more
than 7 rounds, the reference implementation does not use every order. It
averages a fixed sample of random orders instead. This is an
implementation choice, not a requirement of this format.

This variant uses the same `scoring_params` fields as `ScoringHareruya`. It
shares the same `pointrate` approximation.

### Where parameter definitions live (implementation note)

This part is about the reference implementation, not the JSON format. Each
algorithm's parameter names, defaults, types, ranges, and human descriptions
live in a sidecar file next to the algorithm class, named
`<ClassName>.params.yaml` (for example
`src/logic/commander/ScoringHareruya.params.yaml`). The file is the single source
of truth. The code loads it at class-definition time and derives the defaults
from it - no parameter values are hard-coded in the class.

To add a new scoring or pairing algorithm with tunable parameters:

1. Write the algorithm class in `src/logic/<game>/scoring.py` or
   `src/logic/<game>/matching.py`. Set `IS_COMPLETE = True`. Read a parameter
   with `self._param(tour, "name")`.
2. Add `<ClassName>.params.yaml` next to it. Each entry needs a `default` and a
   `description`. Optional keys: `type`, `min`, `max`, `step`, `label`,
   `widget`, `choices`, `scale`, `suffix`, `visible_when`, `audience`,
   `swiss_only` (see below).
   The config GUI generates a widget per entry from these fields, so the field
   appears with no GUI code. `widget` is inferred from `type` when omitted
   (`bool`->checkbox, `int`->spinbox, `float`->doublespinbox, `str`->lineedit,
   `choices`->combobox). `scale`/`suffix` set a display transform (a fraction
   shown as a percentage). `visible_when: {other_param: value}` shows the field
   only while another param holds that value. List fields use `type: list`
   with `item_type`; `default_from: ruleset.X` takes the default from the
   selected ruleset, and `choices_from` names where runtime choices come from
   (see `src/param_spec.py`).
3. A subclass with no sidecar of its own inherits its parent's parameters (as
   `ScoringModifiedHareruya` inherits `ScoringHareruya`'s).

An algorithm with no parameters needs no sidecar file. The tournament
configuration fields are described the same way, in
`src/TournamentConfiguration.params.yaml` and each game's `CONFIG_CLASS`
sidecar. `python -m src.param_catalog` prints every spec, grouped by game, as
JSON for a front end. Each ruleset entry's `pairing_logics` lists the pairing
logics selectable for its Swiss rounds, each with the pod sizes it supports
(see `src/param_catalog.py` for the full shape).

`audience: organizer` is opt-in on every parameter spec. A front end does not
offer a parameter without it to organizers. A new organizer-facing parameter,
including any new pairing-option parameter, must set it in its `.params.yaml`.
Omit it for internal and simulation-only values. `swiss_only: true` marks a
per-round ruleset parameter that playoff stages ignore; a front end offers it
for Swiss rounds only.

## Seat rule

`CommanderRuleset` only. A Swiss round's tables are put in seat order by the
first of these that is set:

1. `config.pairing_rounds[i].ruleset_params.seat_rule`, for round `i`
2. `config.seat_rule`
3. `average_seat`

The writer records the rule that seated a round as `rounds[i].seat_rule`. That
field, not `config`, says how an earlier round was seated: `config` may have
changed since. It is absent on playoff rounds, on rounds no rule seated (for
example, not yet paired), under other rulesets, and in files written before it
existed. A round repair seats by the recorded rule and never adds or changes
the record.

Pairing late players into a round puts only the tables that receive a player
in seat order, by the recorded rule (if the round has none, by the rule above,
which is then recorded). Every other table keeps its seat order, reported or
not, and every table keeps its number.

`config.seat_rule` is a fallback for existing logs and configs. It has no
`audience`, so a front end offers organizers the per-round rule only.

## Pairing logic

Pairing logic decides how players are grouped into pods each round.
`config.pairing_rounds` holds one object per round (see the `config` table),
`{"logic": <name>, "params": {...}, "ruleset_params": {...}}`. Entry `[i]`
sets the logic and its overrides for round `i`. The per-round list differs
from the flat `scoring_params`, because pairing logic and its settings can
differ per round. `ruleset_params` is a ruleset concern, not a pairing-logic
one - see [Rulesets](#rulesets).

A reader that does not re-pair rounds can ignore this section. Pairing affects
how a file was produced, not how a stored result is read back.

### Pod sizes

`config.pod_sizes` sets the tournament's pod sizes (ordered, preference first).
Each pairing algorithm declares which sizes it supports; an algorithm is offered
for a round only if it supports every size in `config.pod_sizes`. `PairingDefault`
and `PairingSnake` support `3`, `4`, and `5`; `Pairing1v1` supports `2`;
`PairingCatanPrelim` and `PairingCatanSerpentine` support `3` and `4`;
`PairingMinimizeRematches` supports `3` and `4` and is offered only
under `CommanderRuleset`; `PairingRoundRobin` supports `2` and is offered only
under `Mtg1v1Ruleset`. `PairingRandom` supports any size. So a 1v1 tournament
(pod sizes `[2]`) can use `Pairing1v1`, `PairingRandom` or `PairingRoundRobin`. An algorithm can also name the rulesets it is
offered under: `PairingCatanPrelim`, `PairingCatanSerpentine` and
`ScoringCatan` are offered only under `CatanRuleset`, so they do not appear for
Commander's `[4, 3]` pods. These are constraints the writer applies; the format
itself does not enforce them.

A "small" pod, for the `small_pod_penalty` below, is one smaller than the
preferred (first) size in `config.pod_sizes`. So with `[4, 3]` the 3-player pod
is small; with `[5, 4, 3]` the 4-player and 3-player pods are both smaller than
the preferred `5`.

### `PairingDefault`

Additional fields in the `params` object for a round that uses
`PairingDefault`:

| Field | Type | Default | Description |
|---|---|---|---|
| `rematch_penalty_exponent` | int | `2` | Exponent on the repeat-opponent count when scoring how well a player fits a pod. A higher value pushes harder against seating players who already met. |
| `small_pod_penalty` | int | `10` | Penalty for seating a player in a pod smaller than the preferred (first) pod size, for example a 3-player pod, when the player already sat in a small pod. A higher value spreads the small pods across more players. |

`PairingRandom`, `PairingSnake`, `PairingCatanSerpentine`, and the top-cut
pairings read no parameters. A per-round match format (such as games needed to win a match)
is a ruleset concern, not a pairing-logic parameter - see `ruleset_params`
in the `config` table and [Rulesets](#rulesets).

### `PairingMinimizeRematches`

Commander Swiss pairing that groups by win-draw record, not points, and swaps
players to avoid rematches. The rules are in
[Minimize rematches](minimize-rematches.md). The last ranking tie-break is the
player's lot: the MD5 hash of `<seed>-<uid>`, read as an integer, modulo 10000,
where `<seed>` is the `seed` of the first round that has one.

| Field | Type | Default | Description |
|---|---|---|---|
| `mode` | string | `"swiss"` | `swiss`, `power` or `random`. |

### `Pairing1v1`

1v1 Swiss pairing (`src/logic/mtg/matching.py`), read no parameters of its
own. Unlike `PairingDefault`'s greedy pod-fill, it computes a maximum-weight
perfect matching (a graph matching, not a sort-and-place): free players,
any single-player ("anchored") pods, and enough dummy bye slots to cover
the field become graph nodes, and the matching that maximizes total edge
weight becomes the round's pairings. With more open tables than free players,
the matching is not perfect: some single-player tables stay open. Weights are chosen so the priorities
are strictly lexicographic: give any bye to a player with the fewest byes
so far, and among those to one in the lowest score group, first; then avoid
a rematch; then minimize the total squared (pair-down) score-group gap;
then give the bye to the lowest-ranked player; with a small random
tie-break last.
Round 1 with a single score group, no anchored pods and at most one bye
skips the matching: the lowest-ranked player gets the bye and the rest pair
by a seeded shuffle. Later rounds (same conditions) first fix the bye, then
match each score group on its own, top down, an odd group pairing one player
down into the next. They fall back to the single whole-field matching above
when that result has a rematch or a pair-down across more than one group.
A reader reproducing this file's pairings needs the algorithm, not just
this page - see `src/logic/mtg/mtr-1v1-spec.md` §4.1 for the rules it
follows and the class's own docstring for the exact weight formula.

### `PairingRoundRobin`

1v1 round robin (`src/logic/mtg/matching.py`), reads no parameters: every
player meets every other player once, results ignored. It applies to the whole
Swiss phase, from round 1 on. A Swiss round with no configured `logic` follows a
round 1 paired by it.

- **Rounds.** `n` players need `n - 1` rounds (`n` even) or `n` rounds (`n`
  odd). The writer refuses to pair round 1 when `n_rounds` differs.
  `PairingRoundRobin.schedule_rounds(n)` gives the number.
- **Round 1** pairs the players by a lot drawn from the round's seed. Tables
  seated by hand before that keep their match.
- **Draw.** The draw is saved as round 1's `schedule`: the player with each
  number, from 0. Its length `N` is `n` rounded up to even. For an odd `n` the
  last number, `N - 1`, is `null`: the bye. If round 1 was seated wholly by
  hand, the draw is made and saved when round 2 is paired.
- **Every round** is paired from that `schedule`. No round is paired from round
  1's pods, byes or game losses, and no later seed is read. A change to round 1
  after the draw (a bye, a game loss, a benched player, a deleted or changed
  table) does not change later rounds. Resetting round 1 while it is the last
  round removes the draw. A `uid` in `schedule` that is not in `players` is a
  deleted player, who is out.
- **Schedule.** The FIDE Berger table (FIDE Handbook C.05, Annex 1). With
  `m = N - 1` and, for round `r` (from 0), `s = r * N/2 mod m`: the first match
  is `(s, m)` for even `r` and `(m, s)` for odd `r`; then `((i + s) mod m,
  (m - i + s) mod m)` for `i` from 1 to `N/2 - 1`. The first number of a match
  takes the first seat.
- **Drops.** A player whose scheduled opponent is out (dropped, disabled, or
  given a bye or game loss by hand) gets a bye. `max_byes` does not limit these
  byes. A round may then have byes and no pods; it is complete.
- **Late players** cannot be added once round 1 is paired, and a round robin
  round cannot be repaired after a correction.

A top cut follows the last round robin round as it follows Swiss.

### `PairingBracket`

Single-elimination top-cut pairing (`src/logic/mtg/matching.py`), chosen
automatically by stage from the ruleset's playoff plan - never a user's
explicit `pairing_rounds` choice, and reads no parameters. The bracket is
seeded once, from the standings as of the last Swiss round, filtered to
the players who made the cut (see [Drops and game losses in
playoffs](#drops-and-game-losses-in-playoffs)). It is never reseeded
afterward, not by results and not when a finalist drops. A
seed whose bracket opponent has dropped, has a game loss, or does not exist
because the field was smaller than `top_cut`, gets a bye and advances instead of being paired;
`max_byes` does not limit these byes. When a round under way is paired again,
an unassigned finalist can only join their own bracket opponent's table; if it
has no open seat, pairing raises a `ValueError`.

### `PairingCatanPrelim`

Catan's preliminary pairing (`src/logic/catan/matching.py`, rule 1.1.6). It
ignores results. The first game plans all preliminary games (games 1-3)
together: different opponents first, then rotating play-order positions
(seat order in `players`). Each round seats its game from that plan. The
plan is not stored: it is recomputed from a seed made of the `seed` of the
plan's first round, that round and the set of players seated in it, so the
same file always gives the same games. When the seated players change (a
drop, a late player), the games from that round on are re-planned for the
players still in, with the earlier rounds as history. When a round was not
seated as its plan said (the organizer swapped players or filled pods by
hand), the games after it are re-planned the same way, with its actual
seating as history. When a round's `seed` differs from the previous round's
(a new seed passed for that game), the games from that round on are
re-planned the same way; a carried-forward seed does not re-plan. The plan's params come from its first round. A round after game 3
is planned on its own. Friends and family are not kept apart; the organizer
moves players by hand. `params` fields, with the same meaning as for
[`PairingDefault`](#pairingdefault) but applied to the whole plan:

| Field | Type | Default | Description |
|---|---|---|---|
| `rematch_penalty_exponent` | int | `2` | Exponent on the repeat-opponent count. |
| `small_pod_penalty` | int | `10` | Penalty for a player's second and later seat at a 3-player table. |

### `PairingCatanSerpentine`

Catan's game-4 pairing for large events (`src/logic/catan/matching.py`, rule
1.1.7). It ranks the players by the previous round's standings, puts the
3-player pods first and deals the ranks across the pods in a snake (1 to n,
then n to 1). Seat order in `players` is rank order, the order players pick
color, chair and play order. Table numbers follow the core's usual pod
order, not the rule's numbering.

## Adjacent outputs (not part of this format)

EDH_matchmaker writes several other files alongside the JSON log. None
of them are part of this specification. A conforming reader/writer only
needs the sections above.

- A standings table (plain text, CSV, or JSON per `config.standings_export.format`), written to `config.standings_export.dir`.
- A plain-text pairings dump per round.
- An optional webhook POST of pairings data, controlled by environment
  variables outside this file.
- An in-memory event log (severity levels: none, info, warning, error),
  used for status messages. Nothing writes this to disk by default.

## Machine-checkable schema

[`docs/tournament-log.schema.json`](tournament-log.schema.json) is a
JSON Schema (draft 2020-12) that formalizes the tables above. Use it to
validate a file programmatically instead of checking each field by
hand.

`docs/tournament-log-examples/` holds example files for testing an
implementation against the schema:
[`valid-minimal.json`](tournament-log-examples/valid-minimal.json),
[`valid-topcut.json`](tournament-log-examples/valid-topcut.json), and
[`valid-hareruya.json`](tournament-log-examples/valid-hareruya.json)
(exercises `config.scoring_logic: "ScoringHareruya"`) must pass
validation;
[`invalid-missing-required.json`](tournament-log-examples/invalid-missing-required.json)
and [`invalid-bad-enum.json`](tournament-log-examples/invalid-bad-enum.json)
must fail it, each for the specific reason its name states.

## Governance

This repository is the source of truth for this format. A format
change is a pull request against this repository that updates
`docs/tournament-log.schema.json`, this page, and `core.py`'s
`serialize`/`inflate` methods together, in the same pull request. A
change that is not backward compatible must bump `format_version` and
add an entry to `CHANGELOG.md`. A change that only adds optional
fields does not need a version bump, per
[Format versioning](#format-versioning).

## Security considerations

This format defines no size or depth limit for any field. A reader
that parses a file from an untrusted source must apply its own limits
(maximum file size, maximum array length, a sane ceiling on `n_rounds`
and pod counts) before trusting values taken from the file.
EDH_matchmaker itself does not enforce such limits when it opens a file, since it
only reads files a user selects from local disk. The [log
check](verify-log.md#limits) does.

## Reference implementation

EDH_matchmaker's Python implementation of this format, for a reader who
wants working code to compare against:

| Class | `serialize` | `inflate` | File |
|---|---|---|---|
| `Tournament` | writes the top-level object | reads the top-level object | `src/core.py` |
| `Player` | writes a `players[]` entry | reads a `players[]` entry | `src/core.py` |
| `Round` | writes a `rounds[]` entry | reads a `rounds[]` entry | `src/core.py` |
| `Pod` | writes a `pods[]` entry | reads a `pods[]` entry | `src/core.py` |
| `TournamentConfiguration` | writes `config` | reads `config` | `src/core.py` |
| `StandingsExport` | writes `standings_export` | reads `standings_export` | `src/core.py` |
| `TournamentAction` | `store()` writes the file | `load()` reads the file | `src/core.py` |

`ScoringDefault`, `ScoringHareruya`, and `ScoringModifiedHareruya` (all
in `src/logic/commander/scoring.py`), and `Scoring1v1`
(`src/logic/mtg/scoring.py`) implement the
formulas from [Scoring logic](#scoring-logic); they are not part of the
JSON schema themselves, only the `config.scoring_logic` string that names
one of them.

`CommanderRuleset` (`src/logic/commander/rules.py`), `Mtg1v1Ruleset`
(`src/logic/mtg/rules.py`) and `CatanRuleset` (`src/logic/catan/rules.py`)
implement [Rulesets](#rulesets); like the scoring logics above, none is part
of the JSON schema itself, only the
`config.ruleset` string that names one of them.

`tests/test_serialization.py` holds round-trip tests that double as
executable proof of this contract, including a test that loads a real
captured tournament file end to end. `tests/test_scoring_hareruya.py`
holds the same proof for the two wagering scoring logic formulas,
including the draw payout formula at its `R`/`S` boundary values.

## Worked example: load, change, save

```python
from src.core import TournamentAction

tournament = TournamentAction.load("logs/default.json")
assert tournament is not None

# Read a field.
print(tournament.config.n_rounds)

# Change a field and save. TournamentAction.store() always writes the
# full current state, using the atomic write procedure described above.
tournament.config.n_rounds = 6
TournamentAction.store(tournament)
```

## Known gaps and open decisions

Format `1.0` already includes `format_version`, `generator`,
`created_at`, `updated_at`, and the atomic write procedure. The items
below remain open for a future version aimed at multiple independent
implementations.

- **Enum value stability is a convention, not an enforced contract.**
  Nothing in the file format stops a future writer from reusing an
  integer for a different meaning. Treat the tables in
  [Enum reference](#enum-reference) as frozen, and bump
  `format_version` before ever changing one.
- **`decklist` has no defined format.** It is free text today — often
  a URL, sometimes plain text, sometimes absent. A future version must
  pick one convention (for example, "must be a URL or `null`") for
  cross-software decklist exchange to work.
- **`rounds[].logic` names one codebase's pairing-algorithm classes.**
  A future version needing pairing-algorithm portability across
  software must define a fixed, software-independent vocabulary
  instead of accepting any string.
- **`config.scoring_logic` has the same limitation.** `"ScoringDefault"`
  and `"ScoringHareruya"` are this codebase's class names, not a fixed
  cross-software vocabulary. A reader that does not recognize a
  `scoring_logic` value cannot know how to reproduce that tournament's
  point totals from `pods[].result` alone.
- **Under `ScoringHareruya`, computing one player's rating requires
  replaying every player's stack**, since payouts are interdependent
  (see [Scoring logic](#scoring-logic)). EDH_matchmaker's reference
  implementation accepts this cost rather than adding a cache, since
  it is only paid per standings computation, not per game reported -
  see `ScoringHareruya.compute_ratings` in
  `src/logic/commander/scoring.py`.
- **No concurrent-write protection.** Two writers on the same path can
  silently overwrite each other. A future version needing multi-writer
  safety must add file locking or a compare-and-swap mechanism; this
  version does not attempt it. This is a deliberate choice, not an
  oversight: EDH_matchmaker has no current multi-writer use case, and
  building locking infrastructure for a need nobody has yet is not
  worth the added complexity.
- **No file-naming convention.** This format is a description of file
  *content*; it says nothing about file names or where files live on
  disk. Software that wants to auto-discover tournament files from a
  directory must agree on a naming convention separately from this
  page.
- **One reference implementation, in one language.** Every claim on
  this page is checked against EDH_matchmaker's Python code and the
  schema in [Machine-checkable schema](#machine-checkable-schema), but
  no second, independent implementation exists to confirm the page is
  sufficient on its own. This is a deliberate choice, not an
  oversight: building a second implementation for a format with one
  current consumer is not worth the effort yet. The conformance
  example files exist so a future second implementation has something
  concrete to test against.

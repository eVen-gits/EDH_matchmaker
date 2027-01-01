# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `python -m src.verify_log event.json` pairs each round of a tournament log
  again and says whether its tables, seat order and byes match, differ or cannot
  be checked. Saved logs now name the git commit of the engine that paired each
  round (`rounds[].engine_commit`); set `EDH_ENGINE_COMMIT` where the engine runs
  without its git repository. See `docs/verify-log.md`.
- 1v1 round robin: `PairingRoundRobin` (FIDE Berger table), where every player
  meets every other player once. It needs `n - 1` rounds for an even field and
  `n` for an odd one (`PairingRoundRobin.schedule_rounds(n)`). A dropped
  player's scheduled opponents get a bye, players cannot be added once round 1
  is paired, and a top cut can follow. See `docs/tournament-log-spec.md`.
- The Commander seat rule can be set per Swiss round
  (`pairing_rounds[i].ruleset_params.seat_rule`); `config.seat_rule` is the
  value for rounds that set none. Saved logs record the rule that seated each
  round (`rounds[i].seat_rule`). `param_catalog` lists it under the ruleset's
  `params`, and no longer marks `config.seat_rule` as an organizer setting.
  Every parameter spec has a new `swiss_only` key, true for this rule and for
  Catan's `eliminate_below_wins`, which the configuration dialog no longer
  shows on playoff stages. See `docs/tournament-log-spec.md`.
- `python -m src.param_catalog` lists, per ruleset, the pairing logics an
  organizer can pick for a Swiss round and their pod sizes (`pairing_logics`).
  Every parameter spec has an `audience` key: `organizer` for a setting to
  offer to organizers, else null. Existing keys are unchanged. See
  `docs/tournament-log-spec.md`.
- Minimize rematches: `PairingMinimizeRematches` (modes `swiss`, `power`,
  `random`), an optional Commander pairing that groups by win-draw record
  instead of points, and `config.seat_rule` (`average_seat`, the default, or
  `seat_counts`). Derived from Grindin Station (MIT, see
  `THIRD_PARTY_NOTICES.md`). Saved logs of Commander events now include
  `config.seat_rule`. See `docs/minimize-rematches.md`.
- Previous-round corrections: `Tournament.report_match` and `reset_result`
  accept a pod in the round before the last one, and refuse anything older
  (`reset_result` used to accept any round). A correction that changes a
  playoff round's field or seeding, or a Swiss round's eliminations, pairs
  that round again, and is refused once that round has a reported table.
  `Tournament.repair_pairings(players, mode, apply)` then moves as few players
  as possible in a Swiss last round (`swap`, `rank`, `pods` or `open` mode),
  or returns the plan without applying it. See CONTEXT.md's "Correction and
  repair". The desktop GUI does not offer repairs yet.
- Setup profiles: each ruleset ships a `<Ruleset>.setup.yaml` sidecar
  (`src/setup_profile.py`) with what a front end needs to set up an event:
  category (Commander and 1v1 are both `mtg`; Catan is `catan`), formats,
  round timer (Commander 75 min, 1v1 50 min, Catan untimed with its table
  phase and turn timers), rounds, rule 1.1.5's Catan structure, byes, points,
  report kind, table companion and confirmations. `python -m src.param_catalog`
  exports each profile, each ruleset's playoff stage sizes and a `categories`
  index. `recommended_structure()` reads its bands from the Catan profile.
  The desktop GUI ignores the profiles.
- Catan tournament support (`CatanRuleset`), alongside Commander and 1v1
  Magic: victory-point (VP) reports, `ScoringCatan` with VP and place
  tiebreakers, the preliminary schedule, game-4 serpentine pairing with
  elimination, and playoffs. In the GUI, the **Report score** pod action opens
  a VP dialog for Catan tables. See the README's "Running a Catan event".
- Frozen-output golden tests for Commander and 1v1 MTG.
- Pairings are reproducible from a per-round seed:
  `Tournament.create_pairings(seed=...)` drives every random choice of that
  round (byes, shuffles, later-round seat tie-breaks). Without a seed, a round
  keeps the previous round's seed, and the first round draws one. The same
  seed and the same inputs (players with their uids, results) give the same
  pairing, seating included, in any process. Each choice is keyed on the
  round's seed, the round, a digest of its inputs (players taking part and
  results so far) and its purpose, not on earlier draws. So a tournament
  rebuilt from its log pairs the next round the same, pairing a round again
  gives the same pods, and a different seed or any input change gives an
  independent draw. The exception is Catan preliminary games 2-3: they ignore
  results by rule and follow the plan made at its first game, so only a field
  change, a hand swap or a new seed passed for that game re-plans them. In the
  GUI, **New Seed** draws a fresh seed for the next **Create Pods**. Log
  format `1.4` saves each round's `seed` and the engine version
  (`generator.version`, from the new `src.__version__`).
- Catan top 7, 10 and 13 cuts: a play-in round with seeded byes (the top 3, 2
  or 1 seeds), then a final of 4. Bye holders rank first in seed order, so
  seed 1 picks its final seat first. The top 4 and top 16 cuts are unchanged.
- `Tournament.redo_top_cut` lets an organizer drop a player who holds a top cut
  place and make the cut again from the final Swiss standings. It works until a
  table of the cut's first round reports, and only after the organizer confirms
  a standard integrity warning. Commander and 1v1 cite MTR 2.10.
- `Tournament.pairing_logic_name_for(seq)` names the pairing logic a round will
  use, and `Tournament.swiss_logic_name_for(seq)` the one a Swiss round would
  use, also past the planned round count.
- `requirements-core.txt` lists only the runtime dependencies that importing the
  engine and the 1v1 and Commander logic need, for installs with no GUI, docs or
  dev tools. CI builds an environment from it.
- The seat fairness page in the docs also shows seat counts and rematch shares
  for the default pairing and for minimize rematches.

### Changed
- The top cut is locked when the last Swiss round ends. A player in the cut
  who took part in that round (a seat, a bye or a game loss) and drops during
  it or later keeps their place, also after Reset pods: the next Swiss player
  is no longer brought in, and no seed moves up.
- A drawn playoff table goes to the player in seat 1 of that table, also in
  the final; it used to go to the best-ranked drawn player. Only a game loss
  passes the place to the next seat. A drop does not: the place stays empty.
- A playoff player who drops or gets a game loss no longer needs the organizer
  to report the opponent. In a paired 1v1 match the opponent wins it (one game
  won); before pairing they get a bye. In Commander and Catan the table is
  played by those who remain, the seat stays empty, and the last player at a
  table wins it. Reset the table's result to report it differently; taking the
  game loss back also clears the win it caused, and so does a game loss for
  the winner. A player with a game loss never wins this way.
- `Tournament.toggle_game_loss` on a seated player follows the rules for
  corrections: it refuses a table older than the previous round, and pairs the
  last round again if its field changes.
- From the second playoff round on, the tables are planned for the players who
  advanced, not for the full stage size, so a small field gets fewer, fuller
  tables.
- While a top cut stands, edits to Swiss round results raise a `ValueError`
  that names the top cut. This covers corrections, result resets, game losses,
  wins, draws, byes, random results, deleting a pod, moving a player to a pod
  and benching.
- Scoring logic owns the standings tiebreakers and their export columns.
- Commander's top-cut pairing is one class, `PairingTopCut`, for every cut size.
  Saved logs that name the former `PairingTop4` to `PairingTop40` classes still
  load.
- Players may share a name. A player is identified by their UUID, so
  `add_player` no longer skips a name already enlisted, and `rename_player` no
  longer refuses an existing name. Standings and pod listings add a short UUID
  suffix to colliding names, and adding a duplicate UUID raises `ValueError`.
- 1v1 Swiss pairing (`Pairing1v1`) is much faster on large fields: round 1
  pairs by a seeded shuffle, and later rounds match one score group at a
  time, falling back to the whole-field matching only on a rematch or a
  pair-down past the next group. The same seed can now give different 1v1
  pairings than before. The GUI no longer hangs listing pods or standings
  for large fields.
- Tournament log format `1.3`: games can carry optional per-player scores, and
  a player's decklist is now optional and omitted when not recorded. See
  `docs/tournament-log-spec.md`.
- The pairing and scoring selectors only offer a game's own logic for that
  game, and the GUI's allow-bye checkbox follows the selected game's default.
- Outside the GUI, each tournament now writes its own log file,
  `logs/tournament_<uid>.json`, instead of sharing `logs/default.json`. Set
  `Tournament.log_path` to choose the file, or `TournamentAction.LOGF = False`
  to turn logging off. The GUI still writes `logs/default.json`.

### Fixed
- A playoff player who was already beaten is no longer brought back when a
  winner drops. In a 1v1 bracket this stopped pairing with "more than one
  surviving player on one side of a bracket block"; a Commander or Catan
  playoff seated the loser.
- Dropping a player who never played, and who was added before the current
  round was created, no longer raises `ValueError: list.remove(x): x not in
  list`. This also works while an earlier round is selected.
- A Commander seed with a bye who gets a game loss no longer changes the tables
  of the other finalists, or stops the pairing, after Reset pods.
- Pairing a Commander or Catan final after the organizer removed every
  finalist from its table by hand raised `IndexError`; it now raises a
  `ValueError` that says who cannot be seated, and changes nothing.
- Pairing into a round under way (late players, tables filled by hand) no
  longer changes the other tables: every table that receives no new player
  keeps its seat order, including one set by hand, and every table keeps its
  number. All tables used to be seated and numbered again, so the seat records
  of games already played could change. The tables that do receive players use
  the seat rule recorded for the round.
- A late player whom only a bye can place now gets that bye; they used to be
  left without a seat or a bye, with no message. If the config does not allow
  the bye (`allow_bye` is off, or `max_byes` is reached, counting the byes
  already given this round), `create_pairings` raises a `ValueError` and
  changes no table or bye.
- A late player can no longer take a finalist's place in the top cut, or make
  the pairing of a top-cut round fail, also when a finalist has dropped or the
  cut is larger than the field.
- Pairing a 1v1 playoff round under way no longer deletes a table whose other
  player was benched.
- Pairing a round with more open seats than unassigned players no longer
  fails.
- The `max_byes` parameter is now labelled "Max byes per round". The old label
  said "per player", but the limit has always applied to one Swiss round.
- Each round keeps its own record of dropped and disabled players. Rounds used
  to share one set, so a later drop also changed the records of earlier rounds.
  In a 1v1 bracket, a finalist who dropped moved the lower seeds up and the next
  round paired the wrong players; the bracket now keeps its seeds. Deleting a
  round keeps the players who dropped during it dropped. A round created while
  the GUI shows an earlier round takes over the last round's record.
- A player disabled or enabled by hand stays so when the round is paired again
  or deleted. The log saves the round's own cut apart from them
  (`rounds[].disabled_before_cut` and `rounds[].cut`). Enabling a player left
  out by the cut of a paired playoff round takes effect when that round is
  paired again in full.
- Pairing a Catan field that tables of 3-4 cannot seat (1, 2 or 5 players)
  raised a raw `max() iterable argument is empty`; it now raises a
  `ValueError` that says how many players cannot be seated.
- 1v1 Swiss pairing (`Pairing1v1`) now gives the bye to a player with the
  fewest byes so far, and among those to one with the fewest points. It used
  to rank a second bye equal to a rematch, so in late rounds one player could
  get a second bye while another still had none.
- Removed a no-op `random.shuffle` from `Pod.auto_assign_seats` (it shuffled a
  copy of the player list). Round-1 seating already comes from the round's seed
  (equal seat history, so the seeded tie-break orders the pod). In the rare
  case where every player in a pod always sat last, seating now also uses the
  seeded tie-break instead of the pairing order.
- The 1v1 game tiebreakers (GW and OGW) now score a game won with the
  configured win points and a drawn game with the draw points, and divide by
  win points per game played, instead of a fixed 3 and 1. With non-default
  points (e.g. 7/1/7) players with the same record can now rank differently.
  Default 3/1/3 standings are unchanged.
- An unhandled exception in the GUI now shows an error dialog and is printed to
  the console, instead of aborting the app.
- Concurrent actions no longer race on a shared temp file when writing the
  action log.
- The Commander top 40 cut now gives 8 byes (seeds 1-8) and seats 8 pods, so
  the 8 byes and 8 pod winners advance to the top 16. It used to give 16 byes,
  so no pod winner could advance.
- The 1v1 OMW tiebreaker now divides match points by the configured win
  points instead of a fixed 3. With win points other than 3 (e.g. 6/2/6), tied
  players could be ranked in the wrong order and OMW could show above 100%.
  Default 3/1/3 standings are unchanged.
- Ruleset, pairing-logic and scoring-logic lookups are now safe when several
  threads make the first lookup at once (e.g. a web server's first requests
  after a restart). A lookup that started while another thread was still
  discovering could fail with "Unknown ruleset".
- In Commander and 1v1 playoffs, a player the top cut left out could be listed
  above players who played the cut, if they had dropped before the last Swiss
  round or been disabled before the cut. Players the cut left out now rank below
  it, and later playoff rounds keep the first round's order.
- The small-pod pairing penalty skips a player's entries that are not pods. Its
  check compared pods with a location enum, so it never skipped one.

## [4.0.0] - 2026-09-29

### MTG 1v1 support
4.0 adds 1v1 Magic tournaments alongside Commander: Swiss and single-elimination
top-cut pairing, best-of-N match reporting, and Magic Tournament Rules scoring and
tiebreakers. It also brings per-round pairing parameters, params sidecars, and many fixes.

### Added
- Params sidecars for the tournament configuration
  (`src/TournamentConfiguration.params.yaml`) and each game's config fields
  (`CommanderConfiguration.params.yaml`, `Mtg1v1Configuration.params.yaml`);
  their defaults are no longer hardcoded in Python. The sidecar format gains
  list/dict types (`item_type`), `default_from`, `choices_from`, and
  `multiselect`/`listedit`/`custom` widgets.
- `python -m src.param_catalog` (or `src.param_catalog.catalog()`) emits every
  parameter spec - tournament, per-game, ruleset, scoring, pairing - as JSON
  for front ends.
- 1v1 Magic tournament support (`Mtg1v1Ruleset`), alongside Commander/EDH.
  A tournament's game is now an explicit choice (`config.ruleset`, default
  `CommanderRuleset`), selected via a ruleset dropdown when creating a
  tournament in the GUI; it is fixed once the tournament has any pods, byes,
  or game losses. 1v1 adds:
  - `Pairing1v1`, a maximum-weight-matching Swiss pairing (via `networkx`,
    a new dependency) for 2-player pods, and `PairingBracket` for
    single-elimination top cut, seeded by final Swiss standings.
  - `Scoring1v1`, Magic Tournament Rules match points (3/1/0, bye as a 2-0
    win).
  - Best-of-N match reporting (`games_to_win`, default 2), with per-game
    winners/draws rather than Commander's single-game-per-pod report, plus
    a GUI score-entry dialog for it.
  - MTR standings tiebreakers - OMW, GW, OGW - shown as extra standings
    columns.
  - Game-specific config (e.g. 1v1's `match_wr_seats`/`match_draw_rate`)
    now lives on a `TournamentConfiguration` subclass per ruleset
    (`Mtg1v1Configuration`), declared via `GAME_FIELDS`.
  See `docs/tournament-log-spec.md` and `CONTEXT.md` for the save format,
  scoring formulas, and terminology (Pod, Game vs. match, Ruleset, Stage).
- Tunable pairing-logic parameters, using the same sidecar mechanism as scoring.
  A pairing algorithm declares its parameters in `<ClassName>.params.yaml`, reads
  them with `self._param(...)`, and the tournament config screen generates the
  widgets from the spec. `PairingDefault` ships two parameters:
  `rematch_penalty_exponent` (default `2`), which controls how hard pairing
  pushes against seating players who already met, and `small_pod_penalty`
  (default `10`), which controls how hard pairing avoids repeatedly seating a
  player in a pod smaller than the preferred size (for example a 3-player pod).
- Per-round pairing settings in the tournament config. Each round is a group box
  with a pairing-logic dropdown and, below it, the parameter widgets for the
  selected logic. Settings are per round, stored in `config.pairing_rounds` as
  one `{"logic", "params"}` object per round. When the adaptive default picks an
  incompatible logic (or a configured one is incompatible), the pairing engine
  falls back to a compatible logic or logs a warning. Old logs load unchanged.
- Pod-size-aware pairing selection. Each pairing algorithm declares the pod
  sizes it supports (`SUPPORTED_POD_SIZES`; `None` means any). A round offers
  only the logics that support the tournament's `config.pod_sizes`. For example,
  a tournament with 2-player pods offers only `PairingRandom`, because
  `PairingDefault` and `PairingSnake` support only `3`, `4`, and `5`. The config
  screen has one tournament-wide pod-size editor, and the per-round pairing
  dropdowns re-filter when the pod sizes change.

### Changed
- `PairingDefault` now measures a "small" pod against the preferred (first) pod
  size in `config.pod_sizes`, not the largest. For the standard `[4, 3]` this is
  the same as before. It matters only when a larger size such as `5` is added:
  4-player pods are no longer treated as small.

### Fixed
- Config dialog: switching the game (or scoring logic) now applies the chosen scoring's own defaults (Commander: 7/1/7) instead of carrying over the previous scoring's win/draw/bye values.
- Refuse Commander tournaments with 2-player pods (`pod_sizes=[2]`) in the core,
  so loaded saves, hand-edited configs and the CLI can no longer create one.
- Reject CLI tournament overrides that violate ruleset configuration validation,
  including empty or unsupported pod sizes.
- Export standings before the first round without an exception; unplayed players show zero points in PLAIN, CSV, and JSON.
- Opening a nonexistent log with `-o` starts a new tournament with a current round and saves to the requested path.
- File > New tournament asks before overwriting an existing log file (the dialog
  prefills the current log path, so OK used to silently replace it with an empty
  tournament) (#23).
- Dropping a player who had a bye or a seat in a pod no longer removes them from
  the tournament; they are marked dropped and stay in history and standings (#27).
- Renaming a player: `Tournament.rename_player` no longer crashes, logs the old name, and refuses empty or duplicate names with a message; the player-list right-click menu has a "Rename player..." entry.
- Documented and locked in with regression tests that `pod_sizes` is an
  ordered preference list: `Tournament.get_pod_sizes()` already preferred
  earlier sizes over later ones and used a bye before backtracking to a
  later, evenly-dividing size, but this wasn't spelled out anywhere. A
  6-player Commander event configured as `[4, 3]` pairs one pod of 4 plus 2
  byes (4 preferred); `[3, 4]` pairs two pods of 3 instead. See `CONTEXT.md`
  ("Pod") and `TournamentConfiguration.params.yaml`'s `pod_sizes`
  description for the rule.
- File > Load tournament no longer crashes the app on a truncated or corrupt
  log file. `TournamentAction.load` now parses the file before updating
  `LOGF`, so a failed load leaves the current tournament's log path
  unchanged, and the GUI shows an error dialog instead of letting the
  exception abort the process (#31). `run_ui.py -o <file>` and the startup
  load of the last log now print a one-line error and exit non-zero on an
  unreadable log, without writing to it.
- File > Load players no longer crashes the app on a blank line in the input
  file; blank lines are skipped instead of being passed to `add_player` as an
  empty name (#26).
- Standings export in `CSV` and `JSON` formats now writes real CSV / JSON
  instead of the plain table or a `ValueError`. `get_standings_str()` defaults
  to the configured `standings_export.format`, so the Export > Standings dialog
  and auto-export honour the chosen format (#25).
- File > New tournament no longer crashes on an invalid config (e.g. no pod
  sizes, or Mtg1v1's required byes left at 0); it now shows the validation
  message and keeps the dialog open, like the edit path already did.
  Switching Game to Mtg1v1 also resets the hidden `max_byes` spin box to a
  valid value, since `BYES_REQUIRED` hides it without resetting it. Emptying
  the pod-size list no longer offers the other game's scoring/pairing
  algorithms (#28).
- Commander's scoring logics (`ScoringDefault`, `ScoringHareruya`,
  `ScoringModifiedHareruya`) left `SUPPORTED_POD_SIZES` unset (`None`, any
  size), so they were also offered - and loadable - for Mtg1v1's 2-player
  pods, where the MTR tiebreakers (OMW) would then read points from the
  wrong game's scoring. They now declare `(3, 4, 5, 6)`, so the config
  GUI's scoring dropdown filters them out for 1v1 the same way it already
  filtered pairing logic (a 6-player Commander pod pairs with
  `PairingRandom`; the default stays `[4, 3]`). Commander tournaments with
  2-player or 7+-player pods are therefore no longer supported: the config dialog refuses to apply a configuration no
  scoring logic supports, instead of saving one with no scoring logic.
- Mtg1v1's top-cut bracket no longer crashes on Create pods when the field
  is smaller than the cut (e.g. a Top 8 cut with only 5 players); missing
  seeds are now treated as already eliminated, giving the top remaining
  seeds a bye into the next round instead of an `IndexError` (#29).
- File > Save As no longer crashes the app; it writes the tournament to the
  chosen file (#22).
- Exporting standings to a bare filename (no directory) no longer crashes;
  the file is written to the working directory. A standings auto-export that
  fails with an OS error is now logged instead of aborting every later
  action. The standings and pods export dialogs now show an error message for
  an unwritable path instead of closing the app (#24).

## [3.1.0] - 2026-08-28

### Added
- Pluggable, spec-driven algorithm parameters. Each scoring/pairing algorithm
  declares its parameters in a sidecar file `<ClassName>.params.yaml` (name,
  default, type, range, GUI widget hint, and description) - the single source of
  truth, loaded at class-definition time so nothing is hard-coded, and inherited
  by subclasses. The tournament config screen generates each parameter's widget
  from that spec (widget kind, range, percentage display, conditional fields),
  so a new algorithm's settings appear with no GUI code. Adds a `PyYAML`
  dependency.
- Per-round pairing-logic selection in the tournament config: one dropdown per
  Swiss round (the list resizes with the round count), each Random, Snake, or
  Default. Stored in `config.pairing_logics`; an empty list keeps the adaptive
  default (round 1 Random, round 2 Snake, later rounds Default). Top-cut pairing
  stays automatic.
- Modified Hareruya scoring logic. This variant removes the round-order
  dependency of Hareruya. It averages the wagering economy over every
  permutation of the Swiss round order, so the record WDD scores the same as
  DDW. It is selectable in the scoring dropdown and reuses the Hareruya wager
  settings. Exact enumeration runs up to 7 rounds. Above that, it averages a
  fixed-seed random sample of orders.
- Standardized project documentation (README, CONTRIBUTING, CODE_OF_CONDUCT, LICENSE).
- Added GPLv3 License.
- `ScoringHareruya`: draw pot points left over after `draw_redistribution_fraction`
  can now be reclaimed instead of discarded, via a new "Reclaim discarded draw
  points" checkbox and pod/tournament split slider
  (`redistribute_discarded_draw_points`, `draw_discard_pod_fraction`). Off by
  default; existing tournament files load unaffected. See
  `docs/tournament-log-spec.md` for the exact formula.

### Changed
- Tournament log format `1.1`: `config.win_points`, `bye_points`,
  `draw_points`, `wager_percent`, `wagering_starting_points`,
  `draw_redistribution_fraction`, `draw_distribution_shape`,
  `redistribute_discarded_draw_points`, and `draw_discard_pod_fraction` moved
  into a new `config.scoring_params` object, nested by whichever scoring
  algorithm reads them, instead of sitting flat alongside universal
  tournament settings regardless of which algorithm is active. `1.1` still
  reads `1.0` files with these fields flat. See `docs/tournament-log-spec.md`
  for the full field list per algorithm.
- Optimized the rating computation on the standings, pairing, and pod-power
  sorts. Each now computes the full-field rating map once and passes it down,
  instead of recomputing it per player and per opponent. Modified Hareruya also
  extracts each pod result once and replays pure integer arithmetic per
  permutation. Wagering scorings are much faster. The results are identical.
- Documented that a pod smaller than the largest pod size uses only its real
  seated wagers under Hareruya and Modified Hareruya. There is no phantom
  player. A smaller pod has a smaller pot and a smaller reward.
- Removed deprecated Discord integration mentions from documentation.

### Fixed
- The `-x/--scoring` command-line flag now works again. It crashed on launch
  (it called a `TournamentConfiguration.scoring()` method that no longer
  exists); it now writes win/draw/bye into `config.scoring_params`.

[Unreleased]: https://github.com/eVen-gits/EDH_matchmaker/compare/v4.0.0...HEAD
[4.0.0]: https://github.com/eVen-gits/EDH_matchmaker/compare/v3.1.0...v4.0.0
[3.1.0]: https://github.com/eVen-gits/EDH_matchmaker/compare/v3.0.0...v3.1.0

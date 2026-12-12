# Minimize rematches

An optional way to form Commander's Swiss tables, and an optional seat rule.
Both are derived from [Grindin Station](https://github.com/KAKAHPT/grindin-station)
(commit `e5aff574`, MIT, see `THIRD_PARTY_NOTICES.md`). They are chosen
independently: either seat rule works with any pairing logic.

## Turning it on

```python
TournamentConfiguration(
    pairing_rounds=[{"logic": "PairingMinimizeRematches",
                     "params": {"mode": "swiss"}}] * 5,
    seat_rule="seat_counts",  # optional; default "average_seat"
)
```

The pairing logic and the seat rule are chosen per Swiss round, also in the
configuration dialog. `seat_rule` above is the value of every round that sets
none of its own. To set one round's rule:

```python
{"logic": "PairingDefault", "ruleset_params": {"seat_rule": "average_seat"}}
```

A change applies to rounds paired after it. Each round in the saved log records
the rule that seated it (`rounds[i].seat_rule`, see the
[log format](tournament-log-spec.md#seat-rule)).

| Mode | What it does |
|---|---|
| `swiss` (default) | Groups by record. Round 2 of an event with 3 or more Swiss rounds snakes: tables 1 to n, then n to 1. |
| `power` | The same, but round 2 fills from the top like every other round. |
| `random` | Ignores records. It only avoids rematches and repeat short tables. |

## Record order

The pairing never reads scoring points, so it works with any scoring logic,
wager scoring included. A record is **wins first, then draws**. A bye counts
as a win. Losses and game losses count only as rounds played.

Where the rules below compare how close two records are, one draw is one step
and one win is 7 steps (or the round's number, if larger, so that draws never
outweigh a win).

## How tables are formed

Table sizes and the number of byes come from the tournament (`pod_sizes`,
`allow_bye`, `max_byes`), as for any pairing logic. This one seats tables of 4
and 3 only, so it is not offered when `pod_sizes` has any other size.

1. **Rank** by record, then opponents' win rate, opponents beaten, different
   opponents met, and the player's lot. The lot comes only from the event's
   first saved round seed and the player's `uid`, so it stays the same for the
   whole event.
2. **Byes** go to the players with the fewest short rounds (byes plus games at
   a table smaller than the preferred size), lowest ranked first.
3. **Deal** each group of equal records so that players who need the same seat
   go to different tables, then fill the tables.
4. **Remove rematches** by swapping two players, between records at most 0, a
   draw, one win, two wins and so on apart, and then with no limit.
5. **Spread short tables** by swapping someone who sat short before with
   someone who did so less often, never adding a rematch, between records at
   most one win apart.

Step 5 runs after step 4 and can leave a rematch that one more swap would fix.
A small field can also leave rematches that no swap fixes. Do not promise "no
rematches".

Players already at a table (hand-filled tables, round repair) stay there; only
the free seats are paired. Those tables keep their numbers; new tables follow
the engine's usual order (average points and table preferences). The same seeds
and inputs give the same tables.

## Seat rule `seat_counts`

Seat 1 goes to someone who has had seat 1 the fewest times at that table. Among
those orders, the engine takes the one with the lowest sum of seat weight ×
(times already in that seat)², with weights 3, 1, 1, 2 (2 for later seats),
and draws between equal ones.

`average_seat`, the default, instead seats players whose past seats had the
lowest win rate earlier. It evens out seat quality; `seat_counts` evens out how
often each player sat in each seat.

## Differences from Grindin Station

With default scoring (win 7, draw 1, loss 0, bye 7) the tables, seats and byes
match theirs when the seed, player ids and random draws are the same
(`tests/test_minimize_rematches.py` replays 57 of their rounds). They differ:

- **Other point values.** Grindin ranks by the event's points. Here a bye is a
  win whatever `bye_points` is, and `draw_points`, penalty points and wager
  points change nothing.
- **7 or more draws** by one player, which needs at least 7 rounds.
- **Table numbers, fixed tables and table sizes** follow this engine.
- **Ties and lots.** Every tie breaks deterministically here; Grindin orders
  two players with the same lot at random. Lots use Grindin's formula, but
  seat draws and the `random` mode's shuffle use this engine's seeded
  generator, so a real event does not reproduce a Grindin event's draws.

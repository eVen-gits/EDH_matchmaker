# Check a tournament log

This command checks a finished event's log file against the engine. For each
round it shows whether the tables, the seat order and the byes are what the
engine produces, so you can see which rounds a person changed by hand.

## Run the check

1. Get the engine with git, and install its runtime requirements:

    ```bash
    git clone https://github.com/eVen-gits/EDH_matchmaker.git
    cd EDH_matchmaker
    pip install -r requirements-core.txt
    ```

2. Find the commit that paired the event. It is `engine_commit` on each round
   of the log. Then check out that commit:

    ```bash
    git checkout <engine_commit>
    ```

3. Run the check:

    ```bash
    PYTHONPATH=. python -m src.verify_log event.json
    ```

The command only reads the file. The output has one line for each round:

```text
Round 1: matches
Round 2: differs - the engine does not make table 3 (1 of 12)
Round 3: matches
Round 4: cannot check - the log has no seed for this round
```

The exit code is `0` if every round matches, `1` if a round does not, and `2`
if the file cannot be read as a tournament log.

## What the answers mean

For each round, the command rebuilds the rounds before it from the log. Then it
pairs the round again with the round's seed and compares the result with the log.
[Reproducibility](tournament-log-spec.md#reproducibility) gives the rules.

| Answer | Meaning |
|---|---|
| `matches` | The engine produces the same tables, seat order and byes. A note can follow, see [below](#when-a-match-has-a-note). |
| `differs` | The engine produces something else from the same log. |
| `cannot check` | The log does not hold what the check needs, or this engine cannot pair the round again. This says nothing about the round. |

A changed round does not stop the check. The next rounds are checked against
the history as the log has it, with the change.

### When a match has a note

FairPair pairs a round with a dropped player listed in every earlier round that
they played. The log lists the player only from the round they left in. These
lists are part of the input for the random choices. If the log's own lists do
not give the logged round, the command tries again with the lists that FairPair
used. If that gives the same tables, seat order and byes, the round matches, and
a note says so. Only rounds after the drop are affected.

### When a round differs

The command cannot tell why a round differs. These are the usual causes:

- A person moved players, or gave a bye, by hand. Usually only a few tables
  differ.
- A late player was paired into the round after the other tables were made, or
  the round was repaired after a correction.
- The result of an earlier round, or a setting of the event, was changed after
  the round was paired. Usually most tables differ.

Table numbers are not compared, because players can ask for a fixed table and the
log does not record that.

### When a round cannot be checked

- **No seed.** A person seated the whole round by hand, or the file is older than
  log format `1.4`.
- **No engine commit, or another one.** Only the commit that paired a round can
  check it, because a different commit can pair differently. If the log names no
  commit, the engine that paired the round did not know its commit, or a person
  reset the round and seated it by hand.
- **The commit of this engine is not known.** The engine is not a git checkout,
  or its `src/` directory has local changes.
- **A table without a result** in the round before, or a round that is not
  paired.

## Limits

The command refuses a file larger than 20 MB, or with more than 2000 players or
100 rounds.

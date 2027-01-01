# Check a tournament log

A finished event's log file says which tables, seats and byes each round had.
This check pairs every round again with the engine and compares. For each round
it shows whether the tables, the seat order and the byes are what the engine
produces, so you can see which rounds a person changed by hand.

You can run the check here, in your browser, or with a command on your own
computer.

## Check in your browser

Choose a tournament log: a JSON file saved by the desktop app, or downloaded
from FairPair. The file is read in your browser and is never uploaded.

<div id="log-check">
  <p class="log-check-fallback">This check needs JavaScript.</p>
  <p><label>Tournament log (JSON) <input type="file" accept=".json,application/json"></label></p>
  <p class="log-check-status" role="status" aria-live="polite"></p>
  <div class="log-check-result" hidden>
    <p class="log-check-summary"></p>
    <ul class="log-check-lines"></ul>
  </div>
</div>

The first check downloads about 17 MB: Python for the browser ([Pyodide](https://pyodide.org))
and the engine's code. Later checks in the same visit reuse it. The engine is
the code that paired the round, because only that commit can check a round. The
page asks GitHub for the commit named in each round of the log, and it runs that
commit only if it is on the engine's `master` branch. GitHub also serves commits
of forks under the engine's address, and a fork's code is not run. This sends
GitHub, and jsDelivr when it serves a file instead, the commit hashes of the
log, and nothing else from it. GitHub answers at most 60 such requests an hour
for each internet address, and signing in to GitHub in the browser does not
raise that.

### What a match proves

A match proves that the tables, the seats and the byes of the round are the
engine's own output from the inputs in the log (the players, the earlier
rounds and their results, the event's settings) and the round's seed.

It does not prove:

- That the results are true. They are inputs, and the check takes them as they
  are logged.
- That the seed of round 1 was the first one drawn. An organizer who resets the
  round and pairs it again with a seed they like gets a round that matches.
- Anything about a round that is marked `cannot check`.

## Check on the command line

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

The check in the browser adds two more, because it fetches the engine itself:

- **A commit that is not on `master`.** The page does not run the code of a
  fork.
- **A commit from before the check existed** (December 15, 2026), which has no
  `src/verify_log.py`.

## Limits

The command and the page refuse a file larger than 20 MB, or with more than 2000
players or 100 rounds.

// Runs src/verify_log.py, unchanged, in the reader's browser with Pyodide
// (CPython compiled to WebAssembly). The log is read here and handed to Python
// in memory; it is never sent anywhere. Only engine commit hashes leave the
// browser, to GitHub (and to jsDelivr if it serves a file instead), to fetch the
// engine that paired each round.
// See docs/verify-log.md for what the answers mean.
(function () {
  "use strict";

  const REPO = "eVen-gits/EDH_matchmaker";
  const PYODIDE_VERSION = "314.0.8";
  const PYODIDE_BASE = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
  // SRI of pyodide.js at the pinned version; the packages it loads are checked
  // against the hashes in its lock file.
  const PYODIDE_SRI = "sha384-0Tw0jFeRF+UzB1HbzjzDi5ZNMyMclQPHmYkEquv9V+lAj/rZBHxu1c35Uq28kDPo";
  const PACKAGES = ["numpy", "pyyaml", "requests", "tqdm", "typing-extensions"];
  const ONE_V_ONE_RULESETS = ["Mtg1v1Ruleset"];
  const FULL_HASH = /^[0-9a-f]{40}$/;
  const ENGINE_FILE = /^src\/.*\.(py|ya?ml)$/;
  const FETCH_PARALLEL = 8;
  const REQUEST_TIMEOUT_MS = 60000;

  // The limits of src/verify_log.py, applied first so that a file it would
  // refuse does not cost a 17 MB download.
  const MAX_BYTES = 20 * 1024 * 1024;
  const MAX_PLAYERS = 2000;
  const MAX_ROUNDS = 100;

  class Problem extends Error {}

  class RateLimited extends Problem {
    constructor(reset) {
      const when = reset
        ? ` It resets at ${new Date(reset * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}.`
        : "";
      super(
        "GitHub lets each internet address make 60 of these requests an hour, and this address has used them." +
          when +
          " Try again then."
      );
    }
  }

  const OFFLINE =
    "The check needs the internet: it loads the checker and the engine's code from the web. " +
    "Your file stays in the browser. Connect and try again.";

  // ---- Pyodide and the engines, shared by every page of the site -----------

  let pyodidePromise = null;
  let networkxLoaded = false;
  // commit -> promise of { root } or { cannot: reason }
  const engines = new Map();
  let busy = false;

  function loadScript(src, integrity) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.integrity = integrity;
      s.crossOrigin = "anonymous";
      s.onload = resolve;
      s.onerror = () => reject(new TypeError("script failed to load"));
      document.head.appendChild(s);
    });
  }

  function getPyodide(say) {
    if (!pyodidePromise) {
      pyodidePromise = (async () => {
        say("Loading the checker (Python in WebAssembly, about 17 MB the first time)...");
        if (typeof loadPyodide === "undefined") {
          await loadScript(PYODIDE_BASE + "pyodide.js", PYODIDE_SRI);
        }
        // eslint-disable-next-line no-undef
        const py = await loadPyodide({ indexURL: PYODIDE_BASE });
        await py.loadPackage(PACKAGES, { messageCallback() {}, errorCallback() {} });
        return py;
      })().catch((e) => {
        pyodidePromise = null; // let the next try start over
        throw e;
      });
    }
    return pyodidePromise;
  }

  // networkx from Pyodide's own list pulls in matplotlib. The engine only needs
  // networkx's graph code, so its wheel is installed alone.
  async function loadNetworkx(py, say) {
    if (networkxLoaded) return;
    say("Loading networkx for the 1v1 pairing...");
    const lock = await (await fetchOk(PYODIDE_BASE + "pyodide-lock.json")).json();
    const pkg = lock.packages.networkx;
    const wheel = await (await fetchOk(PYODIDE_BASE + pkg.file_name)).arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", wheel);
    const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
    if (hex !== pkg.sha256) throw new Problem("The networkx package did not match its checksum, so it was not used.");
    py.unpackArchive(wheel, "wheel");
    networkxLoaded = true;
  }

  async function fetchOk(url, init) {
    const res = await fetch(url, init);
    if (!res.ok) throw new Problem(`${new URL(url).host} answered ${res.status} for ${url}.`);
    return res;
  }

  async function github(path) {
    const res = await fetch(`https://api.github.com/repos/${REPO}/${path}`, {
      headers: { Accept: "application/vnd.github+json" },
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (res.status === 403 || res.status === 429) {
      if (res.headers.get("x-ratelimit-remaining") === "0" || res.status === 429) {
        throw new RateLimited(Number(res.headers.get("x-ratelimit-reset")) || 0);
      }
    }
    return res;
  }

  // ---- The engine at one commit --------------------------------------------

  async function onMaster(commit) {
    // Base master, head the commit: "identical" or "behind" mean the commit is
    // in master's history. GitHub serves a fork's commits under this repository
    // too, and those come back "ahead" or "diverged".
    const res = await github(`compare/master...${commit}`);
    if (res.status === 404) {
      return "GitHub does not know this commit in the engine's repository.";
    }
    if (!res.ok) throw new Problem(`GitHub answered ${res.status} when asked about the commit.`);
    const status = (await res.json()).status;
    return ["identical", "behind"].includes(status)
      ? null
      : "this commit is not on the engine's master branch (it may come from a fork), so it is not run";
  }

  async function listEngineFiles(commit) {
    // jsDelivr has a listing API too, but it does not answer for this repository.
    const res = await github(`git/trees/${commit}?recursive=1`);
    if (!res.ok) throw new Problem(`GitHub answered ${res.status} when asked for the engine's files.`);
    const tree = await res.json();
    if (tree.truncated) throw new Problem("GitHub cut the list of the engine's files short.");
    return tree.tree.filter((t) => t.type === "blob" && ENGINE_FILE.test(t.path)).map((t) => t.path);
  }

  async function fetchEngineFile(commit, path) {
    let res = null;
    try {
      res = await fetch(`https://raw.githubusercontent.com/${REPO}/${commit}/${path}`, {
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
    } catch (e) {
      // try the mirror
    }
    if (!res || !res.ok) {
      res = await fetchOk(`https://cdn.jsdelivr.net/gh/${REPO}@${commit}/${path}`, {
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
    }
    return res.text();
  }

  async function mapLimit(items, limit, fn) {
    const out = new Array(items.length);
    let next = 0;
    await Promise.all(
      Array.from({ length: Math.min(limit, items.length) }, async () => {
        while (next < items.length) {
          const i = next++;
          out[i] = await fn(items[i]);
        }
      })
    );
    return out;
  }

  function prepareEngine(py, commit, say) {
    if (!engines.has(commit)) {
      const p = (async () => {
        const reason = await onMaster(commit);
        if (reason) return { cannot: reason };
        const files = await listEngineFiles(commit);
        if (!files.includes("src/verify_log.py")) {
          return { cannot: "it was paired before the log check existed" };
        }
        say(`Fetching the engine at commit ${commit.slice(0, 7)} (${files.length} files)...`);
        const root = `/engine-${commit}`;
        await mapLimit(files, FETCH_PARALLEL, async (path) => {
          const body = await fetchEngineFile(commit, path);
          py.FS.mkdirTree(`${root}/${path.split("/").slice(0, -1).join("/")}`);
          py.FS.writeFile(`${root}/${path}`, body);
        });
        return { root };
      })();
      // Keep a failure out of the cache, so a retry asks again.
      p.catch(() => engines.delete(commit));
      engines.set(commit, p);
    }
    return engines.get(commit);
  }

  const RUNNER = `
import json, os, sys
for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[name]  # the modules of an earlier commit
os.environ["EDH_ENGINE_COMMIT"] = commit
sys.path.insert(0, root)
try:
    from src import verify_log
    try:
        answer = {"rounds": [[c.seq, c.status, c.reason] for c in verify_log.verify(json.loads(log_text))]}
    except verify_log.LogError as e:
        answer = {"error": str(e)}
finally:
    sys.path.remove(root)
json.dumps(answer)
`;

  async function runEngine(py, commit, root, logText) {
    py.globals.set("log_text", logText);
    py.globals.set("commit", commit);
    py.globals.set("root", root);
    try {
      return JSON.parse(await py.runPythonAsync(RUNNER));
    } finally {
      for (const name of ["log_text", "commit", "root"]) py.globals.delete(name);
    }
  }

  // ---- The check -----------------------------------------------------------

  function printable(text) {
    // One line, without the control characters a file can hold.
    return Array.from(String(text), (c) => (/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}\p{Cs}]/u.test(c) ? "?" : c)).join("");
  }

  function parseLog(text, size) {
    if (size > MAX_BYTES) {
      throw new Problem(`The file is larger than ${MAX_BYTES / 2 ** 20} MB, the most this checks.`);
    }
    let log;
    try {
      log = JSON.parse(text);
    } catch (e) {
      throw new Problem(`The file is not valid JSON: ${e.message}.`);
    }
    const isObj = (x) => x && typeof x === "object" && !Array.isArray(x);
    if (!isObj(log) || !Array.isArray(log.rounds) || !Array.isArray(log.players) || !isObj(log.config)) {
      throw new Problem("The file is not a tournament log: it has no config, players and rounds.");
    }
    if (log.players.length > MAX_PLAYERS) {
      throw new Problem(`The log has ${log.players.length} players; at most ${MAX_PLAYERS} can be checked.`);
    }
    if (Math.max(log.rounds.length, Number(log.config.n_rounds) || 0) > MAX_ROUNDS) {
      throw new Problem(`The log has more than ${MAX_ROUNDS} rounds, the most that can be checked.`);
    }
    return log;
  }

  // Answers that need no engine: the same order as src/verify_log.py.
  function unrunnable(round) {
    const pods = Array.isArray(round.pods) ? round.pods : [];
    if (!pods.length && !(Array.isArray(round.byes) && round.byes.length)) return "the round is not paired";
    if (round.seed === null || round.seed === undefined) return "the log has no seed for this round";
    if (!round.engine_commit) return "the log does not say which engine commit paired this round";
    if (typeof round.engine_commit !== "string" || !FULL_HASH.test(round.engine_commit)) {
      return "the engine commit in the log is not a full commit hash";
    }
    return null;
  }

  async function check(text, size, say) {
    const log = parseLog(text, size);
    const answers = log.rounds.map((r) => {
      const reason = r && typeof r === "object" ? unrunnable(r) : "the round is not paired";
      return reason ? ["cannot check", reason] : null;
    });
    const commits = [...new Set(log.rounds.filter((_, i) => !answers[i]).map((r) => r.engine_commit))];

    if (commits.length) {
      const py = await getPyodide(say);
      if (ONE_V_ONE_RULESETS.includes(log.config.ruleset)) await loadNetworkx(py, say);
      for (const commit of commits) {
        const idx = log.rounds.map((r, i) => (!answers[i] && r.engine_commit === commit ? i : -1)).filter((i) => i >= 0);
        const fail = (reason) => idx.forEach((i) => (answers[i] = ["cannot check", reason]));
        say(`Confirming commit ${commit.slice(0, 7)} with GitHub...`);
        let engine;
        try {
          engine = await prepareEngine(py, commit, say);
        } catch (e) {
          if (e instanceof Problem) {
            fail(e.message);
            continue;
          }
          throw e; // the network is down
        }
        if (engine.cannot) {
          fail(engine.cannot);
          continue;
        }
        say(`Checking the rounds paired by commit ${commit.slice(0, 7)}...`);
        const result = await runEngine(py, commit, engine.root, text);
        if (result.error) {
          fail(`the checker at this commit cannot read the log (${result.error})`);
          continue;
        }
        for (const i of idx) {
          const row = result.rounds[i];
          answers[i] = row ? [row[1], row[2]] : ["cannot check", "the checker gave no answer for this round"];
        }
      }
    }
    return answers.map(([status, reason], i) => ({ n: i + 1, status, reason }));
  }

  // ---- The page ------------------------------------------------------------

  function summarize(rows) {
    if (!rows.length) return { cls: "none", text: "The log has no rounds." };
    const count = (s) => rows.filter((r) => r.status === s).length;
    const [m, d, c] = [count("matches"), count("differs"), count("cannot check")];
    const of = `${rows.length} ${rows.length === 1 ? "round" : "rounds"}`;
    if (m === rows.length) return { cls: "ok", text: `All ${of} match the engine.` };
    const parts = [];
    if (m) parts.push(`${m} match`);
    if (d) parts.push(`${d} ${d === 1 ? "differs" : "differ"}`);
    if (c) parts.push(`${c} cannot be checked`);
    return { cls: d ? "bad" : "warn", text: `${parts.join(", ")} (of ${of}).` };
  }

  function explainError(e) {
    if (e instanceof Problem) return e.message;
    if (e instanceof TypeError || !navigator.onLine) return OFFLINE;
    if (e && e.name === "PythonError") {
      return "The checker stopped on this file. It may not be a tournament log. Run the command-line check to see the details.";
    }
    return `The check failed: ${printable(e && e.message ? e.message : e)}`;
  }

  function init() {
    const root = document.getElementById("log-check");
    if (!root || root.dataset.ready) return;
    root.dataset.ready = "1";
    const input = root.querySelector("input[type=file]");
    const status = root.querySelector(".log-check-status");
    const result = root.querySelector(".log-check-result");
    const summary = root.querySelector(".log-check-summary");
    const lines = root.querySelector(".log-check-lines");
    root.querySelector(".log-check-fallback")?.remove();

    const say = (t) => {
      status.textContent = t;
    };
    const showError = (message) => {
      result.hidden = true;
      status.textContent = message;
      status.classList.add("log-check-error");
    };

    input.addEventListener("change", async () => {
      const file = input.files[0];
      if (!file) return;
      if (busy) {
        showError("A check is already running. Wait for it to end, then choose the file again.");
        return;
      }
      busy = true;
      input.disabled = true;
      status.classList.remove("log-check-error");
      result.hidden = true;
      try {
        say("Reading the file...");
        const text = await file.text();
        const rows = await check(text, file.size, say);
        const s = summarize(rows);
        summary.className = `log-check-summary log-check-${s.cls}`;
        summary.textContent = s.text;
        lines.replaceChildren(
          ...rows.map((r) => {
            const li = document.createElement("li");
            li.textContent = printable(`Round ${r.n}: ${r.status}` + (r.reason ? ` - ${r.reason}` : ""));
            li.className = `log-check-${r.status === "matches" ? "ok" : r.status === "differs" ? "bad" : "warn"}`;
            return li;
          })
        );
        result.hidden = false;
        say("");
      } catch (e) {
        showError(explainError(e));
      } finally {
        busy = false;
        input.disabled = false;
        input.value = ""; // choosing the same file again runs it again
      }
    });
  }

  // Material's instant navigation swaps the page without reloading this
  // script, and announces each page on document$.
  if (typeof document$ !== "undefined") document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

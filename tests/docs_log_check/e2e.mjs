// Checks the in-browser log check of docs/verify-log.md end to end: it builds
// the docs, serves them, and drives headless Chromium over engine-made logs.
//
//   PYTHON=<python with requirements-core> MKDOCS=<mkdocs> CHROMIUM=<chrome binary> \
//     node tests/docs_log_check/e2e.mjs        (playwright-core must be installed)
//
// It needs the internet: the page fetches Pyodide from jsDelivr and the engine
// at the commit the fixtures name from GitHub. GitHub answers 60 unauthenticated
// API requests an hour, so the script asks for each URL once per run. Not part of
// CI for that reason; run it when docs/javascripts/verify-log.js or the docs
// build changes. The expected answers of the untouched and edited logs come from
// the command line check at the same commit.
import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, "../..");
const { PYTHON, MKDOCS, CHROMIUM } = process.env;
// The commit of the fixtures: on master, and the code that paired them.
const PINNED = "f8327624888a8694f2ad1a0dc788a089a0557912";
const BEFORE_CHECK = "1abdb5b429473397058a58d3bc29bd59f0aa548e"; // master, before src/verify_log.py
const FORK = "44384d56bb5d055332e2ad223484b58bc8294dcf"; // a commit of a fork, not on master
const SECRET = "SECRET-MARKER-ZZ9";

const otherMaster = execFileSync("git", ["-C", repo, "rev-parse", "e4acf84"]).toString().trim();
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "log-check-"));

const fixture = (name) => JSON.parse(fs.readFileSync(path.join(here, "fixtures", name + ".json"), "utf8"));
// The reference answers: the command line check run on PINNED's own files.
const engine = path.join(tmp, "engine");
fs.mkdirSync(engine);
execFileSync("sh", ["-c", `git -C "${repo}" archive ${PINNED} src | tar -x -C "${engine}"`]);
const cli = (log) => {
  const f = path.join(tmp, "cli.json");
  fs.writeFileSync(f, JSON.stringify(log));
  try {
    return execFileSync(PYTHON, ["-m", "src.verify_log", f], {
      cwd: engine, env: { PATH: process.env.PATH, PYTHONPATH: engine, EDH_ENGINE_COMMIT: PINNED },
    }).toString().trim().split("\n");
  } catch (e) {
    return e.stdout.toString().trim().split("\n"); // exit 1: some round does not match
  }
};

// ---- a static server for the built site -------------------------------------
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json" };
const server = http.createServer((req, res) => {
  let p = path.join(tmp, "site", decodeURIComponent(req.url.split("?")[0]));
  if (fs.existsSync(p) && fs.statSync(p).isDirectory()) p = path.join(p, "index.html");
  if (!fs.existsSync(p)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { "content-type": types[path.extname(p)] || "application/octet-stream" }).end(fs.readFileSync(p));
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const origin = `http://127.0.0.1:${server.address().port}`;
// Material's instant navigation only takes links inside site_url, so the
// site is built for the address it is served from.
const config = path.join(tmp, "mkdocs.yml");
fs.writeFileSync(config, `INHERIT: ${path.join(repo, "mkdocs.yml")}\nsite_url: ${origin}/\ndocs_dir: ${path.join(repo, "docs")}\n`);
execFileSync(MKDOCS, ["build", "-q", "-f", config, "-d", path.join(tmp, "site")], { cwd: repo, env: { ...process.env, PYTHONPATH: repo, NO_MKDOCS_2_WARNING: "1" } });

// ---- the browser ---------------------------------------------------------------
const browser = await chromium.launch({ executablePath: CHROMIUM, args: ["--no-sandbox"] });
const context = await browser.newContext();
const cache = new Map(); // real answers, fetched once per URL
const requests = [];
let offline = false;
// setOffline only switches off the browser's own network. The routes below
// answer from Node, so they refuse while this is set.
const setOffline = async (on) => { offline = on; await context.setOffline(on); };
let stubs = []; // [predicate, handler] for the scenario under way
await context.route(/^https:\/\/(api\.github\.com|raw\.githubusercontent\.com)\//, async (route) => {
  const url = route.request().url();
  if (offline) return route.abort("internetdisconnected");
  for (const [match, handler] of stubs) if (match(url)) return handler(route);
  if (!cache.has(url)) {
    const r = await route.fetch();
    cache.set(url, { status: r.status(), headers: r.headers(), body: await r.body() });
  }
  await route.fulfill(cache.get(url));
});

function newPage() {
  return context.newPage().then((page) => {
    page.on("request", (r) => {
      if (!r.url().startsWith(origin)) requests.push({ url: r.url(), body: r.postData() });
    });
    page.on("pageerror", (e) => { throw e; });
    return page;
  });
}

const text = (page, sel) => page.locator(sel).allInnerTexts();
async function choose(page, log, { name = "event.json", raw } = {}) {
  await page.setInputFiles("#log-check input[type=file]", {
    name, mimeType: "application/json", buffer: raw ?? Buffer.from(JSON.stringify(log)),
  });
  // What a reader sees: the result block, or the error message, must be visible.
  const result = page.locator("#log-check .log-check-result");
  const error = page.locator("#log-check .log-check-status.log-check-error");
  await page.waitForFunction(
    () => [".log-check-result", ".log-check-status.log-check-error"].some((s) => document.querySelector("#log-check " + s)?.checkVisibility()),
    null, { timeout: 180000 },
  );
  const shown = await result.isVisible();
  return {
    lines: shown ? await page.locator("#log-check .log-check-lines li").evaluateAll((lis) => lis.map((li) => li.innerText)) : [],
    summary: shown ? await page.locator("#log-check .log-check-summary").innerText() : undefined,
    message: shown ? "" : await error.innerText(),
    failed: !shown,
  };
}
async function openCheckPage(page) {
  await page.goto(origin + "/verify-log/");
  await page.waitForSelector("#log-check input[type=file]");
}

const results = [];
async function scenario(id, fn) {
  if (process.env.SCENARIOS && !process.env.SCENARIOS.split(",").includes(id)) return;
  const t0 = Date.now();
  stubs = [];
  try {
    const note = await fn();
    results.push({ id, ok: true });
    console.log(`PASS ${id} (${((Date.now() - t0) / 1000).toFixed(1)} s)${note ? "\n" + note : ""}`);
  } catch (e) {
    results.push({ id, ok: false });
    console.log(`FAIL ${id}: ${e.message}`);
  }
}
const engineFetches = (commit) => requests.filter((r) => r.url.includes(`/${commit}/`) || r.url.includes(`@${commit}/`));

const commander = fixture("commander");
const hasNetworkx = () => requests.some((r) => /networkx/.test(r.url));

await scenario("match-commander", async () => {
  const page = await newPage();
  // Instant navigation: arrive from another page by the site's own link.
  await page.goto(origin + "/");
  await page.click("a.md-nav__link:has-text('Check a tournament log')");
  await page.waitForSelector("#log-check input[type=file]");
  assert.equal(await page.url(), origin + "/verify-log/");
  const marked = structuredClone(commander);
  marked.players[0].name = SECRET;
  requests.length = 0;
  const out = await choose(page, marked);
  assert.deepEqual(out.lines, cli(marked));
  assert.ok(out.lines.length === 4 && out.lines.every((l) => l.endsWith(": matches")), out.lines.join("|"));
  assert.equal(out.summary, "All 4 rounds match the engine.");
  assert.ok(!hasNetworkx(), "networkx was loaded for a Commander log");
  for (const r of requests) {
    assert.ok(!(r.body || "").includes(SECRET) && !decodeURIComponent(r.url).includes(SECRET), "log content left the browser: " + r.url);
    assert.ok(/^https:\/\/(api\.github\.com|raw\.githubusercontent\.com|cdn\.jsdelivr\.net)\//.test(r.url), "unexpected host " + r.url);
    assert.ok(!r.body, "a request has a body: " + r.url);
  }
  const hosts = [...new Set(requests.map((r) => new URL(r.url).host))].sort().join(", ");
  return `  lines equal the command line's: ${out.lines.join("; ")}\n  hosts: ${hosts}; ${requests.length} requests, none carrying the log`;
});

await scenario("instant-navigation", async () => {
  const page = await newPage();
  await page.goto(origin + "/");
  await page.evaluate(() => { window.noReload = true; });
  const link = "a.md-nav__link:has-text('Check a tournament log')";
  await page.click(link);
  await page.waitForSelector("#log-check input[type=file]");
  await page.click("a.md-nav__link:has-text('Catan Architecture')");
  await page.waitForURL("**/catan/", { waitUntil: "commit" });
  await page.click(link);
  await page.waitForSelector("#log-check input[type=file]");
  assert.ok(await page.evaluate(() => window.noReload), "the page was reloaded, not swapped");
  assert.equal(await page.locator("#log-check").count(), 1);
  assert.equal(await page.locator("#log-check input[type=file]").count(), 1);
  assert.equal(await page.locator("#log-check .log-check-fallback").count(), 0, "fallback text stays after init");
  const out = await choose(page, commander);
  assert.equal(out.summary, "All 4 rounds match the engine.");
  // And back to the page once a check has run, with the engine already loaded.
  await page.click("a.md-nav__link:has-text('Catan Architecture')");
  await page.waitForURL("**/catan/", { waitUntil: "commit" });
  await page.click(link);
  await page.waitForSelector("#log-check input[type=file]");
  const again = await choose(page, commander);
  assert.equal(again.summary, "All 4 rounds match the engine.");
  assert.ok(await page.evaluate(() => window.noReload), "the page was reloaded, not swapped");
  assert.equal(await page.locator("#log-check").count(), 1);
});

await scenario("differs-swapped-seat", async () => {
  const log = structuredClone(commander);
  const pod = log.rounds[1].pods.find((p) => p.players.length > 2);
  [pod.players[0], pod.players[1]] = [pod.players[1], pod.players[0]];
  const page = await newPage();
  await openCheckPage(page);
  const out = await choose(page, log);
  assert.deepEqual(out.lines, cli(log));
  assert.match(out.lines[1], /^Round 2: differs - /);
  assert.equal(out.lines[0], "Round 1: matches");
  assert.match(out.summary, /differ/);
  return "  " + out.lines.join("\n  ");
});

await scenario("cannot-check-no-seed", async () => {
  const log = structuredClone(commander);
  delete log.rounds[2].seed;
  const page = await newPage();
  await openCheckPage(page);
  const out = await choose(page, log);
  assert.deepEqual(out.lines, cli(log));
  assert.equal(out.lines[2], "Round 3: cannot check - the log has no seed for this round");
  return "  " + out.lines.join("\n  ");
});

await scenario("no-commit-round", async () => {
  const log = structuredClone(commander);
  delete log.rounds[0].engine_commit;
  const page = await newPage();
  await openCheckPage(page);
  const out = await choose(page, log);
  assert.equal(out.lines[0], "Round 1: cannot check - the log does not say which engine commit paired this round");
  return "  " + out.lines.join("\n  ");
});

await scenario("fork-commit", async () => {
  const log = structuredClone(commander);
  for (const r of log.rounds) r.engine_commit = FORK;
  const page = await newPage();
  await openCheckPage(page);
  requests.length = 0;
  const out = await choose(page, log);
  assert.ok(out.lines.every((l) => /: cannot check - this commit is not on the engine's master branch/.test(l)), out.lines.join("|"));
  assert.equal(engineFetches(FORK).filter((r) => r.url.includes("raw.githubusercontent") || r.url.includes("cdn.jsdelivr.net/gh")).length, 0, "the fork's code was fetched");
  return "  " + out.lines[0];
});

await scenario("before-the-check-existed", async () => {
  const log = structuredClone(commander);
  for (const r of log.rounds) r.engine_commit = BEFORE_CHECK;
  const page = await newPage();
  await openCheckPage(page);
  const out = await choose(page, log);
  assert.ok(out.lines.every((l) => l.endsWith("cannot check - it was paired before the log check existed")), out.lines.join("|"));
});

await scenario("two-commits", async () => {
  const log = structuredClone(commander);
  log.rounds[0].engine_commit = otherMaster;
  const page = await newPage();
  await openCheckPage(page);
  requests.length = 0;
  const out = await choose(page, log);
  assert.deepEqual(out.lines, [
    "Round 1: matches", "Round 2: matches", "Round 3: matches", "Round 4: matches",
  ]);
  assert.ok(engineFetches(otherMaster).length > 0 && engineFetches(PINNED).length > 0, "both commits are fetched");
});

await scenario("one-v-one", async () => {
  const log = fixture("one-v-one");
  const page = await newPage();
  await openCheckPage(page);
  requests.length = 0;
  const out = await choose(page, log);
  assert.deepEqual(out.lines, cli(log));
  assert.equal(out.lines.length, 7);
  assert.ok(out.lines.every((l) => l.endsWith(": matches")));
  assert.ok(requests.some((r) => /networkx-[\d.]+-py3-none-any\.whl/.test(r.url)), "networkx wheel not loaded");
  assert.ok(!requests.some((r) => /matplotlib/.test(r.url)), "matplotlib was loaded");
  return `  ${out.summary} ${out.lines.length} lines equal the command line's; networkx wheel loaded, matplotlib not`;
});

await scenario("size-limits", async () => {
  const page = await newPage();
  await openCheckPage(page);
  requests.length = 0;
  let out = await choose(page, null, { raw: Buffer.alloc(20 * 1024 * 1024 + 1, 32) });
  assert.equal(out.message, "The file is larger than 20 MB, the most this checks.");
  const many = structuredClone(commander);
  many.players = Array.from({ length: 2001 }, (_, i) => ({ ...commander.players[0], uid: String(i) }));
  out = await choose(page, many);
  assert.equal(out.message, "The log has 2001 players; at most 2000 can be checked.");
  many.players = commander.players;
  many.rounds = Array.from({ length: 101 }, () => commander.rounds[0]);
  out = await choose(page, many);
  assert.equal(out.message, "The log has more than 100 rounds, the most that can be checked.");
  out = await choose(page, null, { raw: Buffer.from("{nope") });
  assert.match(out.message, /^The file is not valid JSON/);
  out = await choose(page, { hello: 1 });
  assert.match(out.message, /^The file is not a tournament log/);
  assert.equal(requests.length, 0, "a refused file cost network requests: " + requests.map((r) => r.url));
});

await scenario("rate-limited", async () => {
  stubs.push([(u) => u.includes("api.github.com"), (route) => route.fulfill({
    status: 403, headers: { "access-control-allow-origin": "*", "access-control-expose-headers": "X-RateLimit-Remaining, X-RateLimit-Reset", "x-ratelimit-remaining": "0", "x-ratelimit-reset": String(Math.floor(Date.now() / 1000) + 1800) },
    body: '{"message":"API rate limit exceeded"}',
  })]);
  const page = await newPage();
  await openCheckPage(page);
  const out = await choose(page, commander);
  assert.ok(out.lines.every((l) => /cannot check - GitHub lets each internet address make 60 of these requests an hour/.test(l)), out.lines.join("|"));
  return "  " + out.lines[0];
});

await scenario("offline-then-retry", async () => {
  const page = await newPage();
  await openCheckPage(page);
  let out;
  try {
    await setOffline(true);
    out = await choose(page, commander);
  } finally {
    await setOffline(false);
  }
  assert.ok(out.failed && out.message.startsWith("The check needs the internet"), out.message);
  out = await choose(page, commander);
  assert.equal(out.summary, "All 4 rounds match the engine.", "retry after going back online");
  // The checker is loaded now, and the engine of another master commit is not.
  const other = structuredClone(commander);
  for (const r of other.rounds) r.engine_commit = otherMaster;
  try {
    await setOffline(true);
    out = await choose(page, other);
  } finally {
    await setOffline(false);
  }
  assert.ok(out.failed && out.message.startsWith("The check needs the internet"), out.message);
});

await scenario("mirror-fallback", async () => {
  stubs.push([(u) => u.includes("raw.githubusercontent.com"), (r) => r.abort()]);
  const page = await newPage();
  await openCheckPage(page);
  requests.length = 0;
  const out = await choose(page, commander);
  assert.equal(out.summary, "All 4 rounds match the engine.");
  assert.ok(requests.some((r) => r.url.includes("cdn.jsdelivr.net/gh/")), "jsDelivr was not used for the files");
});

await scenario("tree-listing-fails", async () => {
  stubs.push([(u) => u.includes("/git/trees/"), (r) => r.fulfill({ status: 500, headers: { "access-control-allow-origin": "*" }, body: "{}" })]);
  const page = await newPage();
  await openCheckPage(page);
  const out = await choose(page, commander);
  assert.ok(out.lines.every((l) => l.includes("cannot check - GitHub answered 500 when asked for the engine's files.")), out.lines.join("|"));
});

await browser.close();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length} of ${results.length} scenarios passed`);
process.exit(failed.length ? 1 : 0);

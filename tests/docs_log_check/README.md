# Docs log check, end to end

`e2e.mjs` drives the in-browser log check of `docs/verify-log.md`
(`docs/javascripts/verify-log.js`) in headless Chromium: Commander and 1v1
logs made by the engine, a swapped seat, a removed seed, a fork commit, a
commit from before the check existed, refused files, GitHub's rate limit,
offline use and Material's instant navigation.

It needs the internet (Pyodide from jsDelivr, the engine at the fixtures'
commit from GitHub), so it is not part of CI. GitHub answers 60 unauthenticated
API requests an hour; the script asks for each URL once per run, and a run uses
about 8 of them.

```bash
cd tests/docs_log_check && npm install --no-save playwright-core && cd ../..   # node_modules is git-ignored
PYTHON=<python with requirements-core.txt> MKDOCS=<mkdocs> CHROMIUM=<chrome binary> \
  node tests/docs_log_check/e2e.mjs
```

`fixtures/` holds two logs made by `make_logs.py` at the engine commit
`f832762` (`PINNED` in `e2e.mjs`). The page checks them with the engine that
GitHub serves at that commit, so they keep matching whatever the engine does
later, and the expected lines come from the command line check run on that
commit's own `src/`. To make new ones, set `PINNED` to a commit on master,
check out that commit and run `make_logs.py` once with `EDH_ENGINE_COMMIT` set
to it; it writes both fixtures.

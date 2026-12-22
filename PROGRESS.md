# PROGRESS

Work follows `PROMPT.md` stages against `SPEC.md`. Each stage ends green
(`ruff check`, `ruff format --check`, `mypy --strict src/`, `pytest --cov` ≥ 85%) and a commit.

| # | Stage | Status |
|---|---|---|
| 1 | Skeleton, config, dataset, CLI skeleton | done |
| 2 | Targets, run, batch mode, fast run | done |
| 3 | Scorers and metrics | done |
| 4 | Store, compare, gates | done |
| 5 | Reports | done |
| 6 | Demos, CI gate, docs, project page | done — waiting for the owner's "готово" before the final commit |

## Stage 1 — done

- `pyproject.toml` (hatchling, version from `__init__.py`), license (MIT at first, proprietary since 22.12.2026), `.gitignore`.
- `config.py`: pydantic models for every target, scorer, `run`, `gates`, `pricing`;
  clear errors; `temperature`/`top_p`/`top_k` rejected for Claude targets, chain steps and
  judges; the fast run cannot be enabled from the config or `--set`; `--set key=value` overrides.
- `dataset.py`: JSONL with line numbers, unique ids, dialogs must end with a user message;
  `pii.py` + PII warnings in `validate`.
- `cli.py`: all commands from SPEC §10; `init` and `validate` complete, others are stubs.
- `ci.yml`: ubuntu + windows, Python 3.11–3.13, Node 24.

## Stage 2 — done

- `targets/`: `anthropic` and `chain` only build requests; `command` (modes `request` — default —
  and `answer`, multi-step, no shell, `shutil.which`, UTF-8 + `PYTHONUTF8`), `python` (answer,
  `Response`, or `anthropic_request`), `http` (JSONPath subset), `openai_compat`, `mock`.
- `runner.py`: rounds of requests — every round is sent one way: `batch.py` (Message Batches,
  default), `direct.py` (`--fast`, regular calls at full price, printed warning), or `--mock`.
  A chain or a multi-step entry point gets one round per step.
- `batch.py`: chunks, budget reserved before each batch, state saved right after creation,
  pending batches collected by the next run (no double payment), `errored`/`expired` retried once,
  `tcevals batches` and `tcevals batches cancel`.
- `pricing.yaml` + `pricing.py`: table from SPEC §7, batch discount 0.5, tiers, cache reads,
  null for unknown prices. Budget with an unknown price is a config error.
- Cache by the rendered request (system file contents, template output, model, params, repeat);
  shared by batch and fast runs. Our HTTP retries with tenacity; SDK retries disabled.
- `store.py` (file `RunStore`) saves every run; `tcevals run` prints a summary.

## Stage 3 — done

- `scorers/`: exact (also JSON equality), contains (all/any), regex, json_schema (`schema` or
  `schema_file`), numeric (abs/rel tolerance, `10,4` parsed), classification (normalisation,
  aliases, critical errors), judge and grounded (strict JSON verdict via structured outputs,
  one retry on an invalid verdict, cost counted separately, cached), ranking (hit@k,
  precision@k, MRR), command (exit code), pii_check. `step` scores one chain step.
- Judges are a second stage of the same run and use the same gateway: batches by default,
  regular calls with `--fast`, a deterministic mock judge with `--mock` or `provider: mock`;
  `provider: openai_compat` uses its own API.
- `metrics.py`: accuracy (first scorer), pass rate and mean score per scorer, confusion matrix,
  precision/recall/F1, macro F1, critical and weighted error rates, error and refusal rates,
  p50/p95 latency (measured only), cost total/per item, judge spend, tokens, per-tag accuracy,
  stability for `repeats > 1`. `tcevals run` prints the metrics table.

## Stage 4 — done

- `store.py`: `RunStore` interface + `FileRunStore` (`runs/<suite>/<id>.json`,
  `baselines/<suite>.json`); a run is found by file path, id, unique id prefix, `latest` or
  `baseline`. Each run keeps config, package version, git commit, mode, batch ids, metrics,
  per-example results and gate results.
- `compare.py`: deltas of every metric (lower-is-better metrics coloured the right way),
  broke / fixed / still failing (an example passes only if every repeat passed), examples only
  in one run, warnings for different suites or modes, gate checks incl. `regression.metric`.
- CLI: `baseline set`, `compare [A] [B]` (default baseline → latest; one argument = new run vs
  baseline), `run` checks gates against the suite's baseline. Exit codes 0 / 1 / 2 as in SPEC §10.

## Stage 5 — done

- `report/html.py` + `templates/report.html.j2`: one self-contained file — summary tiles, gates,
  comparison table, pass-rate bars and latency histogram as inline SVG, confusion matrix with
  precision/recall/F1 and critical errors, per-tag table, examples with plain-JS filters
  (all / failed / broke / errors / refusals) and expandable input, context, expected, answer,
  chain steps and judge verdicts; light and dark theme (system or toggle). Demo banner for
  `--mock` runs; batch runs say why latency is not measured.
- `report/markdown.py`: PR comment with a hidden marker, deltas with ✅/🔻, broken examples, gates.
- `tcevals report <run> [--format html|md] [-o file] [--compare run]`; `--report` on `run`
  and `compare`. Tests: structure snapshot, no external resources, escaping of user content.
- Checked by eye in headless Chrome: layout, escaping and the filters work.

## Stage 6 — done (not committed yet: the final commit waits for the owner's "готово")

- `examples/safety-classifier`: 80 synthetic requests (40 safe / 40 unsafe, 18 borderline,
  part in Russian); unsafe ones only at the level of the request category.
- `examples/model-routing`: 74 questions, `target: chain` (Haiku 5.5 classifies, `model_by`
  routes to Haiku 5.5 or Sonnet 5.5); main scorer = answer quality (judge), second = routing.
  The "all on Sonnet" variant is a `--set` away; the routing scorer and its gate are then off.
- `examples/node-project`: a TypeScript bot (`bot.ts`, `eval-entry.ts`, no build step) wired
  in `request` mode and in `answer` mode with `FAKE_LLM=1`.
- `templates/eval-entry.ts`, `templates/eval-entry.py`.
- `.github/workflows/evals.yml`: only by hand or with the `run-evals` label, batches, no fast run,
  PR comment + HTML artifact, skipped for forks without the secret, batch state kept in cache.
- `README.md` + `README.ru.md` (install, 5-minute start, suite format, modes, plugging in a
  project, production data, CI gate, commands, cost); `docs/report.png` — a real screenshot.
- `site/`: `index.html`, `style.css`, `demo/report.html` (mock run, marked as demo data);
  relative paths only.
- `CHANGELOG.md` v0.1.0. `python -m build` + `twine check` pass; a clean install from the wheel
  runs `init → run --mock → report`.

### SPEC §14 — checked in the repository

| Criterion | Status |
|---|---|
| All CLI commands on the three demos without a key (`--mock`, `FAKE_LLM=1`, TypeScript via `command`) | done (tests) |
| Coverage ≥ 85 %, ruff and mypy clean | done: 96.5 %, 169 tests |
| README in two languages with install, quick start, suite format, plugging in, CI gate, screenshot | done |
| Package builds and passes `twine check` | done |
| CHANGELOG with v0.1.0, version only in `__init__.py` | done |

## Decisions made

- **Built on the Linux server, not on Windows.** The owner asked to start the work here.
  Windows compatibility is kept by design (UTF-8, pathlib, no shell) and checked by CI on
  windows-latest after the first push.
- **`anthropic` 2.x uses `httpx2`, not `httpx`**, so `respx` cannot intercept it. SDK traffic in
  tests goes through `httpx2.MockTransport` injected as `http_client`; `respx` stays for our
  own `httpx` calls (http and openai_compat targets).
- **`jsonschema` added** as a dependency for the `json_schema` scorer — a small, standard
  library, not a framework.
- **`checks.py` and `scaffold.py`** were added next to the SPEC §3 modules to keep `cli.py` thin.
- `openai_compat` keeps an optional `temperature`: the ban in SPEC §4 is about Anthropic models.
- **Budget freed by real costs:** after a batch is collected its reservation is replaced by the
  real cost, so cheap answers leave room for the next batch. A run is "interrupted (budget)" only
  when requests really stayed unsent.
- **`--mock` answers per example:** identical prompts of different examples are not merged in
  mock mode (they are merged for real calls — one request, one payment).
- **`--set` keeps text values:** values that are not numbers, lists or `{...}` mappings stay text,
  so prompt templates like `answer: {{ input }}` can be overridden.
- **Mock mode also replaces `http` and `openai_compat` calls**; `command` and `python` still run
  (they are local code and build the requests).
- **Tests are cut off from the network.** A test once reached `api.anthropic.com` with the fake
  key `test-key` (rejected with 401, nothing charged, no real key involved). Since then the test
  fixture blocks sockets and points the SDK at a closed local port; a test asserts the block.
- **Ranking means exclude configuration errors** (an example without a list of relevant ids)
  but count answers that are not a list as misses.
- **A target may answer with any JSON value** (numbers too), not only text, objects and lists.
- **Run ids and order:** ids carry a random part and `created_at` has microseconds — two runs
  in the same second used to get the same id (the second overwrote the first, baseline included)
  and could swap places as "latest". Both found by tests and fixed.
- **`tcevals run` also checks gates** (against the baseline of its suite, if any), so a single
  `run` can gate CI; `compare` does the same for any two runs.
- **Gates are checked inside the run** (not only in the CLI), so library users get them too.
- **A mock target reports no latency** (nothing ran), so the report shows no fake 0 ms chart.
- **Weighted errors are shown per example, not as a percentage** — with a critical weight above
  1 the value can exceed 1.
- **Scorers of a disabled chain step are off for that run**, and gates on them are skipped with
  a reason — otherwise the "all on Sonnet" comparison of model-routing would fail by design.
- **Judge option `use_expected`** (default true): model-routing keeps the route label in
  `expected`, which must not be shown to the judge as a reference answer.
- **The demo bot got stop words and fact keywords** after its own eval showed two wrong facts.
- **GitHub login is unknown**: the install line in both READMEs uses `<owner>` (the page no longer links to GitHub)
  — replace before publishing (and add `Repository` to `[project.urls]`).
- **Commits are authored as "Vyacheslav Proshchenko <noreply@aitelecode.com>"** (no personal
  e-mail on the server); amend before pushing if another address is wanted.
- **Credentials:** the SDK resolves `ANTHROPIC_API_KEY` (or an `ant auth login` profile); a missing
  credential is a configuration error (exit 2) with a hint, raised only when a request must be sent.

## 22.12.2026 — the project is closed (owner's decision)

- Private GitHub repository, access only for invited people; proprietary `LICENSE` (all rights reserved).
- No PyPI: `Private :: Do Not Upload` in classifiers makes PyPI reject any upload.
- READMEs install from the private repository with `git+ssh`; the project page no longer links to
  the code or shows `pip install` (publishing it is up to the owner).

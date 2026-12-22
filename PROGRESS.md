# PROGRESS

Work follows `PROMPT.md` stages against `SPEC.md`. Each stage ends green
(`ruff check`, `ruff format --check`, `mypy --strict src/`, `pytest --cov` ≥ 85%) and a commit.

| # | Stage | Status |
|---|---|---|
| 1 | Skeleton, config, dataset, CLI skeleton | done |
| 2 | Targets, run, batch mode, fast run | done |
| 3 | Scorers and metrics | in progress |
| 4 | Store, compare, gates | todo |
| 5 | Reports | todo |
| 6 | Demos, CI gate, docs, project page | todo |

## Stage 1 — done

- `pyproject.toml` (hatchling, version from `__init__.py`), MIT license, `.gitignore`.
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
- **Credentials:** the SDK resolves `ANTHROPIC_API_KEY` (or an `ant auth login` profile); a missing
  credential is a configuration error (exit 2) with a hint, raised only when a request must be sent.

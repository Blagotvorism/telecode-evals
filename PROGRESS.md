# PROGRESS

Work follows `PROMPT.md` stages against `SPEC.md`. Each stage ends green
(`ruff check`, `ruff format --check`, `mypy --strict src/`, `pytest --cov` ≥ 85%) and a commit.

| # | Stage | Status |
|---|---|---|
| 1 | Skeleton, config, dataset, CLI skeleton | done |
| 2 | Targets, run, batch mode, fast run | in progress |
| 3 | Scorers and metrics | todo |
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

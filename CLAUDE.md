# Telecode Evals — notes for Claude Code

Private (proprietary, invitation-only) Python library and CLI (`tcevals`) for evaluating LLM systems: run a suite of
examples through a system, score the answers, compare runs and block regressions in CI.
The source of truth is `SPEC.md`; progress is tracked in `PROGRESS.md`.
The project is closed: private GitHub repository, no PyPI (the `Private :: Do Not Upload`
classifier makes PyPI refuse an upload), no open-source license.

## Development commands

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy --strict src/
pytest --cov                                       # coverage must stay >= 85%
```

## Architecture rules

- Stack only from SPEC §2: typer, pydantic v2, pyyaml, httpx, tenacity, python-dotenv,
  the official `anthropic` SDK, jinja2 (+ jsonschema for the json_schema scorer). No LangChain.
- **Claude calls go through Message Batches by default** (SPEC §7.3). Regular Messages API
  calls exist only in the fast run (`--fast`, SPEC §7.4), enabled per invocation only — never
  from `suite.yaml`, `--set` or the environment, never in CI. Do not add other paths.
- Never send `temperature`, `top_p`, `top_k` or assistant prefill to Claude: current models and
  API version `2026-10-21` reject them. Depth is controlled with `effort`.
- Targets that talk to Claude only *build* requests (`build_request`); `batch.py` / `direct.py`
  send them. Targets without Claude implement `invoke`.
- Tests never call real APIs. The `anthropic` SDK uses `httpx2`, so SDK traffic is faked with
  `httpx2.MockTransport` (see `tests/fake_anthropic.py`); our own HTTP (`http`, `openai_compat`)
  is faked with `respx`. A test fixture removes API keys from the environment.
- All files are read and written as UTF-8 explicitly; paths via `pathlib`.
- Keys come only from the environment or `.env`; they never reach runs, cache, batch state,
  logs or reports. `.env` and `.tcevals/` are git-ignored.
- Version lives only in `src/telecode_evals/__init__.py`.

## Layout

- `src/telecode_evals/`: `config.py` (suite models), `dataset.py`, `targets/` (build requests or
  answer), `runner.py` (rounds, modes), `batch.py` / `direct.py` (sending), `scoring.py` +
  `scorers/`, `metrics.py`, `store.py`, `compare.py` (gates), `report/` (HTML, Markdown), `cli.py`.
- `examples/` — three demo suites; `templates/` — entry points; `site/` — project page
  (published with `evals-publish` on the server of aitelecode.com).

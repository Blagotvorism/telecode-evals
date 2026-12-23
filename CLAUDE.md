# Telecode Evals — notes for Claude Code

Open-source Python library and CLI (`tcevals`) for evaluating LLM systems: run a suite of
examples through a system, score the answers, compare runs and block regressions in CI.
The source of truth is `SPEC.md`; progress is tracked in `PROGRESS.md`.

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
  from `suite.yaml`, `--set` or the environment. In CI only the manual run of `evals.yml` can use it,
  through the "Skip the queue" checkbox (off by default; owner's decision 23.12.2026); pull requests
  never do. Do not add other paths. The manual run also has a `limit` field (first N examples;
  `1` checks the key for a fraction of a cent — done 23.12.2026, run 51222822497, green).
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

## Repository and releases

- GitHub: https://github.com/aitelecode/telecode-evals (public, MIT). The server pushes with a
  deploy key for this repository only: host alias `github-telecode-evals` in `/root/.ssh/config`,
  remote `origin`. Push only when the owner asks.
- Repository owner: the `aitelecode` organization (moved from a personal account 23.12.2026;
  members are private). Releases: `v0.1.0` (first), `v0.1.1` (Windows fixes), `v0.1.2` (new address), `v0.1.3` (TCEVALS_MOCK/TCEVALS_REPEAT for answer-mode commands, honest mode text). A new release = version in
  `src/telecode_evals/__init__.py` + a CHANGELOG entry + an annotated tag `vX.Y.Z`; never move a
  pushed tag. PyPI: https://pypi.org/project/telecode-evals/ — 0.1.3 uploaded 23.12.2026 (0.1.2 the same day), built from
  the tag with `git archive vX.Y.Z` (never from a dirty tree), `twine upload`; the token is in
  `/root/.pypirc` (600, put there by the owner; text pasted from chat carries zero-width spaces —
  check for non-ASCII before uploading).
- CI (`ci.yml`) runs on Ubuntu and Windows, Python 3.11–3.13. Failed tests show up as annotations
  (`pytest-github-actions-annotate-failures`), readable through the public API without a login:
  `api.github.com/repos/<repo>/check-runs/<job id>/annotations`.
- Windows lessons: the asyncio Proactor loop connects a socket pair over 127.0.0.1, so the test
  network guard allows loopback (except the fake API port 9); programs on Windows print CRLF, so
  the `command` target normalizes output to LF.

## Project page (`site/`)

- Light design (22.12.2026): sticky nav, hero with the real `tcevals compare` output of the demo
  suite run with `--mock`, stats, feature cards with inline SVG icons, three steps, terminal-style
  code blocks, CTA. `favicon.svg` is the logo. No scripts, no external resources, no fonts from
  CDNs; `prefers-reduced-motion` turns animations off.
- `test_site_uses_relative_paths_only` guards it: relative links that exist, outgoing links only to
  `github.com`, in-page anchors must have a matching `id`, no `<script>`.
- Numbers on the page must stay true: 7 target types, 11 scorers, exit codes 0/1/2, −50 % batches.
- Check the look before publishing: headless Chrome screenshots at 1366 px and 390 px
  (`--force-prefers-reduced-motion`). Publish with `evals-publish /root/telecode-evals/site`.
- Tests pass in an isolated network namespace: `unshare -n` + `ip link set lo up`, no API keys.

## Knowledge graph

- graphify graph in `graphify-out/` (server-only, git-ignored with `.graphifyignore`): 1148 nodes,
  3427 edges (23.12.2026) — code layer from AST plus a semantic layer of 140 nodes extracted by hand
  from SPEC, README, CLAUDE, CHANGELOG and PROGRESS (`README.ru.md` is a translation and is skipped).
  Tag `telecode-evals` in the global graph; the weekly cron `/etc/cron.weekly/graphify-update`
  keeps the code layer fresh. After larger doc edits add a delta with
  `/root/infra/bin/graphify-delta-merge.py`.

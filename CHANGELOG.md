# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/),
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.3] — 2026-12-23

### Added

- `evals.yml`: a manual run has a "Skip the queue" box (the fast run: regular API calls, full
  price; off by default) and a `limit` field (first N examples, e.g. `1` to check the key for a
  fraction of a cent). Pull requests always use batches.
- `command` target: every call gets `TCEVALS_REPEAT` (0, 1, …) in its environment, and under
  `--mock` also `TCEVALS_MOCK=1`. An entry point in `answer` mode that calls a model itself can now
  keep repeats apart and fake its answer in mock mode (python targets see `TCEVALS_MOCK` too).
- Run records keep `api_requests` — how many Anthropic requests the run needed.

### Fixed

- `--mock` on a `command` target in `answer` mode ran the entry point unchanged: an entry point
  calling a model itself spent real calls in the "free" mode. It is now told through `TCEVALS_MOCK`.
- A run that made no Anthropic request (the target answered itself) no longer says
  "batch (Message Batches API, half price)" in the summary and reports.

### Changed

- `.pypirc` is git-ignored.

## [0.1.2] — 2026-12-23

### Changed

- The repository moved to the `aitelecode` organization:
  https://github.com/aitelecode/telecode-evals. Package metadata and the project page link there.

## [0.1.1] — 2026-12-22

### Fixed

- `command` target: output of programs that end lines with CRLF (Windows) no longer keeps a
  trailing `\r`, so answers compare equal to the expected text.
- The test suite passes on Windows: the network guard lets through the loopback socket pair that
  the Windows asyncio event loop opens for itself; every other address stays blocked.

### Changed

- CI shows failed tests as annotations on the run page.
- Package metadata links the GitHub repository and its issue tracker.

## [0.1.0] — 2026-12-22

First release.

### Added

- Suites in YAML, examples in JSONL with line-numbered validation and personal-data warnings.
- Targets: `anthropic`, `chain` (several steps, routing with `model_by`), `command` (`request` and
  `answer` modes, multi-step entry points, no shell), `python`, `http`, `openai_compat`, `mock`.
- Message Batches as the default way to call Claude: chunking, budget reserved before every
  batch, state saved right after sending, collection by the next run, one retry of failed or
  expired requests, `tcevals batches` and `tcevals batches cancel`.
- Fast run (`--fast`): the same requests as regular API calls at the full price, enabled only per
  command. Mock mode (`--mock`) for runs without a key.
- Scorers: exact, contains, regex, json_schema, numeric, classification, judge, grounded,
  ranking, command, pii_check; `step` to score one step of a chain.
- Metrics: accuracy, pass rate per scorer, confusion matrix, precision/recall/F1, critical and
  weighted error rates, refusals, latency p50/p95, cost, judge spend, tokens, tags, stability.
- Run store, baseline, comparison of any two runs, gates with exit codes 0 / 1 / 2.
- Self-contained HTML report and Markdown summary for pull requests.
- Price table for Claude 4.5, 4.6 and 5.5 models with the batch discount.
- Demo suites: safety-classifier, model-routing, node-project (TypeScript); entry-point
  templates for TypeScript and Python; CI workflow and an example evaluation gate.

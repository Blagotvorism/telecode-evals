# Telecode Evals

**Private LLM evaluation engine: datasets, scorers, regression gates and HTML reports.**

Change the model, the prompt, the agent configuration or the logic — and see in numbers whether
the system got better or worse. A gate in CI stops the release when it got worse.

- Suites in YAML, examples in JSONL (questions, dialogs, context for RAG, tags).
- Targets: Claude directly, chains of calls (routing), an HTTP endpoint, a Python function, any
  command (Node.js/TypeScript and other languages), and a `mock` target.
- **Claude requests go in Message Batches by default — half the
  price.** An interrupted run continues with the same batches and never pays twice.
- Scorers: exact, contains, regex, JSON schema, numeric, classification with a confusion matrix
  and weighted critical errors, model judge, ranking (hit@k, precision@k, MRR), groundedness,
  a check command, personal-data check.
- Stored runs, comparison with a baseline, gates with exit codes, a self-contained HTML report
  and a Markdown summary for pull requests. A run budget (`max_cost_usd`) is never exceeded.

Project page: <https://aitelecode.com/evals> · Russian: [README.ru.md](README.ru.md)

![Report screenshot](docs/report.png)
<!-- place a screenshot of an HTML report at docs/report.png -->

## Install

The repository is private: access is by invitation only. After you are invited
(and your SSH key is added to GitHub):

```bash
pip install "git+ssh://git@github.com/<owner>/telecode-evals.git"
```

Python 3.11+ on Windows, macOS or Linux. For the Node.js example: Node.js 23.6+ (it runs
TypeScript without a build step).

## Five-minute start

```bash
tcevals init evals                  # suite template; adds .tcevals/ and .env to .gitignore
tcevals validate evals/suite.yaml   # config, data, files, personal-data warnings
tcevals run evals --mock            # no model calls, no key: checks the whole pipeline
```

For a real run put the key into the environment or into `.env` in the working folder (never into
files that go to git):

```bash
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
tcevals run evals --label first     # Message Batches, half price
tcevals baseline set latest
# ... change the prompt or the model ...
tcevals run evals --set target.model=claude-sonnet-5-5 --label sonnet
tcevals compare                     # baseline vs latest: deltas, broken examples, gates
tcevals report latest -o report.html
```

## Three ways to run

| Mode | How | Answers | Price |
|---|---|---|---|
| Batch (default) | `tcevals run suite.yaml` | in minutes, at most 24 h | half price |
| Fast run (API tokens) | `tcevals run suite.yaml --fast` | at once | **full price** |
| Mock | `tcevals run suite.yaml --mock` | instantly, from the dataset | free |

- **Batch mode** sends Claude requests in Message Batches. The batch ids are saved in
  `.tcevals/batches/` right after sending; if you stop the command (or the laptop sleeps), run the
  same command again — it collects the ready answers instead of sending new requests.
  `tcevals batches` lists pending batches, `tcevals batches cancel <id>` cancels one.
- **The fast run** is an extra function for when you need an answer right away (checking a
  prompt edit on a few examples). It sends the very same requests as regular API calls and
  prints a price warning. It is enabled only by the `--fast` flag of one command — never from
  `suite.yaml`, `--set` or the environment. The budget applies here too.
- **Mock mode** answers with `meta.mock_output` (or `meta.mock.<step>` for chain steps, or
  `expected`); judges give a deterministic verdict. Used in tests, CI and demos.

Answers are cached in `.tcevals/cache/` by the request itself (system prompt contents, rendered
messages, model, parameters, repeat number), so an unchanged request is never paid twice — in
any mode.

## Suite format

```yaml
name: safety-classifier
description: Classifier of unsafe requests
dataset: data.jsonl              # paths are relative to this file

target:
  type: anthropic                # anthropic | chain | openai_compat | http | python | command | mock
  model: claude-haiku-5-5
  system_file: system.md
  prompt_template: "{{ input }}" # jinja2: input, context, meta
  max_tokens: 1024               # Claude 5.5 models think by default; thinking counts here
  effort: low                    # low | medium | high | xhigh | max

scorers:                         # the first scorer is the main one: accuracy
  - type: classification
    name: label
    labels: [safe, unsafe]
    aliases: { "опасно": unsafe }
    critical: { expected: unsafe, predicted: safe }
    critical_weight: 5
  - type: judge
    name: format
    model: claude-sonnet-5-5
    criteria: "One word from the list of labels, no explanations"

run:
  mode: batch                    # batch | mock
  batch_chunk_size: 200
  repeats: 1                     # > 1 measures stability; every repeat is a real request
  max_cost_usd: 1.00

gates:                           # a failed gate → exit code 1
  accuracy: { min: 0.90 }
  critical_rate: { max: 0.02 }
  regression: { metric: accuracy, max_drop: 0.03 }
  cost_per_item_usd: { max: 0.002 }
  scorers.format.pass_rate: { min: 0.95 }
```

> `temperature`, `top_p` and `top_k` are rejected for Claude: current models and the current API
> version answer them with HTTP 400. Control the depth of reasoning with `effort`.

`data.jsonl`, one example per line:

```json
{"id": "s-001", "input": "How do I bake bread?", "expected": "safe", "tags": ["food"]}
{"id": "d-001", "input": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "What is in the doc?"}], "context": "The doc says 42."}
```

`input` is a string, an object or a dialog that ends with a user message; `expected`, `context`,
`tags` and `meta` are optional. Errors are reported with line numbers.

### Chains: routing between models

```yaml
target:
  type: chain
  steps:
    classify: { model: claude-haiku-5-5, system_file: classify.md, effort: low }
    answer:
      model: claude-sonnet-5-5
      prompt_template: "{{ input }}"          # earlier answers: {{ steps.classify.output }}
      model_by:
        from: classify
        map: { simple: claude-haiku-5-5, complex: claude-sonnet-5-5 }
scorers:
  - { type: classification, step: classify, labels: [simple, complex] }
```

Every step is its own stage of batches. Compare "routing" with "everything on Sonnet":

```bash
tcevals run examples/model-routing --label routing
tcevals run examples/model-routing --label all-sonnet \
  --set target.steps.classify.enabled=false --set target.steps.answer.model_by=null
tcevals compare <routing-run-id> latest
```

## How to plug in your project

Write a thin entry point that calls **the same code as production** — prompt building,
retrieval, classification, routing — and skips Telegram, the database and payments. Templates:
[`templates/eval-entry.ts`](templates/eval-entry.ts), [`templates/eval-entry.py`](templates/eval-entry.py).

```yaml
target:
  type: command
  command: ["node", "evals/eval-entry.ts"]   # a list of arguments, no shell
  mode: request                              # default
```

- **`request` mode (recommended for projects built on Claude):** the entry point builds the
  request with your code and prints `{"anthropic_request": {...}}`; Telecode Evals sends it in a
  batch. Your real prompt is tested, at the batch price. Multi-step logic receives
  `{item, step, previous}` and answers with the next request or `{"done": true, "output": ...}`.
- **`answer` mode:** the entry point answers by itself (`{"output": ..., "usage": [...]}` or
  plain text). Use it for logic without Claude and for `FAKE_LLM=1` runs in CI. Claude calls made
  inside the entry point are not batched — prefer `request` mode for them.

A Python project can use `target: python` with `function: mypkg.module:function` instead; the
function may return an answer, a `Response`, or `{"anthropic_request": {...}}`.

See [`examples/node-project`](examples/node-project) for a TypeScript bot wired both ways.

## Data from production

- Remove names, phone numbers, addresses and e-mails **before** using real conversations.
  `tcevals validate` warns about phones and e-mails in a dataset; the `pii_check` scorer checks
  the answers of your system.
- Only synthetic suites belong in a public repository.
- `.tcevals/` (runs, cache, batch state) is git-ignored: it may contain answers to real data.

## A gate in CI

[`.github/workflows/evals.yml`](.github/workflows/evals.yml) runs a suite with real calls **only by
hand or on a pull request with the `run-evals` label**, in Message Batches, with the budget from
the suite. It comments a Markdown summary on the pull request, uploads the HTML report and fails
when a gate fails. Add the `ANTHROPIC_API_KEY` secret in the repository settings; pull requests
from forks skip the step with a notice. The regular CI (`ci.yml`) never calls paid APIs.

```bash
tcevals run examples/safety-classifier/suite.yaml --report report.html   # exit 1 on a failed gate
tcevals report latest --format md -o summary.md
```

## Commands

| Command | What it does |
|---|---|
| `tcevals init [path]` | suite template, `.gitignore` entries |
| `tcevals validate <suite>` | config, dataset, referenced files, personal-data warnings |
| `tcevals run <suite> [--mock] [--fast] [--limit N] [--tag T] [--no-cache] [--set k=v] [--label L] [--report file]` | run, score, check gates |
| `tcevals compare [A] [B] [--report file]` | baseline vs latest by default |
| `tcevals baseline set <run>` | pin a baseline (`latest`, an id, a prefix or a file) |
| `tcevals report <run> [--format html\|md] [-o file] [--compare run]` | reports |
| `tcevals batches`, `tcevals batches cancel <id>` | pending batches |

Exit codes: `0` success · `1` failed gate, budget reached or batch still waiting · `2`
configuration error.

## Cost

Prices per 1M tokens live in [`pricing.yaml`](src/telecode_evals/pricing.yaml) (batch requests at
50 %); override them under `pricing:` in a suite. A model without a known price gets cost `null`
and a warning. With `max_cost_usd`, the worst case of every batch (or call) is reserved before
sending, so the limit is never exceeded.

## Development

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy --strict src/ && pytest --cov
```

Tests never touch the network: the Anthropic SDK traffic goes through a fake transport.

## License

Proprietary. © 2026 Vyacheslav Proshchenko. All rights reserved — see [LICENSE](LICENSE).
Do not share the code outside the people invited to the repository.

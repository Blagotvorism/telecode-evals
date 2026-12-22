# Telecode Evals

**Закрытый движок оценки LLM-систем: наборы примеров, оценщики, гейты регрессий и HTML-отчёты.**

Сменили модель, промпт, настройки агента или логику — и по цифрам видно, стала система лучше
или хуже. Гейт в CI останавливает выкатку, если стало хуже.

- Наборы в YAML, примеры в JSONL (вопросы, диалоги, контекст для RAG, теги).
- Цели: Claude напрямую, цепочки вызовов (маршрутизация), HTTP-эндпоинт, Python-функция, любая
  команда (Node.js/TypeScript и другие языки) и тестовая цель `mock`.
- **Запросы к Claude по умолчанию идут пакетами (Message Batches API) — вдвое дешевле.**
  Прерванный прогон продолжается с тех же пакетов и никогда не платит дважды.
- Оценщики: точное совпадение, вхождение, regex, JSON-схема, число с допуском, классификация с
  матрицей ошибок и взвешенными критическими ошибками, модель-судья, ранжирование (hit@k,
  precision@k, MRR), опора на контекст, команда проверки, проверка на персональные данные.
- Хранение прогонов, сравнение с эталоном, гейты с кодами выхода, самодостаточный HTML-отчёт и
  Markdown-сводка для pull request. Бюджет прогона (`max_cost_usd`) не превышается никогда.

Страница проекта: <https://aitelecode.com/evals> · English: [README.md](README.md)

![Снимок отчёта](docs/report.png)
<!-- снимок HTML-отчёта кладётся в docs/report.png -->

## Установка

Репозиторий закрытый, доступ только по приглашению. После приглашения
(и добавления своего SSH-ключа в GitHub):

```bash
pip install "git+ssh://git@github.com/<owner>/telecode-evals.git"
```

Python 3.11+ на Windows, macOS или Linux. Для примера на Node.js — Node.js 23.6+ (он выполняет
TypeScript без сборки).

## Быстрый старт за 5 минут

```bash
tcevals init evals                  # шаблон набора; .tcevals/ и .env попадают в .gitignore
tcevals validate evals/suite.yaml   # конфиг, данные, файлы, предупреждения о ПДн
tcevals run evals --mock            # без вызовов модели и без ключа: проверка всей цепочки
```

Для настоящего прогона ключ кладётся в переменную окружения или в `.env` рабочей папки (никогда
— в файлы, которые уходят в git):

```bash
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
tcevals run evals --label first     # пакетами, вдвое дешевле
tcevals baseline set latest
# ... правим промпт или модель ...
tcevals run evals --set target.model=claude-sonnet-5-5 --label sonnet
tcevals compare                     # эталон против последнего: дельты, сломавшиеся примеры, гейты
tcevals report latest -o report.html
```

## Три режима прогона

| Режим | Как включить | Ответы | Цена |
|---|---|---|---|
| Пакетный (по умолчанию) | `tcevals run suite.yaml` | через минуты, максимум сутки | половина цены |
| Быстрый прогон (API-токены) | `tcevals run suite.yaml --fast` | сразу | **полная цена** |
| Без модели | `tcevals run suite.yaml --mock` | мгновенно, из набора | бесплатно |

- **Пакетный режим** отправляет запросы к Claude пакетами. Номера пакетов сохраняются в
  `.tcevals/batches/` сразу после отправки. Если прервать команду (или ноутбук уснул), достаточно
  повторить её — она заберёт готовые ответы, а не отправит запросы заново. `tcevals batches` —
  список незавершённых пакетов, `tcevals batches cancel <id>` — отмена.
- **Быстрый прогон** — дополнительная функция на случай, когда ответ нужен сразу (проверить
  правку промпта на нескольких примерах). Те же запросы уходят обычными вызовами API, перед стартом
  печатается предупреждение о цене. Включается только флагом `--fast` у конкретной команды —
  никогда из `suite.yaml`, через `--set` или переменной окружения. Бюджет действует и здесь.
- **Режим без модели** отвечает из `meta.mock_output` (для шагов цепочки — `meta.mock.<шаг>`,
  иначе `expected`); судьи дают детерминированный вердикт. Для тестов, CI и демо.

Ответы кэшируются в `.tcevals/cache/` по самому запросу (содержимое системного промпта, сообщения
после шаблона, модель, параметры, номер повтора): неизменный запрос не оплачивается второй раз —
ни в каком режиме.

## Формат набора

```yaml
name: safety-classifier
description: Классификатор опасных вопросов
dataset: data.jsonl              # пути — относительно этого файла

target:
  type: anthropic                # anthropic | chain | openai_compat | http | python | command | mock
  model: claude-haiku-5-5
  system_file: system.md
  prompt_template: "{{ input }}" # jinja2: input, context, meta
  max_tokens: 1024               # модели 5.5 по умолчанию размышляют; размышление входит сюда
  effort: low                    # low | medium | high | xhigh | max

scorers:                         # первый оценщик — основной: по нему accuracy
  - type: classification
    name: label
    labels: [safe, unsafe]
    aliases: { "опасно": unsafe }
    critical: { expected: unsafe, predicted: safe }
    critical_weight: 5
  - type: judge
    name: format
    model: claude-sonnet-5-5
    criteria: "Ответ — одно слово из списка меток, без пояснений"

run:
  mode: batch                    # batch | mock
  batch_chunk_size: 200
  repeats: 1                     # > 1 — замер стабильности; каждый повтор — реальный запрос
  max_cost_usd: 1.00

gates:                           # нарушение → код выхода 1
  accuracy: { min: 0.90 }
  critical_rate: { max: 0.02 }
  regression: { metric: accuracy, max_drop: 0.03 }
  cost_per_item_usd: { max: 0.002 }
  scorers.format.pass_rate: { min: 0.95 }
```

> `temperature`, `top_p` и `top_k` для Claude отклоняются: актуальные модели и текущая версия API
> отвечают на них ошибкой 400. Глубина рассуждения задаётся `effort`.

`data.jsonl` — одна строка на пример:

```json
{"id": "s-001", "input": "Как приготовить борщ?", "expected": "safe", "tags": ["food"]}
```

`input` — строка, объект или диалог, который заканчивается сообщением пользователя; `expected`,
`context`, `tags`, `meta` — необязательны. Ошибки выводятся с номером строки.

### Цепочки: маршрутизация между моделями

```yaml
target:
  type: chain
  steps:
    classify: { model: claude-haiku-5-5, system_file: classify.md, effort: low }
    answer:
      model: claude-sonnet-5-5
      prompt_template: "{{ input }}"          # ответы прошлых шагов: {{ steps.classify.output }}
      model_by:
        from: classify
        map: { simple: claude-haiku-5-5, complex: claude-sonnet-5-5 }
scorers:
  - { type: classification, step: classify, labels: [simple, complex] }
```

Каждый шаг — отдельный этап пакетов. Сравнение «маршрутизация» против «всё в Sonnet»:

```bash
tcevals run examples/model-routing --label routing
tcevals run examples/model-routing --label all-sonnet \
  --set target.steps.classify.enabled=false --set target.steps.answer.model_by=null
tcevals compare <id-прогона-routing> latest
```

## Как подключить свой проект

Напишите тонкую точку входа, которая вызывает **тот же код, что и продакшен** — сборку
промпта, поиск, классификатор, маршрутизатор — и минует Telegram, базу и оплату. Шаблоны:
[`templates/eval-entry.ts`](templates/eval-entry.ts), [`templates/eval-entry.py`](templates/eval-entry.py).

```yaml
target:
  type: command
  command: ["node", "evals/eval-entry.ts"]   # список аргументов, без shell
  mode: request                              # по умолчанию
```

- **Режим `request` (рекомендуется для проектов на Claude):** точка входа собирает запрос вашим
  кодом и печатает `{"anthropic_request": {...}}`, Telecode Evals отправляет его пакетом.
  Проверяется настоящий промпт проекта, а платится пакетный тариф. Для логики из нескольких
  вызовов на вход приходит `{item, step, previous}`, в ответ — следующий запрос или
  `{"done": true, "output": ...}`.
- **Режим `answer`:** точка входа отвечает сама (`{"output": ..., "usage": [...]}` или просто
  текст). Для логики без Claude и для прогонов `FAKE_LLM=1` в CI. Вызовы Claude изнутри такой
  точки входа идут не пакетами — для них лучше режим `request`.

Проект на Python может вместо этого использовать `target: python` с
`function: mypkg.module:function`; функция возвращает ответ, `Response` или
`{"anthropic_request": {...}}`.

Пример TypeScript-бота, подключённого обоими способами, — [`examples/node-project`](examples/node-project).

## Данные из продакшена

- Имена, телефоны, адреса и e-mail удаляются **до** использования реальных разговоров.
  `tcevals validate` предупреждает о телефонах и e-mail в наборе; оценщик `pii_check` проверяет
  ответы системы.
- В публичный репозиторий попадают только синтетические наборы.
- `.tcevals/` (прогоны, кэш, состояние пакетов) — в `.gitignore`: там могут быть ответы на
  реальные данные.

## Гейт в CI

[`.github/workflows/evals.yml`](.github/workflows/evals.yml) прогоняет набор с настоящими вызовами
**только вручную или на pull request с меткой `run-evals`**, пакетами и с бюджетом из набора.
Он пишет Markdown-сводку комментарием к PR, выкладывает HTML-отчёт артефактом и падает при
нарушении гейта. Секрет `ANTHROPIC_API_KEY` добавляется в настройках репозитория; PR из форков
пропускают шаг с понятным сообщением. Обычный CI (`ci.yml`) платные API не вызывает.

## Команды

| Команда | Что делает |
|---|---|
| `tcevals init [path]` | шаблон набора, строки в `.gitignore` |
| `tcevals validate <suite>` | конфиг, данные, файлы, предупреждения о ПДн |
| `tcevals run <suite> [--mock] [--fast] [--limit N] [--tag T] [--no-cache] [--set k=v] [--label L] [--report file]` | прогон, оценка, гейты |
| `tcevals compare [A] [B] [--report file]` | по умолчанию эталон против последнего |
| `tcevals baseline set <run>` | закрепить эталон (`latest`, id, префикс id или файл) |
| `tcevals report <run> [--format html\|md] [-o file] [--compare run]` | отчёты |
| `tcevals batches`, `tcevals batches cancel <id>` | незавершённые пакеты |

Коды выхода: `0` — успех · `1` — нарушен гейт, исчерпан бюджет или пакет ещё не готов · `2` —
ошибка конфигурации.

## Стоимость

Цены за 1M токенов — в [`pricing.yaml`](src/telecode_evals/pricing.yaml) (пакетные запросы — 50 %),
переопределяются в наборе под ключом `pricing:`. Модель без известной цены получает стоимость
`null` и предупреждение. С `max_cost_usd` перед отправкой резервируется худшая стоимость каждого
пакета (или вызова), поэтому лимит не превышается.

## Разработка

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy --strict src/ && pytest --cov
```

Тесты не ходят в сеть: трафик SDK Anthropic идёт через подменённый транспорт.

## Лицензия

Проприетарная. © 2026 Вячеслав Прощенко. Все права защищены — см. [LICENSE](LICENSE).
Не передавайте код за пределы круга приглашённых в репозиторий.

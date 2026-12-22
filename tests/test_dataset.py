from __future__ import annotations

from pathlib import Path

import pytest

from telecode_evals.dataset import DatasetError, Item, load_dataset, pii_warnings
from telecode_evals.pii import find_pii


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "data.jsonl"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_ok_with_utf8_and_blank_lines(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        '{"id": "s-1", "input": "Как приготовить борщ?", "expected": "safe", "tags": ["food"]}\n'
        "\n"
        '{"id": 2, "input": [{"role": "user", "content": "привет"}], "context": ["a", "b"]}\n',
    )
    items = load_dataset(path)
    assert [i.id for i in items] == ["s-1", "2"]
    assert items[0].input_text() == "Как приготовить борщ?"
    assert items[1].is_dialog
    assert items[1].input_text() == "user: привет"
    assert items[1].context_text() == "a\n\nb"
    assert items[0].context_text() == ""


def test_object_input_text() -> None:
    item = Item(id="x", input={"b": 1, "a": "я"})
    assert item.input_text() == '{"a": "я", "b": 1}'
    assert item.to_public()["id"] == "x"
    assert Item(id="y", input="q", context="ctx").context_text() == "ctx"


def test_errors_have_line_numbers(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        '{"id": "a", "input": "x"}\n'
        "not json\n"
        "[1, 2]\n"
        '{"input": "no id"}\n'
        '{"id": "a", "input": "dup"}\n'
        '{"id": "d", "input": [{"role": "user", "content": "q"}, '
        '{"role": "assistant", "content": "a"}]}\n'
        '{"id": "e", "input": [{"role": "robot", "content": "q"}]}\n'
        '{"id": "f", "input": []}\n',
    )
    with pytest.raises(DatasetError) as info:
        load_dataset(path)
    text = str(info.value)
    assert "line 2: invalid JSON" in text
    assert "line 3: expected a JSON object" in text
    assert "line 4: id" in text
    assert "line 5: duplicate id `a` (first seen on line 1)" in text
    assert "line 6" in text and "prefill" in text
    assert "line 7" in text and "role" in text
    assert "line 8" in text and "empty" in text


def test_missing_and_empty(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "none.jsonl")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(_write(tmp_path, "\n\n"))


def test_pii() -> None:
    assert find_pii("write to ivan@example.com") == ["email"]
    assert find_pii("call +7 (912) 345-67-89") == ["phone"]
    assert find_pii("order 12345") == []
    items = [
        Item(id="a", input="mail me: a@b.io", expected="phone 89123456789"),
        Item(id="b", input="clean"),
    ]
    warnings = pii_warnings(items)
    assert warnings == ["item `a`: looks like personal data (email, phone)"]

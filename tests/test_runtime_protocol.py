"""Kiểm tra protocol.py và files.py: phiên bản, đọc / ghi file của một lần chạy."""

from __future__ import annotations

import json

import pytest
from finetune_runtime.files import RunFiles, read_jsonl, write_json
from finetune_runtime.protocol import check_protocol


def test_check_protocol_accepts_current_version() -> None:
    check_protocol({"protocol": 2}, "job.json")


def test_check_protocol_accepts_missing_key() -> None:
    check_protocol({}, "job.json")


@pytest.mark.parametrize("version", [3, "2"])
def test_check_protocol_rejects(version: object) -> None:
    with pytest.raises(ValueError, match=f"protocol {version!r}"):
        check_protocol({"protocol": version}, "job.json")


def test_read_jsonl_skips_blank_lines(tmp_path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text('{"a": 1}\n\n   \n{"a": 2}\n', "utf-8")
    assert read_jsonl(path) == [{"a": 1}, {"a": 2}]


def test_write_json_utf8_and_no_tmp(tmp_path) -> None:
    path = tmp_path / "x.json"
    write_json(path, {"msg": "Đã xong"})
    assert "Đã xong" in path.read_text("utf-8")
    assert json.loads(path.read_text("utf-8")) == {"msg": "Đã xong"}
    assert list(tmp_path.glob("*.tmp")) == []


def test_status_merges_keys_and_keeps_started_at(tmp_path) -> None:
    files = RunFiles(tmp_path)
    started = files.status_data["started_at"]
    files.status("training", step=1, total=5)
    files.status("done", message="ok")
    data = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert data["state"] == "done"
    assert data["step"] == 1
    assert data["total"] == 5
    assert data["message"] == "ok"
    assert data["started_at"] == started
    assert "updated_at" in data


def test_metric_appends_rows_with_kind_and_time(tmp_path) -> None:
    files = RunFiles(tmp_path)
    files.metric("train", step=1, loss=0.5)
    files.metric("eval", step=1)
    rows = read_jsonl(tmp_path / "metrics.jsonl")
    assert [r["kind"] for r in rows] == ["train", "eval"]
    assert rows[0]["loss"] == 0.5
    assert all("time" in r for r in rows)

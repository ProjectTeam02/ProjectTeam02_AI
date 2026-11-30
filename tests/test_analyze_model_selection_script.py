"""scripts/analyze_model_selection.py must not erase committed reports."""

from __future__ import annotations

import json

from scripts import analyze_model_selection as script


def _args(tmp_path, *extra):
    missing = tmp_path / "missing"
    return [
        "--dataset", str(missing / "dataset.jsonl"),
        "--comparison", str(missing / "comparison.jsonl"),
        "--quality", str(missing / "quality.jsonl"),
        "--human-review", str(missing / "human.jsonl"),
        "--context", str(missing / "context.jsonl"),
        "--json-output", str(tmp_path / "record.json"),
        "--report", str(tmp_path / "report.md"),
        *extra,
    ]


def test_all_inputs_missing_refuses_to_overwrite_existing_reports(tmp_path, capsys):
    (tmp_path / "record.json").write_text('{"keep": true}\n', encoding="utf-8")
    (tmp_path / "report.md").write_text("committed report\n", encoding="utf-8")

    assert script.main(_args(tmp_path)) == 2

    assert (tmp_path / "record.json").read_text(encoding="utf-8") == '{"keep": true}\n'
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == "committed report\n"
    assert "reports were not written" in capsys.readouterr().err


def test_report_only_prints_and_writes_nothing(tmp_path, capsys):
    assert script.main(_args(tmp_path, "--report-only")) == 0
    assert not (tmp_path / "record.json").exists()
    assert not (tmp_path / "report.md").exists()
    out = capsys.readouterr().out
    assert json.loads(out)["decisionStatus"] == "NOT_READY"


def test_partial_inputs_write_reports_and_warn_about_missing_ones(tmp_path, capsys):
    comparison = tmp_path / "comparison.jsonl"
    comparison.write_text("", encoding="utf-8")  # present (empty run is valid)
    args = _args(tmp_path)
    args[args.index("--comparison") + 1] = str(comparison)

    assert script.main(args) == 0

    assert (tmp_path / "record.json").is_file()
    assert (tmp_path / "report.md").is_file()
    err = capsys.readouterr().err
    assert "--context not found" in err
    assert "--comparison not found" not in err

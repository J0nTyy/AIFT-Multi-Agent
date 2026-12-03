"""Bound hostile or unexpectedly large CSV inputs before AI preparation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.analyzer.core import ForensicAnalyzer
from app.analyzer.data_prep import prepare_artifact_data


def _prepare(csv_path, **overrides):
    options = {
        "artifact_key": "custom",
        "investigation_context": "Review the evidence",
        "csv_path": csv_path,
        "artifact_metadata": {"name": "Custom artifact"},
        "artifact_prompt_template": "{{data_csv}}",
        "artifact_prompt_template_small_context": "{{data_csv}}",
        "artifact_instruction_prompts": {},
        "artifact_ai_column_projections": {},
        "artifact_deduplication_enabled": False,
        "ai_max_tokens": 32768,
        "shortened_prompt_cutoff_tokens": 64000,
        "case_dir": csv_path.parent / "case",
    }
    options.update(overrides)
    return prepare_artifact_data(**options)


def test_oversized_csv_is_rejected_without_opening_it(tmp_path):
    source = tmp_path / "source.csv"
    original = b"value\n" + b"x\n" * 20
    source.write_bytes(original)
    with patch.object(Path, "open", side_effect=AssertionError("CSV opened")):
        with pytest.raises(ValueError, match=r"analysis\.max_artifact_csv_bytes \(16\)"):
            _prepare(source, max_artifact_csv_bytes=16)
    assert source.read_bytes() == original
    assert not (tmp_path / "case").exists()


def test_extra_rows_fail_before_filtering_or_writing_analysis_input(tmp_path):
    source = tmp_path / "source.csv"
    original = b"timestamp,value\n2020-01-01,a\n2020-01-02,b\n2020-01-03,c\n"
    source.write_bytes(original)
    with pytest.raises(ValueError, match=r"analysis\.max_artifact_csv_rows \(2\)"):
        _prepare(source, max_artifact_csv_rows=2, date_range=("2026-01-01", "2026-01-02"))
    assert source.read_bytes() == original
    assert not (tmp_path / "case").exists()


def test_exact_byte_and_row_limits_preserve_bom_unicode_and_multiline_rows(tmp_path):
    source = tmp_path / "source.csv"
    original = '\ufeffvalue\r\n"caf\u00e9\r\nline two"\r\n"another"\r\n'.encode("utf-8")
    source.write_bytes(original)
    result = _prepare(source, max_artifact_csv_bytes=len(original), max_artifact_csv_rows=2)
    assert result.metadata["source_record_count"] == 2
    assert result.metadata["analysis_record_count"] == 2
    assert "caf\u00e9" in result.prompt_text
    assert "line two" in result.prompt_text
    assert "another" in result.prompt_text
    assert source.read_bytes() == original


def test_file_growth_after_size_check_cannot_bypass_byte_limit(tmp_path):
    source = tmp_path / "source.csv"
    original = b"value\n" + b"x\n" * 40
    source.write_bytes(original)
    real_stat = Path.stat

    def small_snapshot(path, *args, **kwargs):
        if path == source:
            return SimpleNamespace(st_size=6)
        return real_stat(path, *args, **kwargs)

    # The observed metadata may predate a file append/replacement. Actual
    # bytes read, not the initial metadata, must still enforce the ceiling.
    with patch.object(Path, "stat", small_snapshot):
        with pytest.raises(ValueError, match="analysis.max_artifact_csv_bytes"):
            _prepare(source, max_artifact_csv_bytes=32)
    assert source.read_bytes() == original
    assert not (tmp_path / "case").exists()


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "20", None])
@pytest.mark.parametrize("setting", ["max_artifact_csv_bytes", "max_artifact_csv_rows"])
def test_invalid_or_unlimited_safety_limits_are_rejected(tmp_path, setting, value):
    source = tmp_path / "source.csv"
    source.write_text("value\nx\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"analysis\.{setting} must be a positive integer"):
        _prepare(source, **{setting: value})


@pytest.mark.parametrize(
    "setting, limit",
    [("max_artifact_csv_bytes", 5), ("max_artifact_csv_rows", 1)],
)
def test_analyzer_forwards_configured_input_limits(tmp_path, setting, limit):
    source = tmp_path / "source.csv"
    source.write_text("value\na\nb\n", encoding="utf-8")
    analyzer = ForensicAnalyzer(
        artifact_csv_paths={"custom": source},
        case_dir=tmp_path / "case",
        config={"analysis": {setting: limit}},
    )
    with pytest.raises(ValueError, match=rf"analysis\.{setting}"):
        analyzer._prepare_artifact_data("custom", "Review the evidence")

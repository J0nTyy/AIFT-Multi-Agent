"""Tests for multi-image analysis orchestration.

Validates the three-phase multi-image analysis pipeline:
single-image cases (Phase 3 skipped), multi-image cases
(full cross-image correlation), progress callback invocation,
and prompt construction.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from app.analyzer.core import ForensicAnalyzer
from app.analyzer.multi_image import (
    _build_image_metadata_table,
    _build_per_image_summaries_text,
    _register_image_csv_paths,
    _wrap_image_progress_callback,
    build_cross_image_prompt,
    run_multi_image_analysis,
)


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

from conftest import FakeAuditLogger, FakeProvider, load_reference_schema


def _load_analysis_schema() -> dict[str, Any]:
    """Load the analysis_results reference schema.

    Returns:
        Parsed JSON schema as a dictionary.

    Raises:
        Skipped: Via ``pytest.skip`` when the schema file is not present
            locally (reference schemas are not part of the public
            repository, so fresh clones and CI checkouts skip).
    """
    return load_reference_schema("analysis-results.schema.json")


def _write_artifact_csv(parsed_dir: Path, artifact_key: str, rows: list[dict[str, str]]) -> Path:
    """Write a small artifact CSV for testing."""
    csv_path = parsed_dir / f"{artifact_key}.csv"
    if not rows:
        rows = [{"ts": "2025-01-01T00:00:00Z", "event": "test-event"}]
    columns = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return csv_path


def _make_image(
    tmpdir: Path,
    image_id: str,
    label: str,
    artifact_keys: list[str],
    metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Create an image descriptor with a parsed directory containing CSVs."""
    parsed_dir = tmpdir / "images" / image_id / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    for key in artifact_keys:
        _write_artifact_csv(parsed_dir, key, [
            {"ts": "2025-01-15T10:00:00Z", "event": f"{key}-event-on-{image_id}"},
        ])
    return {
        "image_id": image_id,
        "label": label,
        "metadata": metadata or {"hostname": label, "os_version": "Windows 10", "domain": "CORP"},
        "artifact_keys": artifact_keys,
        "parsed_dir": str(parsed_dir),
    }


def _build_analyzer(tmpdir: Path, responses: list[str] | None = None) -> ForensicAnalyzer:
    """Build a ForensicAnalyzer with a fake AI provider."""
    config = {
        "ai": {"provider": "local", "local": {"base_url": "http://localhost/v1", "model": "test", "api_key": "x"}},
        "analysis": {"ai_max_tokens": 128000},
    }
    audit = FakeAuditLogger()
    analyzer = ForensicAnalyzer(
        case_dir=str(tmpdir),
        config=config,
        audit_logger=audit,
        prompts_dir=str(Path(__file__).resolve().parents[1] / "prompts"),
    )
    provider = FakeProvider(responses=responses or ["artifact-analysis-result", "per-image-summary", "cross-image-correlation"])
    analyzer.ai_provider = provider
    analyzer.model_info = provider.get_model_info()
    return analyzer


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSingleImageAnalysis:
    """Tests for single-image cases (Phase 3 skipped)."""

    def test_single_image_returns_correct_structure(self, tmp_path: Path) -> None:
        """Single-image analysis produces images dict with null cross_image_summary."""
        analyzer = _build_analyzer(tmp_path, responses=[
            "artifact-analysis-1",  # per-artifact
            "single-image-summary",  # per-image summary
        ])
        image = _make_image(tmp_path, "img1", "Workstation-PC01", ["runkeys"])

        result = analyzer.run_multi_image_analysis(
            images=[image],
            investigation_context="Test investigation",
        )

        assert "images" in result
        assert "img1" in result["images"]
        assert result["cross_image_summary"] is None
        assert result["cross_image_summary_status"] is None
        assert result["cross_image_summary_error"] is None
        assert result["model_info"]["provider"] == "fake"

        img_data = result["images"]["img1"]
        assert img_data["label"] == "Workstation-PC01"
        assert isinstance(img_data["per_artifact"], list)
        assert len(img_data["per_artifact"]) == 1
        assert isinstance(img_data["summary"], str)
        assert img_data["summary"] != ""
        Draft202012Validator(_load_analysis_schema()).validate(result)

    def test_single_image_preserves_canonical_artifact_metadata(self, tmp_path: Path) -> None:
        """Multi-image pipeline keeps analyzer metadata in image per_artifact."""
        analyzer = _build_analyzer(tmp_path, responses=[
            "artifact-analysis-1",
            "single-image-summary",
        ])
        analyzer.artifact_deduplication_enabled = False
        parsed_dir = tmp_path / "images" / "img1" / "parsed"
        parsed_dir.mkdir(parents=True, exist_ok=True)
        source_csv = _write_artifact_csv(parsed_dir, "runkeys", [
            {"ts": "2026-01-15T10:00:00Z", "event": "first"},
            {"ts": "2026-01-16T10:00:00Z", "event": "second"},
        ])
        image = {
            "image_id": "img1",
            "label": "Workstation-PC01",
            "metadata": {"hostname": "pc01", "os_version": "Windows 11"},
            "artifact_keys": ["runkeys"],
            "parsed_dir": str(parsed_dir),
        }

        result = analyzer.run_multi_image_analysis(
            images=[image],
            investigation_context="Test investigation",
        )

        artifact = result["images"]["img1"]["per_artifact"][0]
        assert artifact["record_count"] == 2
        assert artifact["source_record_count"] == 2
        assert artifact["analysis_record_count"] == 2
        assert artifact["time_range_start"] == "2026-01-15T10:00:00"
        assert artifact["time_range_end"] == "2026-01-16T10:00:00"
        assert artifact["source_csv"] == str(source_csv)
        analysis_csv = Path(artifact["analysis_csv"])
        assert analysis_csv.parent.name == "parsed_deduplicated"
        assert analysis_csv.parent == parsed_dir.parent / "parsed_deduplicated"
        assert analysis_csv.name == "img1__runkeys.csv"
        assert analysis_csv.exists()
        assert source_csv.exists()
        assert artifact["analysis_columns"]
        assert artifact["metadata"]["source_csv"] == str(source_csv)

    def test_single_image_skips_phase3(self, tmp_path: Path) -> None:
        """Phase 3 is not invoked for single-image cases."""
        provider = FakeProvider(responses=[
            "artifact-result",
            "image-summary",
        ])
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        image = _make_image(tmp_path, "img1", "Server-DC01", ["services"])

        result = analyzer.run_multi_image_analysis(
            images=[image],
            investigation_context="Single system check",
        )

        # Only 2 AI calls: 1 artifact + 1 summary (no cross-image call)
        assert provider.call_count == 2
        assert result["cross_image_summary"] is None


class TestMultiImageAnalysis:
    """Tests for multi-image cases (all three phases)."""

    def test_multi_image_produces_cross_image_summary(self, tmp_path: Path) -> None:
        """Multi-image analysis produces a non-null cross_image_summary."""
        provider = FakeProvider(responses=[
            "artifact-A1",  # image 1, artifact 1
            "artifact-A2",  # image 2, artifact 1
            "summary-img1",  # summary for image 1
            "summary-img2",  # summary for image 2
            "cross-image-correlation-result",  # Phase 3
        ])
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "Workstation", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "Server", ["services"])

        result = analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Investigate lateral movement",
        )

        assert "images" in result
        assert "img1" in result["images"]
        assert "img2" in result["images"]
        assert result["cross_image_summary"] is not None
        assert result["cross_image_summary"] == "cross-image-correlation-result"
        assert result["cross_image_summary_status"] == "success"
        assert result["cross_image_summary_error"] is None
        # 2 artifacts + 2 summaries + 1 cross-image = 5 AI calls
        assert provider.call_count == 5

    def test_multi_image_labels_in_context(self, tmp_path: Path) -> None:
        """Image labels are included in the investigation context sent to AI."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS-PC01 (Windows 10)", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "DC-01 (Windows Server)", ["services"])

        analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Check for compromise",
        )

        # The first AI call (artifact analysis for img1) should contain the label
        first_call_prompt = provider.calls[0]["user_prompt"]
        assert "WS-PC01" in first_call_prompt

    def test_multi_image_host_metadata_in_artifact_prompts(self, tmp_path: Path) -> None:
        """Per-image host metadata (hostname, domain, IPs) appears in artifact prompts."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(
            tmp_path, "img1", "WS01", ["runkeys"],
            metadata={
                "hostname": "WS01",
                "os_version": "Windows 10",
                "domain": "CORP.LOCAL",
                "ips": "10.0.0.5",
            },
        )
        img2 = _make_image(
            tmp_path, "img2", "DC01", ["services"],
            metadata={
                "hostname": "DC01",
                "os_version": "Windows Server 2019",
                "domain": "CORP.LOCAL",
                "ips": "10.0.0.1, 10.0.0.2",
            },
        )

        analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Investigate breach",
        )

        # First call = img1 artifact prompt, should have img1's metadata
        img1_prompt = provider.calls[0]["user_prompt"]
        assert "WS01" in img1_prompt
        assert "10.0.0.5" in img1_prompt

        # Second call = img2 artifact prompt, should have img2's metadata
        img2_prompt = provider.calls[1]["user_prompt"]
        assert "DC01" in img2_prompt
        assert "10.0.0.1, 10.0.0.2" in img2_prompt


class TestProgressCallback:
    """Tests for progress callback invocation."""

    def test_progress_callback_called_for_each_artifact(self, tmp_path: Path) -> None:
        """Progress callback is invoked for each image and artifact."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys", "services"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            """Collect progress events."""
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[img1],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        # Should have started + complete events for each artifact,
        # plus summary events
        artifact_complete_events = [e for e in events if e[1] == "complete" and e[0] in ("runkeys", "services")]
        assert len(artifact_complete_events) == 2

    def test_multi_image_progress_includes_cross_image(self, tmp_path: Path) -> None:
        """Progress callback includes cross-image correlation events for multi-image."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["services"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            """Collect progress events."""
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        cross_events = [e for e in events if "cross_image" in e[0]]
        assert len(cross_events) >= 1


class TestCancelCheck:
    """Tests for cancellation during multi-image analysis."""

    def test_cancel_stops_analysis(self, tmp_path: Path) -> None:
        """Analysis raises AnalysisCancelledError when cancel_check returns True."""
        from app.analyzer.cancellation import AnalysisCancelledError

        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["services"])

        call_count = 0

        def cancel_after_first() -> bool:
            """Cancel after the first image starts."""
            nonlocal call_count
            call_count += 1
            return call_count > 1

        with pytest.raises(AnalysisCancelledError):
            analyzer.run_multi_image_analysis(
                images=[img1, img2],
                investigation_context="Test",
                cancel_check=cancel_after_first,
            )


class TestBuildCrossImagePrompt:
    """Tests for the cross-image prompt construction."""

    def test_prompt_contains_all_images(self) -> None:
        """Cross-image prompt includes metadata for all images."""
        images = [
            {"image_id": "a", "label": "WS01", "metadata": {"hostname": "WS01", "os_version": "Win10", "domain": "CORP"}},
            {"image_id": "b", "label": "DC01", "metadata": {"hostname": "DC01", "os_version": "WinSrv2019", "domain": "CORP"}},
        ]
        summaries = {
            "a": {"label": "WS01", "summary": "WS01 had suspicious activity."},
            "b": {"label": "DC01", "summary": "DC01 showed lateral movement signs."},
        }
        template = "Context: {{investigation_context}}\nMetadata:\n{{image_metadata_table}}\nSummaries:\n{{per_image_summaries}}"

        result = build_cross_image_prompt(
            template=template,
            investigation_context="Investigate breach",
            images=images,
            image_summaries=summaries,
        )

        assert "WS01" in result
        assert "DC01" in result
        assert "Investigate breach" in result
        assert "suspicious activity" in result
        assert "lateral movement" in result

    def test_prompt_includes_ips_in_metadata_table(self) -> None:
        """Cross-image prompt metadata table includes IPs for each image."""
        images = [
            {
                "image_id": "a",
                "label": "WS01",
                "metadata": {
                    "hostname": "WS01",
                    "os_version": "Win10",
                    "domain": "CORP",
                    "ips": "10.0.0.5",
                },
            },
            {
                "image_id": "b",
                "label": "DC01",
                "metadata": {
                    "hostname": "DC01",
                    "os_version": "WinSrv2019",
                    "domain": "CORP",
                    "ips": "10.0.0.1, 10.0.0.2",
                },
            },
        ]
        summaries = {
            "a": {"label": "WS01", "summary": "Clean."},
            "b": {"label": "DC01", "summary": "Suspicious."},
        }
        template = "{{image_metadata_table}}\n{{per_image_summaries}}"

        result = build_cross_image_prompt(
            template=template,
            investigation_context="Test",
            images=images,
            image_summaries=summaries,
        )

        assert "10.0.0.5" in result
        assert "10.0.0.1, 10.0.0.2" in result

    def test_prompt_with_empty_summaries(self) -> None:
        """Cross-image prompt handles empty summaries gracefully."""
        result = build_cross_image_prompt(
            template="{{per_image_summaries}}",
            investigation_context="test",
            images=[],
            image_summaries={},
        )
        assert "No per-image summaries" in result


class TestModelInfoInResult:
    """Tests for model_info propagation."""

    def test_model_info_present(self, tmp_path: Path) -> None:
        """Result includes model_info from the analyzer."""
        analyzer = _build_analyzer(tmp_path, responses=["resp", "summary"])
        image = _make_image(tmp_path, "img1", "WS01", ["runkeys"])

        result = analyzer.run_multi_image_analysis(
            images=[image],
            investigation_context="Test",
        )

        assert "model_info" in result
        assert result["model_info"]["provider"] == "fake"
        assert result["model_info"]["model"] == "fake-model-1"


class TestBuildImageMetadataTable:
    """Tests for the _build_image_metadata_table helper."""

    def test_empty_images(self) -> None:
        """Empty images list produces a header-only table."""
        result = _build_image_metadata_table([])
        assert "| # |" in result
        # Only header + separator, no data rows
        assert result.count("\n") == 1

    def test_missing_metadata(self) -> None:
        """Images without metadata default to 'Unknown' for all fields."""
        images = [{"image_id": "x", "label": "TestImg"}]
        result = _build_image_metadata_table(images)
        assert "Unknown" in result
        assert "TestImg" in result

    def test_os_type_fallback(self) -> None:
        """os_type is used when os_version is absent."""
        images = [{"image_id": "z", "label": "L", "metadata": {"os_type": "Linux"}}]
        result = _build_image_metadata_table(images)
        assert "Linux" in result

    def test_ips_column_present_in_header(self) -> None:
        """Metadata table header includes the IP(s) column."""
        result = _build_image_metadata_table([])
        assert "IP(s)" in result

    def test_ips_rendered_from_metadata(self) -> None:
        """IPs from image metadata appear in the table row."""
        images = [
            {
                "image_id": "a",
                "label": "WS01",
                "metadata": {
                    "hostname": "WS01",
                    "os_version": "Win10",
                    "domain": "CORP",
                    "ips": "10.0.0.5, 192.168.1.10",
                },
            }
        ]
        result = _build_image_metadata_table(images)
        assert "10.0.0.5, 192.168.1.10" in result

    def test_ips_defaults_to_unknown(self) -> None:
        """IPs column defaults to Unknown when not in metadata."""
        images = [
            {
                "image_id": "b",
                "label": "DC01",
                "metadata": {"hostname": "DC01", "os_version": "WinSrv"},
            }
        ]
        result = _build_image_metadata_table(images)
        # The row should contain "Unknown" for the IPs column
        lines = result.strip().split("\n")
        data_row = lines[-1]
        # Hostname and OS are set, so the Unknown must be from IPs (or domain)
        assert data_row.count("Unknown") >= 1
        assert "DC01" in data_row


class TestBuildPerImageSummariesText:
    """Tests for the _build_per_image_summaries_text helper."""

    def test_empty_summaries(self) -> None:
        """Empty dict returns fallback text."""
        result = _build_per_image_summaries_text({})
        assert "No per-image summaries available" in result

    def test_single_summary(self) -> None:
        """Single summary is rendered without separator."""
        summaries = {"img1": {"label": "WS01", "summary": "Found malware."}}
        result = _build_per_image_summaries_text(summaries)
        assert "WS01" in result
        assert "Found malware." in result
        assert "---" not in result

    def test_multiple_summaries_separated(self) -> None:
        """Multiple summaries are separated by horizontal rules."""
        summaries = {
            "a": {"label": "A", "summary": "Summary A"},
            "b": {"label": "B", "summary": "Summary B"},
        }
        result = _build_per_image_summaries_text(summaries)
        assert "---" in result
        assert "Summary A" in result
        assert "Summary B" in result


class TestRegisterImageCsvPaths:
    """Tests for _register_image_csv_paths."""

    def test_empty_parsed_dir(self, tmp_path: Path) -> None:
        """Empty parsed_dir string is a no-op."""
        analyzer = _build_analyzer(tmp_path)
        analyzer.artifact_csv_paths.clear()
        _register_image_csv_paths(analyzer, ["runkeys"], "")
        assert len(analyzer.artifact_csv_paths) == 0

    def test_nonexistent_directory(self, tmp_path: Path) -> None:
        """Non-existent directory logs a warning and is a no-op."""
        analyzer = _build_analyzer(tmp_path)
        analyzer.artifact_csv_paths.clear()
        _register_image_csv_paths(analyzer, ["runkeys"], str(tmp_path / "nope"))
        assert len(analyzer.artifact_csv_paths) == 0

    def test_exact_csv_match(self, tmp_path: Path) -> None:
        """Exact CSV filename match registers the path."""
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        csv_path = parsed_dir / "runkeys.csv"
        csv_path.write_text("col\nval\n", encoding="utf-8")

        analyzer = _build_analyzer(tmp_path)
        analyzer.artifact_csv_paths.clear()
        _register_image_csv_paths(analyzer, ["runkeys"], str(parsed_dir))
        assert "runkeys" in analyzer.artifact_csv_paths
        assert analyzer.artifact_csv_paths["runkeys"] == csv_path

    def test_prefixed_csv_match(self, tmp_path: Path) -> None:
        """Prefixed CSV files are found via glob."""
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        (parsed_dir / "services_sub1.csv").write_text("c\nv\n", encoding="utf-8")
        (parsed_dir / "services_sub2.csv").write_text("c\nv\n", encoding="utf-8")

        analyzer = _build_analyzer(tmp_path)
        analyzer.artifact_csv_paths.clear()
        _register_image_csv_paths(analyzer, ["services"], str(parsed_dir))
        assert "services" in analyzer.artifact_csv_paths
        # Multiple matches should be stored as a list
        assert isinstance(analyzer.artifact_csv_paths["services"], list)
        assert len(analyzer.artifact_csv_paths["services"]) == 2

    def test_no_matching_csv(self, tmp_path: Path) -> None:
        """No matching CSV files leaves artifact_csv_paths unchanged."""
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        (parsed_dir / "unrelated.csv").write_text("c\nv\n", encoding="utf-8")

        analyzer = _build_analyzer(tmp_path)
        analyzer.artifact_csv_paths.clear()
        _register_image_csv_paths(analyzer, ["runkeys"], str(parsed_dir))
        assert "runkeys" not in analyzer.artifact_csv_paths


class TestEmptyImagesListAnalysis:
    """Tests for edge case of empty images list."""

    def test_empty_images_returns_empty_result(self, tmp_path: Path) -> None:
        """An empty images list produces an empty result with no cross-image summary."""
        analyzer = _build_analyzer(tmp_path, responses=["resp"])
        result = analyzer.run_multi_image_analysis(
            images=[],
            investigation_context="Test",
        )
        assert result["images"] == {}
        assert result["cross_image_summary"] is None


class TestCrossImageCorrelationFailure:
    """Tests for Phase 3 error handling when AI call fails."""

    def test_ai_failure_returns_error_message(self, tmp_path: Path) -> None:
        """When AI call fails in Phase 3, the error is captured in the summary."""
        # Track how many successful (non-cross-image) calls we expect:
        # 2 artifact analyses + 2 summaries = 4 successful calls, then all
        # subsequent calls (the cross-image retries) should fail.
        call_idx = 0

        class FailOnCrossImageProvider(FakeProvider):
            """Provider that fails on all cross-image correlation calls."""

            def analyze(self, system_prompt: str, user_prompt: str, max_tokens: int = 4096) -> str:
                """Succeed for the first 4 calls, fail on all subsequent."""
                nonlocal call_idx
                call_idx += 1
                if call_idx > 4:
                    raise RuntimeError("AI service unavailable")
                return f"resp-{call_idx}"

        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = FailOnCrossImageProvider()

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["services"])

        result = analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test",
        )

        # Phase 3 failed, so a data-gap summary should appear without leaking provider details.
        assert result["cross_image_summary"] is not None
        assert result["cross_image_summary"] == "Cross-image correlation unavailable; recorded as a data gap."
        assert "AI service unavailable" not in result["cross_image_summary"]
        # The failure is also recorded as a structured status alongside the
        # data-gap summary text.
        assert result["cross_image_summary_status"] == "failed"
        assert result["cross_image_summary_error"] == "AI service unavailable"

    def test_failed_correlation_result_matches_reference_schema(self, tmp_path: Path) -> None:
        """A failed Phase 3 result still validates against the reference schema."""
        call_idx = 0

        class FailOnCrossImageProvider(FakeProvider):
            """Provider that fails on all cross-image correlation calls."""

            def analyze(self, system_prompt: str, user_prompt: str, max_tokens: int = 4096) -> str:
                """Succeed for the first 4 calls, fail on all subsequent."""
                nonlocal call_idx
                call_idx += 1
                if call_idx > 4:
                    raise RuntimeError("AI service unavailable")
                return f"resp-{call_idx}"

        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = FailOnCrossImageProvider()

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["services"])

        result = analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test",
        )

        Draft202012Validator(_load_analysis_schema()).validate(result)


class TestPerImageSummaryProgressPayload:
    """Regression test: per-image summary completion events must carry the
    ``summary`` key so the frontend can display the text.

    Before the fix, the frontend ``upsertAnalysis`` only checked ``analysis``
    and ``result`` keys, but per-image summary events used ``summary``.
    """

    def test_summary_complete_event_includes_summary_key(self, tmp_path: Path) -> None:
        """The 'complete' progress event for a per-image summary carries a non-empty summary."""
        provider = FakeProvider(responses=[
            "artifact-analysis-1",
            "per-image-summary-text",
        ])
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        image = _make_image(tmp_path, "img1", "WS-PC01", ["runkeys"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            """Collect progress events."""
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[image],
            investigation_context="Test summary payload",
            progress_callback=progress_cb,
        )

        summary_complete = [
            e for e in events
            if e[0].startswith("summary_") and e[1] == "complete"
        ]
        assert len(summary_complete) == 1, (
            f"Expected exactly 1 summary complete event, got {len(summary_complete)}"
        )

        _key, _status, payload = summary_complete[0]
        assert "summary" in payload, (
            f"Summary complete event payload missing 'summary' key: {payload}"
        )
        assert payload["summary"] != "", "Summary text should not be empty"
        assert payload["summary"] == "per-image-summary-text"

    def test_summary_complete_event_includes_image_context(self, tmp_path: Path) -> None:
        """Summary completion events include image_id, image_label, and artifact_name."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        image = _make_image(tmp_path, "img1", "Server-DC01", ["services"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[image],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        summary_complete = [
            e for e in events
            if e[0].startswith("summary_") and e[1] == "complete"
        ]
        assert len(summary_complete) == 1

        _key, _status, payload = summary_complete[0]
        assert payload.get("image_id") == "img1"
        assert payload.get("image_label") == "Server-DC01"
        assert "Summary:" in payload.get("artifact_name", ""), (
            f"artifact_name should contain 'Summary:', got: {payload.get('artifact_name')}"
        )

    def test_multi_image_summary_events_carry_correct_image_ids(self, tmp_path: Path) -> None:
        """With two images, each summary completion event has the correct image_id."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["services"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        summary_complete = [
            e for e in events
            if e[0].startswith("summary_") and e[1] == "complete"
        ]
        assert len(summary_complete) == 2

        image_ids = {e[2].get("image_id") for e in summary_complete}
        assert image_ids == {"img1", "img2"}, (
            f"Expected summary events for img1 and img2, got {image_ids}"
        )

        for _key, _status, payload in summary_complete:
            assert payload.get("summary", "") != "", (
                f"Summary text empty for image {payload.get('image_id')}"
            )


class TestBuildCrossImagePromptEdgeCases:
    """Additional edge case tests for build_cross_image_prompt."""

    def test_empty_investigation_context(self) -> None:
        """Empty investigation context is replaced with a fallback message."""
        result = build_cross_image_prompt(
            template="{{investigation_context}}",
            investigation_context="",
            images=[],
            image_summaries={},
        )
        assert "No investigation context provided" in result

    def test_whitespace_only_investigation_context(self) -> None:
        """Whitespace-only investigation context is replaced with fallback."""
        result = build_cross_image_prompt(
            template="{{investigation_context}}",
            investigation_context="   \n\t  ",
            images=[],
            image_summaries={},
        )
        assert "No investigation context provided" in result

    def test_metadata_table_escapes_pipes_and_newlines(self) -> None:
        """Metadata table escaping is preserved inside analysis sections."""
        result = build_cross_image_prompt(
            template="{{image_metadata_table}}",
            investigation_context="ctx",
            images=[
                {
                    "image_id": "img|1",
                    "label": "Workstation\nOne",
                    "metadata": {
                        "hostname": "host|name",
                        "os_version": "Windows\n11",
                        "domain": "corp|local",
                        "ips": "10.0.0.1\n10.0.0.2",
                    },
                }
            ],
            image_summaries={},
        )
        rows = result.splitlines()
        table_rows = [row for row in rows if row.startswith("|")]
        assert len(table_rows) == 3
        assert "[BEGIN image_metadata]" in result
        assert r"img\|1" in table_rows[2]
        assert "Workstation One" in table_rows[2]
        assert r"host\|name" in table_rows[2]
        assert result.rstrip().endswith("mark unsupported claims as data gaps.")


class TestArtifactCsvPathsClearedBetweenImages:
    """Regression test for stale CSV paths leaking across image iterations.

    Before the fix in commit 943849a, ``artifact_csv_paths`` was not cleared
    between images in ``run_multi_image_analysis``.  If two images shared the
    same artifact key, the second image's analysis would use CSV data from the
    first image.
    """

    def test_csv_paths_are_not_shared_between_images(self, tmp_path: Path) -> None:
        """Each image's artifact analysis uses its own CSV data, not stale paths."""
        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["runkeys"])

        # Write distinct data so we can verify which CSV was used.
        parsed1 = Path(img1["parsed_dir"])
        parsed2 = Path(img2["parsed_dir"])
        (parsed1 / "runkeys.csv").write_text(
            "ts,event\n2025-01-15T10:00:00Z,img1-specific-event\n", encoding="utf-8",
        )
        (parsed2 / "runkeys.csv").write_text(
            "ts,event\n2025-01-15T10:00:00Z,img2-specific-event\n", encoding="utf-8",
        )

        calls_with_paths: list[Path | None] = []

        class PathTrackingProvider(FakeProvider):
            """Provider that records artifact_csv_paths at each call."""

            def analyze(self, system_prompt: str, user_prompt: str, max_tokens: int = 4096) -> str:
                """Track the CSV paths the analyzer has registered."""
                calls_with_paths.append(
                    analyzer.artifact_csv_paths.get("runkeys")
                )
                return super().analyze(system_prompt, user_prompt, max_tokens)

        provider = PathTrackingProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test CSV path isolation",
        )

        # Calls: img1-artifact, img2-artifact, img1-summary, img2-summary, cross-image
        # (Phase 1 processes all image artifacts, then Phase 2 generates summaries)
        assert calls_with_paths[0] is not None, "img1 should have registered runkeys path"
        assert calls_with_paths[1] is not None, "img2 should have registered runkeys path"

        path1 = calls_with_paths[0]
        path2 = calls_with_paths[1]
        if isinstance(path1, list):
            path1 = path1[0]
        if isinstance(path2, list):
            path2 = path2[0]
        assert str(path1) != str(path2), (
            f"img2 used the same CSV path as img1: {path1}"
        )

    def test_same_artifact_key_outputs_are_image_scoped(self, tmp_path: Path) -> None:
        """Same-key artifacts across images produce distinct prompts, CSVs, and attachments."""
        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["runkeys"])

        class AttachmentTrackingProvider(FakeProvider):
            def __init__(self) -> None:
                super().__init__(responses=["a1", "a2", "s1", "s2", "cross"])
                self.attachments: list[list[dict[str, str]]] = []

            def analyze_with_attachments(
                self,
                system_prompt: str,
                user_prompt: str,
                attachments: list[dict[str, str]] | None,
                max_tokens: int = 4096,
            ) -> str:
                self.attachments.append(list(attachments or []))
                return self.analyze(system_prompt, user_prompt, max_tokens)

        provider = AttachmentTrackingProvider()
        analyzer = _build_analyzer(tmp_path)
        analyzer.config["security"] = {"save_analysis_prompts": True}
        analyzer.ai_provider = provider

        analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test collision-safe outputs",
        )

        assert (
            tmp_path / "images" / "img1" / "parsed_deduplicated" / "img1__runkeys.csv"
        ).exists()
        assert (
            tmp_path / "images" / "img2" / "parsed_deduplicated" / "img2__runkeys.csv"
        ).exists()
        assert (tmp_path / "images" / "img1" / "parsed" / "runkeys.csv").exists()
        assert (tmp_path / "images" / "img2" / "parsed" / "runkeys.csv").exists()

        prompt_names = {path.name for path in (tmp_path / "prompts").glob("*.md")}
        assert "artifact_img1__runkeys.md" in prompt_names
        assert "artifact_img2__runkeys.md" in prompt_names

        attachment_names = {
            attachment["name"]
            for call in provider.attachments
            for attachment in call
        }
        assert {"img1__runkeys.csv", "img2__runkeys.csv"} == attachment_names

    def test_duplicate_image_ids_are_made_unique(self, tmp_path: Path) -> None:
        """Duplicate descriptors do not overwrite image result entries."""
        img1 = _make_image(tmp_path, "raw1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "raw2", "SRV01", ["runkeys"])
        img1["image_id"] = "duplicate"
        img2["image_id"] = "duplicate"

        provider = FakeProvider(responses=["a1", "a2", "s1", "s2", "cross"])
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        result = analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test duplicate IDs",
        )

        assert set(result["images"]) == {"duplicate", "duplicate_2"}
        assert result["images"]["duplicate"]["label"] == "WS01"
        assert result["images"]["duplicate_2"]["label"] == "SRV01"


class TestWrapImageProgressCallback:
    """Tests for _wrap_image_progress_callback helper.

    Verifies that the wrapper injects image_id and image_label into
    progress payloads for both three-arg and single-dict calling
    conventions, preventing the frontend from falling back to
    ``__single__`` grouping.
    """

    def test_three_arg_convention_injects_fields(self) -> None:
        """Three-arg callback receives image_id/image_label in the payload."""
        captured: list[tuple[str, str, dict]] = []

        def raw_cb(key: str, status: str, payload: dict) -> None:
            """Capture call arguments."""
            captured.append((key, status, payload))

        wrapped = _wrap_image_progress_callback(raw_cb, "img-42", "Server-DC01")
        wrapped("prefetch", "started", {"artifact_key": "prefetch", "model": "test"})

        assert len(captured) == 1
        key, status, payload = captured[0]
        assert key == "prefetch"
        assert status == "started"
        assert payload["image_id"] == "img-42"
        assert payload["image_label"] == "Server-DC01"
        # Original fields preserved
        assert payload["artifact_key"] == "prefetch"
        assert payload["model"] == "test"

    def test_three_arg_does_not_overwrite_existing_image_id(self) -> None:
        """Wrapper overwrites payload image_id with the wrapped value."""
        captured: list[tuple[str, str, dict]] = []

        def raw_cb(key: str, status: str, payload: dict) -> None:
            captured.append((key, status, payload))

        wrapped = _wrap_image_progress_callback(raw_cb, "img-new", "NewLabel")
        wrapped("evtx", "complete", {"image_id": "old-id", "image_label": "OldLabel"})

        payload = captured[0][2]
        assert payload["image_id"] == "img-new"
        assert payload["image_label"] == "NewLabel"

    def test_single_dict_convention_injects_fields(self) -> None:
        """Single-dict callback receives image_id/image_label inside result."""
        captured: list[dict] = []

        def raw_cb(event: dict) -> None:
            captured.append(event)

        # _wrap_image_progress_callback checks len(args): a single dict
        # arg goes through the single-dict branch.
        wrapped = _wrap_image_progress_callback(raw_cb, "img-99", "WS-PC01")
        wrapped({
            "artifact_key": "runkeys",
            "status": "started",
            "result": {"artifact_key": "runkeys", "model": "test"},
        })

        assert len(captured) == 1
        result = captured[0]["result"]
        assert result["image_id"] == "img-99"
        assert result["image_label"] == "WS-PC01"
        assert result["artifact_key"] == "runkeys"

    def test_passthrough_for_unknown_convention(self) -> None:
        """Non-standard call signatures are forwarded unchanged."""
        captured: list[tuple] = []

        def raw_cb(*args: Any) -> None:
            captured.append(args)

        wrapped = _wrap_image_progress_callback(raw_cb, "img-1", "Label")
        wrapped("solo-string")

        assert len(captured) == 1
        assert captured[0] == ("solo-string",)

    def test_non_dict_payload_forwarded(self) -> None:
        """Three-arg call with non-dict payload is forwarded as-is."""
        captured: list[tuple] = []

        def raw_cb(key: str, status: str, payload: Any) -> None:
            captured.append((key, status, payload))

        wrapped = _wrap_image_progress_callback(raw_cb, "img-1", "L")
        wrapped("key", "started", "not-a-dict")

        assert len(captured) == 1
        assert captured[0][2] == "not-a-dict"


class TestProgressEventsIncludeImageContext:
    """End-to-end test: all progress events carry image_id and artifact_key.

    Regression test for the bugs where "started" events from
    analyze_artifact() lacked image_id (causing __single__ grouping)
    and summary events lacked artifact_key (causing artifact_N labels).
    """

    def test_all_started_events_have_image_id(self, tmp_path: Path) -> None:
        """Every 'started' progress event must include image_id."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[img1],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        started_events = [e for e in events if e[1] == "started"]
        assert len(started_events) >= 1, "Expected at least one 'started' event"

        for key, status, payload in started_events:
            # Artifact-level started events (not summary/cross) should
            # have image_id injected by the wrapper.
            if not key.startswith("summary_") and key != "cross_image_correlation":
                assert payload.get("image_id") == "img1", (
                    f"'started' event for {key!r} missing image_id: {payload}"
                )

    def test_all_started_events_have_image_label(self, tmp_path: Path) -> None:
        """Every artifact 'started' event must include image_label."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WorkStation-01", ["services"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[img1],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        artifact_started = [
            e for e in events
            if e[1] == "started" and not e[0].startswith("summary_") and e[0] != "cross_image_correlation"
        ]
        for key, status, payload in artifact_started:
            assert payload.get("image_label") == "WorkStation-01", (
                f"'started' event for {key!r} missing image_label: {payload}"
            )

    def test_summary_events_have_artifact_key(self, tmp_path: Path) -> None:
        """Summary progress events must include artifact_key in their payload."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[img1],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        summary_events = [e for e in events if e[0].startswith("summary_")]
        assert len(summary_events) >= 1, "Expected at least one summary event"

        for key, status, payload in summary_events:
            assert "artifact_key" in payload, (
                f"Summary event {key!r} ({status}) missing artifact_key: {payload}"
            )
            assert "artifact_name" in payload, (
                f"Summary event {key!r} ({status}) missing artifact_name: {payload}"
            )

    def test_cross_image_events_have_artifact_key(self, tmp_path: Path) -> None:
        """Cross-image correlation events must include artifact_key in payload."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["services"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        cross_events = [e for e in events if e[0] == "cross_image_correlation"]
        assert len(cross_events) >= 1, "Expected cross-image correlation events"

        for key, status, payload in cross_events:
            assert "artifact_key" in payload, (
                f"Cross-image event ({status}) missing artifact_key: {payload}"
            )
            assert payload["artifact_key"] == "cross_image_correlation"

    def test_multi_image_started_events_have_correct_image_ids(self, tmp_path: Path) -> None:
        """With two images, each artifact's started event has the correct image_id."""
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer = _build_analyzer(tmp_path)
        analyzer.ai_provider = provider

        img1 = _make_image(tmp_path, "img1", "WS01", ["runkeys"])
        img2 = _make_image(tmp_path, "img2", "SRV01", ["runkeys"])

        events: list[tuple[str, str, dict]] = []

        def progress_cb(key: str, status: str, payload: dict) -> None:
            events.append((key, status, payload))

        analyzer.run_multi_image_analysis(
            images=[img1, img2],
            investigation_context="Test",
            progress_callback=progress_cb,
        )

        # Collect all "started" events for the "runkeys" artifact.
        runkey_started = [
            e for e in events
            if e[0] == "runkeys" and e[1] == "started"
        ]
        assert len(runkey_started) == 2, (
            f"Expected 2 started events for runkeys across 2 images, got {len(runkey_started)}"
        )

        image_ids = {e[2].get("image_id") for e in runkey_started}
        assert image_ids == {"img1", "img2"}, (
            f"Expected started events for img1 and img2, got {image_ids}"
        )


class TestMixedOsGuidanceAndProjectionPerImage:
    """Regression tests for OS-dependent guidance/projection reload (P5-F1).

    Multi-image analysis swaps ``analyzer.os_type`` per image; the analyzer
    must also reload ``artifact_instruction_prompts`` and
    ``artifact_ai_column_projections`` so each image receives OS-correct
    artifact guidance and column projections.
    Before the fix, a Windows-first mixed-OS case projected the Linux
    image's ``services`` artifact with the Windows column list (silently
    dropping ``Service_ExecStart`` and friends) and sent the Windows
    registry-services guidance for systemd units.

    Attributes:
        WINDOWS_MARKER: Distinct Windows services guidance marker text.
        LINUX_MARKER: Distinct Linux services guidance marker text.
    """

    WINDOWS_MARKER = "WINDOWS-SERVICES-GUIDANCE registry services EVTX Event ID 7045"
    LINUX_MARKER = "LINUX-SERVICES-GUIDANCE systemd units ExecStart persistence"

    def _write_prompt_templates(self, prompts_dir: Path) -> None:
        """Write standard prompt templates plus OS-distinct services guidance.

        Args:
            prompts_dir: Directory that receives the template files and the
                ``artifact_instructions``/``artifact_instructions_linux``
                sub-directories.
        """
        template = (
            "Key={{artifact_key}}\n"
            "Context={{investigation_context}}\n"
            "Instructions={{analysis_instructions}}\n"
            "Data:\n{{data_csv}}\n"
        )
        prompts_dir.mkdir(parents=True, exist_ok=True)
        (prompts_dir / "artifact_analysis.md").write_text(template, encoding="utf-8")
        (prompts_dir / "artifact_analysis_small_context.md").write_text(template, encoding="utf-8")
        (prompts_dir / "system_prompt.md").write_text("SYSTEM PROMPT", encoding="utf-8")
        (prompts_dir / "summary_prompt.md").write_text(
            "SummaryContext={{investigation_context}}\nFindings:\n{{per_artifact_findings}}\n",
            encoding="utf-8",
        )
        windows_dir = prompts_dir / "artifact_instructions"
        windows_dir.mkdir(parents=True, exist_ok=True)
        (windows_dir / "services.md").write_text(self.WINDOWS_MARKER, encoding="utf-8")
        linux_dir = prompts_dir / "artifact_instructions_linux"
        linux_dir.mkdir(parents=True, exist_ok=True)
        (linux_dir / "services.md").write_text(self.LINUX_MARKER, encoding="utf-8")

    def _write_projection_yaml(self, tmp_path: Path) -> Path:
        """Write a temp AI column projection YAML with OS-distinct keys.

        Args:
            tmp_path: Directory that receives the YAML file.

        Returns:
            Path to the written YAML config file.
        """
        yaml_path = tmp_path / "artifact_ai_columns.yaml"
        yaml_path.write_text(
            "artifact_ai_columns:\n"
            "  services: [ts, name, imagepath]\n"
            "  services_linux: [ts, name, type, Service_ExecStart, Service_User,"
            " Install_WantedBy, \"*\"]\n",
            encoding="utf-8",
        )
        return yaml_path

    def _build_mixed_os_analyzer(
        self, tmp_path: Path,
    ) -> tuple[ForensicAnalyzer, FakeProvider, FakeAuditLogger]:
        """Build a Windows-first analyzer with temp prompts and projections.

        Args:
            tmp_path: Test-scoped temporary directory (used as case dir).

        Returns:
            A ``(analyzer, provider, audit)`` tuple wired with a
            ``FakeProvider`` and ``FakeAuditLogger``.
        """
        prompts_dir = tmp_path / "prompt_templates"
        self._write_prompt_templates(prompts_dir)
        yaml_path = self._write_projection_yaml(tmp_path)
        config = {
            "ai": {"provider": "local", "local": {"base_url": "http://localhost/v1", "model": "test", "api_key": "x"}},
            "analysis": {
                "ai_max_tokens": 128000,
                "artifact_ai_columns_config_path": str(yaml_path),
            },
        }
        audit = FakeAuditLogger()
        analyzer = ForensicAnalyzer(
            case_dir=str(tmp_path),
            config=config,
            audit_logger=audit,
            prompts_dir=str(prompts_dir),
            os_type="windows",
        )
        analyzer.artifact_deduplication_enabled = False
        provider = FakeProvider(responses=["resp"] * 10)
        analyzer.ai_provider = provider
        analyzer.model_info = provider.get_model_info()
        return analyzer, provider, audit

    def _make_services_image(
        self,
        tmp_path: Path,
        image_id: str,
        os_type: str,
        label: str,
        columns: list[str],
        row: dict[str, str],
    ) -> dict[str, Any]:
        """Create an image descriptor with a single-row services CSV.

        Args:
            tmp_path: Test-scoped temporary directory.
            image_id: Unique image identifier.
            os_type: Image operating system type.
            label: Human-readable image label.
            columns: CSV column names.
            row: Single CSV data row keyed by column name.

        Returns:
            An image descriptor dict for ``run_multi_image_analysis``.
        """
        parsed_dir = tmp_path / "images" / image_id / "parsed"
        parsed_dir.mkdir(parents=True, exist_ok=True)
        csv_path = parsed_dir / "services.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerow(row)
        return {
            "image_id": image_id,
            "label": label,
            "os_type": os_type,
            "metadata": {"hostname": label, "os_type": os_type},
            "artifact_keys": ["services"],
            "parsed_dir": str(parsed_dir),
        }

    def _make_mixed_os_images(self, tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        """Create a Windows image and a Linux image sharing the services key.

        Args:
            tmp_path: Test-scoped temporary directory.

        Returns:
            A ``(windows_image, linux_image)`` descriptor tuple.
        """
        windows_image = self._make_services_image(
            tmp_path, "img_win", "windows", "Workstation-WIN",
            columns=["ts", "name", "imagepath", "start"],
            row={
                "ts": "2026-01-15T10:00:00Z",
                "name": "EvilSvc",
                "imagepath": r"C:\Users\Public\evil.exe",
                "start": "auto",
            },
        )
        linux_image = self._make_services_image(
            tmp_path, "img_lin", "linux", "Server-LIN",
            columns=[
                "ts", "name", "type", "Service_ExecStart", "Service_User",
                "Install_WantedBy", "Unit_After",
            ],
            row={
                "ts": "2026-01-16T10:00:00Z",
                "name": "evil.service",
                "type": "unit",
                "Service_ExecStart": "/tmp/.hidden/payload.sh",
                "Service_User": "root",
                "Install_WantedBy": "multi-user.target",
                "Unit_After": "network.target",
            },
        )
        return windows_image, linux_image

    def test_windows_then_linux_gets_os_correct_guidance_and_projection(self, tmp_path: Path) -> None:
        """Each image's prompt, analysis CSV, and audit columns match its own OS."""
        analyzer, provider, audit = self._build_mixed_os_analyzer(tmp_path)
        windows_image, linux_image = self._make_mixed_os_images(tmp_path)

        pre_os_type = analyzer.os_type
        pre_instruction_prompts = analyzer.artifact_instruction_prompts
        pre_column_projections = analyzer.artifact_ai_column_projections

        analyzer.run_multi_image_analysis(
            images=[windows_image, linux_image],
            investigation_context="Investigate persistence across systems.",
        )

        windows_prompt = provider.calls[0]["user_prompt"]
        linux_prompt = provider.calls[1]["user_prompt"]

        # Windows image keeps the Windows guidance and projection.
        assert self.WINDOWS_MARKER in windows_prompt
        assert self.LINUX_MARKER not in windows_prompt
        assert "imagepath" in windows_prompt
        assert "Service_ExecStart" not in windows_prompt

        # Linux image gets the Linux guidance and the services_linux
        # projection, including the Service_ExecStart evidence column.
        assert self.LINUX_MARKER in linux_prompt
        assert self.WINDOWS_MARKER not in linux_prompt
        assert "Service_ExecStart" in linux_prompt
        assert "/tmp/.hidden/payload.sh" in linux_prompt

        # Analysis-input CSVs under parsed_deduplicated/ carry the
        # OS-correct projected columns.
        windows_csv = tmp_path / "images" / "img_win" / "parsed_deduplicated" / "img_win__services.csv"
        linux_csv = tmp_path / "images" / "img_lin" / "parsed_deduplicated" / "img_lin__services.csv"
        assert windows_csv.exists()
        assert linux_csv.exists()
        windows_header = windows_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
        linux_header = linux_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert "imagepath" in windows_header
        assert "start" not in windows_header, "Windows projection should drop unselected columns"
        assert "Service_ExecStart" in linux_header
        assert "Service_User" in linux_header
        assert "Install_WantedBy" in linux_header
        assert "Unit_After" in linux_header, "wildcard '*' should pass through extra Linux columns"

        # artifact_ai_projection audit entries list OS-correct columns per image.
        projection_entries = [
            details for action, details in audit.entries
            if action == "artifact_ai_projection" and details.get("artifact_key") == "services"
        ]
        windows_entries = [d for d in projection_entries if "img_win" in str(d.get("analysis_csv", ""))]
        linux_entries = [d for d in projection_entries if "img_lin" in str(d.get("analysis_csv", ""))]
        assert len(windows_entries) == 1
        assert len(linux_entries) == 1
        assert windows_entries[0]["projection_columns"] == ["ts", "name", "imagepath"]
        assert linux_entries[0]["projection_columns"] == [
            "ts", "name", "type", "Service_ExecStart", "Service_User",
            "Install_WantedBy", "Unit_After",
        ]

        # Analyzer state is restored after the run: original os_type and the
        # exact saved dict objects (not reloaded replacements).
        assert analyzer.os_type == pre_os_type == "windows"
        assert analyzer.artifact_instruction_prompts is pre_instruction_prompts
        assert analyzer.artifact_ai_column_projections is pre_column_projections

    def test_patched_dicts_are_used_and_restored_as_same_objects(self, tmp_path: Path) -> None:
        """Caller-patched guidance/projection dicts survive a mixed-OS run."""
        analyzer, provider, _audit = self._build_mixed_os_analyzer(tmp_path)
        windows_image, linux_image = self._make_mixed_os_images(tmp_path)

        patched_prompts = {"services": "PATCHED-SERVICES-GUIDANCE"}
        patched_projections = dict(analyzer.artifact_ai_column_projections)
        analyzer.artifact_instruction_prompts = patched_prompts
        analyzer.artifact_ai_column_projections = patched_projections

        analyzer.run_multi_image_analysis(
            images=[windows_image, linux_image],
            investigation_context="Patched-dict regression run.",
        )

        # The first image matches the analyzer's current OS, so the patched
        # guidance is used as-is; the Linux image triggers an OS switch and
        # loads the on-disk Linux guidance.
        assert "PATCHED-SERVICES-GUIDANCE" in provider.calls[0]["user_prompt"]
        assert self.LINUX_MARKER in provider.calls[1]["user_prompt"]

        # The finally block must put back the exact patched objects rather
        # than reloading from disk (which would clobber the patches).
        assert analyzer.os_type == "windows"
        assert analyzer.artifact_instruction_prompts is patched_prompts
        assert analyzer.artifact_ai_column_projections is patched_projections

    def test_set_active_os_type_reloads_dicts_only_on_change(self, tmp_path: Path) -> None:
        """set_active_os_type is a no-op for same OS and reloads on change."""
        analyzer, _provider, _audit = self._build_mixed_os_analyzer(tmp_path)
        original_prompts = analyzer.artifact_instruction_prompts
        original_projections = analyzer.artifact_ai_column_projections
        assert self.WINDOWS_MARKER in original_prompts["services"]
        assert original_projections["services"] == ("ts", "name", "imagepath")

        analyzer.set_active_os_type("  Windows ")
        assert analyzer.os_type == "windows"
        assert analyzer.artifact_instruction_prompts is original_prompts
        assert analyzer.artifact_ai_column_projections is original_projections

        analyzer.set_active_os_type("  Linux ")
        assert analyzer.os_type == "linux"
        assert analyzer.artifact_instruction_prompts is not original_prompts
        assert self.LINUX_MARKER in analyzer.artifact_instruction_prompts["services"]
        assert "Service_ExecStart" in analyzer.artifact_ai_column_projections["services"]
        assert "*" in analyzer.artifact_ai_column_projections["services"]

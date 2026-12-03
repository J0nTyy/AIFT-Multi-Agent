"""Ollama discovery and reviewable, case-scoped agent plans."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, request

from ..ai_providers import AIProviderError
from ..analyzer.agent_planner import create_agent_plan, validate_agent_plan
from ..analyzer.cancellation import AnalysisCancelledError
from .state import (
    ANALYSIS_PROGRESS, STATE_LOCK, active_operations_for_case, cancel_progress,
    error_response, get_case, new_progress, success_response,
)
from .tasks import build_multi_image_analysis_payload_from_case
from .evidence import build_image_artifact_csv_paths

LOGGER = logging.getLogger(__name__)
agent_analysis_bp = Blueprint("agent_analysis", __name__)


def case_date_range(case: dict[str, Any]) -> tuple[str, str] | None:
    """Use the same date-filter representation as the analysis worker."""
    value = case.get("analysis_date_range")
    if isinstance(value, dict) and value.get("start_date") and value.get("end_date"):
        return str(value["start_date"]).strip(), str(value["end_date"]).strip()
    return None


def case_analysis_images(
    case: dict[str, Any], requested_images: Any = None,
) -> list[dict[str, Any]]:
    """Resolve only current, AI-enabled parsed artifacts into planner inputs.

    Paths and metadata always come from server state, never from a submitted
    plan. The result matches the descriptors assembled by the analysis task.
    """
    selected = build_multi_image_analysis_payload_from_case(case) or []
    allowed = {item["image_id"]: set(item["artifacts"]) for item in selected}
    if requested_images is not None:
        if not isinstance(requested_images, list) or not requested_images:
            raise ValueError("Select at least one parsed image for analysis.")
        selected = []
        seen: set[str] = set()
        for item in requested_images:
            if not isinstance(item, dict):
                raise ValueError("Each selected image must be an object.")
            image_id = str(item.get("image_id", ""))
            artifacts = item.get("artifacts")
            if image_id in seen or image_id not in allowed:
                raise ValueError("The selected images have changed. Parse and generate a new plan.")
            if (
                not isinstance(artifacts, list) or not artifacts
                or any(not isinstance(key, str) for key in artifacts)
                or len(set(artifacts)) != len(artifacts)
                or not set(artifacts).issubset(allowed[image_id])
            ):
                raise ValueError("Plans may only include current artifacts marked Parse and use in AI.")
            seen.add(image_id)
            selected.append({"image_id": image_id, "artifacts": artifacts})
    if not selected:
        raise ValueError("No AI-enabled parsed artifacts are available. Run parsing first.")

    states = case.get("image_states") or {}
    csv_maps = case.get("image_artifact_csv_paths") or build_image_artifact_csv_paths(states)
    labels = {
        str(item.get("image_id", "")): str(item.get("label", ""))
        for item in case.get("images", []) if isinstance(item, dict)
    }
    images = []
    for item in selected:
        image_id = item["image_id"]
        state = states.get(image_id, {})
        metadata = dict(state.get("image_metadata") or {})
        metadata["os_type"] = str(state.get("os_type", metadata.get("os_type", "unknown")))
        csv_map = csv_maps.get(image_id, {})
        parsed_dir = str(state.get("csv_output_dir", "")).strip()
        if not parsed_dir:
            parsed_dir = str(Path(case["case_dir"]) / "images" / image_id / "parsed")
        images.append({
            "image_id": image_id,
            "label": labels.get(image_id) or metadata.get("hostname", image_id),
            "metadata": metadata,
            "artifact_keys": list(item["artifacts"]),
            "parsed_dir": parsed_dir,
            "artifact_csv_paths": dict(csv_map),
        })
    return images


def validate_reviewed_plan(
    case: dict[str, Any], submitted: Any, config: dict[str, Any],
    images: list[dict[str, Any]], prompt: str,
) -> dict[str, Any]:
    """Allow assignment/objective edits only to a server-issued current plan."""
    original = case.get("analysis_plan")
    if not isinstance(original, dict) or not isinstance(submitted, dict):
        raise ValueError("Generate and review an agent plan before starting analysis.")
    if submitted.get("plan_id") != original.get("plan_id"):
        raise ValueError("This plan is no longer current. Generate a new plan.")
    expected = copy.deepcopy(original)
    edits = submitted.get("tasks")
    if not isinstance(edits, list) or len(edits) != len(expected.get("tasks", [])):
        raise ValueError("The plan must retain every selected artifact task.")
    by_id = {item.get("task_id"): item for item in edits if isinstance(item, dict)}
    if len(by_id) != len(edits):
        raise ValueError("The plan contains invalid or duplicate tasks.")
    for task in expected["tasks"]:
        edit = by_id.get(task["task_id"])
        if edit is None:
            raise ValueError("The plan must retain every selected artifact task.")
        task["agent_id"] = edit.get("agent_id")
        task["objective"] = edit.get("objective")
    # Keep scope, model roster, coordinator, fingerprint and rationale server-owned.
    reordered = copy.deepcopy(submitted)
    reordered["tasks"] = [by_id[task["task_id"]] for task in expected["tasks"]]
    if reordered != expected:
        raise ValueError("Only the assigned agent and task objective may be edited. Generate a new plan for other changes.")
    return validate_agent_plan(
        expected, config, images, prompt, analysis_date_range=case_date_range(case),
    )


@agent_analysis_bp.post("/api/ollama/models")
def ollama_models() -> tuple:
    """Discover models on the configured Ollama machine without pulling any."""
    from ..ai_providers.ollama import discover_ollama_models, normalize_ollama_base_url

    payload = request.get_json(silent=True)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        return error_response("Request body must be a JSON object.")
    local = current_app.config.get("AIFT_CONFIG", {}).get("ai", {}).get("local", {})
    base_url = payload.get("base_url", local.get("base_url", "http://localhost:11434/v1"))
    if not isinstance(base_url, str):
        return error_response("Ollama endpoint must be an HTTP(S) URL.")
    try:
        from ..utils.privacy import local_only_enabled, require_loopback_endpoint
        if local_only_enabled(current_app.config.get("AIFT_CONFIG", {})):
            require_loopback_endpoint(base_url)
        endpoint = normalize_ollama_base_url(base_url)
        saved_endpoint = normalize_ollama_base_url(str(local.get("base_url", "http://localhost:11434/v1")))
        # Unsaved discovery targets must not receive another endpoint's key.
        api_key = str(local.get("api_key", "")) if endpoint == saved_endpoint else ""
        models = discover_ollama_models(base_url, api_key=api_key)
    except ValueError as exc:
        return error_response(str(exc), 400)
    except (AIProviderError, OSError) as exc:
        LOGGER.warning("Ollama model discovery failed: %s", exc)
        return error_response("Cannot reach Ollama at this endpoint. Check that Ollama is running and the server URL is correct; models can also be entered manually.", 502)
    return success_response({"models": models, "base_url": base_url})


@agent_analysis_bp.post("/api/cases/<case_id>/analysis-plan")
def generate_analysis_plan(case_id: str) -> tuple:
    """Reserve the case while the coordinator prepares a reviewable plan."""
    case = get_case(case_id)
    if case is None:
        return error_response(f"Case not found: {case_id}", 404)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return error_response("Request body must be a JSON object.")
    prompt = payload.get("prompt", "")
    if not isinstance(prompt, str) or len(prompt) > 100000:
        return error_response("Investigation prompt must be text of at most 100,000 characters.")
    prompt = prompt.strip()
    config = copy.deepcopy(current_app.config.get("AIFT_CONFIG", {}))
    if not config.get("ai", {}).get("multi_agent", {}).get("enabled"):
        return error_response("Enable the agent team in Settings before generating a plan.")
    with STATE_LOCK:
        if active_operations_for_case(case_id):
            return error_response("Wait for the current case operation to finish before planning.", 409)
        snapshot = copy.deepcopy({key: value for key, value in case.items() if key != "audit"})
        try:
            images = case_analysis_images(snapshot, payload.get("images"))
        except ValueError as exc:
            return error_response(str(exc), 400)
        progress = new_progress(status="running")
        progress["operation"] = "planning"
        ANALYSIS_PROGRESS[case_id] = progress
        case.pop("analysis_plan", None)
    cancel_check = progress["cancel_event"].is_set
    try:
        plan = create_agent_plan(
            config, images, prompt, audit_logger=case.get("audit"),
            cancel_check=cancel_check, analysis_date_range=case_date_range(snapshot),
        )
        if cancel_check():
            raise AnalysisCancelledError("Planning cancelled.")
        with STATE_LOCK:
            # Configuration can change while the coordinator is running.
            current_config = current_app.config.get("AIFT_CONFIG", {})
            validate_agent_plan(
                plan, current_config, case_analysis_images(case, payload.get("images")),
                prompt, analysis_date_range=case_date_range(case),
            )
            case["analysis_plan"] = copy.deepcopy(plan)
        return success_response({"plan": plan})
    except AnalysisCancelledError:
        return error_response("Planning cancelled.", 409)
    except ValueError as exc:
        return error_response(str(exc), 400)
    except AIProviderError as exc:
        LOGGER.warning("Coordinator planning failed for %s: %s", case_id, exc)
        return error_response("The coordinator could not produce a valid plan. Check its model and provider settings, then retry.", 502)
    except Exception:
        LOGGER.exception("Unexpected planning failure for case %s", case_id)
        return error_response("Unable to generate the agent plan. Check the case log and retry.", 500)
    finally:
        with STATE_LOCK:
            if ANALYSIS_PROGRESS.get(case_id) is progress:
                ANALYSIS_PROGRESS[case_id] = new_progress()


@agent_analysis_bp.post("/api/cases/<case_id>/analysis-plan/cancel")
def cancel_analysis_plan(case_id: str) -> tuple:
    if get_case(case_id) is None:
        return error_response(f"Case not found: {case_id}", 404)
    with STATE_LOCK:
        progress = ANALYSIS_PROGRESS.get(case_id, {})
        if progress.get("operation") != "planning":
            return error_response("No plan is being generated.", 409)
        cancel_progress(ANALYSIS_PROGRESS, case_id, "planning_cancel_requested")
    return success_response({"status": "cancelling"})

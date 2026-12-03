"""Bounded parallel execution of reviewed artifact assignments.

Every task owns an analyzer, provider, token budget and image scope. The
coordinator only begins synthesis after all workers stop writing outputs.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from copy import deepcopy
import threading
from typing import Any

from app.ai_providers import AIProviderError

from .agent_config import config_for_agent, team_config
from .agent_planner import create_agent_plan, validate_agent_plan
from .cancellation import AnalysisCancelledError, cancellation_requested, raise_if_cancelled
from .multi_image import (
    _image_os_type, _normalize_image_descriptors, _register_image_csv_paths,
    summarize_image_results,
)
from .utils import build_scoped_artifact_stem, emit_analysis_progress


def run_multi_agent_analysis(
    analyzer: Any,
    images: list[dict[str, Any]],
    investigation_context: str,
    progress_callback: Any = None,
    cancel_check: Any = None,
    analysis_date_range: tuple[str, str] | None = None,
    execution_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a validated plan and return the existing canonical result shape."""
    from .core import ForensicAnalyzer

    normalized_images = _normalize_image_descriptors(images)
    progress_lock = threading.RLock()
    stop_event = threading.Event()

    def cancelled() -> bool:
        return stop_event.is_set() or cancellation_requested(cancel_check)

    def emit(key: str, status: str, payload: dict[str, Any]) -> None:
        if progress_callback is not None:
            with progress_lock:
                emit_analysis_progress(progress_callback, key, status, payload)

    raise_if_cancelled(cancelled)
    if execution_plan is None:
        emit("agent_plan", "agent_task", {"type": "agent_task", "phase": "planning", "status": "running"})
        plan = create_agent_plan(
            analyzer.config, images, investigation_context,
            audit_logger=analyzer.audit_logger, cancel_check=cancelled,
            analysis_date_range=analysis_date_range,
        )
        emit("agent_plan", "agent_task", {"type": "agent_task", "phase": "planning", "status": "complete", "plan_id": plan["plan_id"]})
    else:
        plan = validate_agent_plan(
            execution_plan, analyzer.config, images, investigation_context,
            analysis_date_range=analysis_date_range,
        )
    raise_if_cancelled(cancelled)
    team = team_config(analyzer.config)
    max_parallel = int(team.get("max_parallel_agents", 2))
    agents = {agent["id"]: agent for agent in plan["agents"]}
    by_image = {image["image_id"]: image for image in normalized_images}
    analyzer._audit_log("agent_plan_executed", {
        "plan_id": plan["plan_id"], "fingerprint": plan["fingerprint"],
        "tasks": plan["tasks"], "coordinator": plan["coordinator"], "max_parallel_agents": max_parallel,
    })

    def execute(task: dict[str, Any]) -> dict[str, Any]:
        raise_if_cancelled(cancelled)
        agent = agents[task["agent_id"]]
        image = by_image[task["image_id"]]
        image_id = image["image_id"]
        scope_id = str(image.get("_analysis_scope_id") or image_id)
        key = task["artifact_key"]
        attribution = {
            "task_id": task["task_id"], "agent_id": agent["id"], "agent_name": agent["name"],
            "provider": agent["provider"], "model": agent["model"], "task_objective": task["objective"],
        }
        identity = {
            **attribution, "image_id": image_id, "image_label": image["label"],
            "artifact_key": key, "artifact_name": task["artifact_name"],
            "scoped_artifact_key": build_scoped_artifact_stem(scope_id, key),
        }

        def worker_progress(artifact_key: str, status: str, payload: dict[str, Any]) -> None:
            emit(artifact_key, status, {**payload, **identity})

        emit(key, "agent_task", {**identity, "type": "agent_task", "phase": "worker", "status": "running"})
        analyzer._audit_log("agent_task_started", {"plan_id": plan["plan_id"], **identity})
        try:
            worker_config = config_for_agent(analyzer.config, agent)
            metadata = dict(image.get("metadata") or {})
            os_type = _image_os_type(image, metadata)
            worker = ForensicAnalyzer(
                case_dir=analyzer.case_dir, config=worker_config,
                audit_logger=analyzer.audit_logger, prompts_dir=analyzer.prompts_dir, os_type=os_type,
            )
            worker._host_metadata = metadata
            worker._analysis_scope_id = scope_id
            worker.analysis_date_range = analysis_date_range
            _register_image_csv_paths(
                worker, [key], str(image.get("parsed_dir", "")), image.get("artifact_csv_paths"),
            )
            context = (
                f"System: {image['label']}\n\n{investigation_context}\n\n"
                f"Assigned artifact task ({task['task_id']}):\n{task['objective']}\n\n"
                "Address this task using the supplied artifact evidence. Preserve exact source citations, "
                "alternative explanations and data gaps. Do not claim other workers' tasks are complete."
            )
            result = worker.analyze_artifact(
                key, context, progress_callback=worker_progress, cancel_check=cancelled,
            )
            raise_if_cancelled(cancelled)
        except AnalysisCancelledError:
            raise
        except Exception as error:
            result = {
                "artifact_key": key, "artifact_name": task["artifact_name"],
                "analysis": "Analysis unavailable; recorded as a data gap.",
                "status": "failed", "error": str(error), "analysis_available": False,
            }
        result = {**result, **attribution}
        result.setdefault("scoped_artifact_key", identity["scoped_artifact_key"])
        status = "failed" if result.get("status") in {"failed", "error", "cancelled"} or result.get("analysis_available") is False else "complete"
        analyzer._audit_log("agent_task_completed", {
            "plan_id": plan["plan_id"], **identity, "status": status, "error": result.get("error"),
        })
        emit(key, "agent_task", {**identity, "type": "agent_task", "phase": "worker", "status": status, "error": result.get("error")})
        emit(key, "complete", {**result, "image_id": image_id, "image_label": image["label"]})
        return result

    results: dict[str, dict[str, Any]] = {}
    executor = ThreadPoolExecutor(max_workers=max_parallel, thread_name_prefix="aift-agent")
    futures = {}
    try:
        for task in plan["tasks"]:
            raise_if_cancelled(cancelled)
            # Context variables (including the application's active case log
            # ID) do not propagate into executor threads automatically. Each
            # concurrent task must own a separate Context instance.
            futures[executor.submit(copy_context().run, execute, deepcopy(task))] = task["task_id"]
        pending = set(futures)
        while pending:
            raise_if_cancelled(cancelled)
            done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in done:
                results[futures[future]] = future.result()
        raise_if_cancelled(cancelled)
    except BaseException:
        stop_event.set()
        for future in futures:
            future.cancel()
        if cancellation_requested(cancel_check):
            analyzer._audit_log("agent_execution_cancelled", {"plan_id": plan["plan_id"]})
        raise
    finally:
        # Waiting here is intentional: callers can purge a cancelled run's
        # files only after no worker is still writing a CSV or prompt.
        executor.shutdown(wait=True, cancel_futures=True)

    failed_tasks = [
        task for task in plan["tasks"]
        if results[task["task_id"]].get("analysis_available") is False
        or results[task["task_id"]].get("status") in {"failed", "error", "cancelled"}
    ]
    if len(failed_tasks) == len(plan["tasks"]):
        message = "All assigned analysis agents failed. No usable artifact findings are available for coordinator synthesis; review the task errors and retry."
        analyzer._audit_log("analysis_completed", {"status": "failed", "multi_agent": True, "plan_id": plan["plan_id"], "error": message})
        emit("agent_synthesis", "agent_task", {"type": "agent_task", "phase": "synthesis", "status": "failed", "error": message})
        raise AIProviderError(message)

    task_lookup = {(task["image_id"], task["artifact_key"]): task["task_id"] for task in plan["tasks"]}
    image_results = {}
    for image in normalized_images:
        image_id = image["image_id"]
        image_results[image_id] = {
            "label": image["label"], "metadata": dict(image.get("metadata") or {}),
            "analysis_scope_id": image.get("_analysis_scope_id", image_id), "summary": "",
            "per_artifact": [results[task_lookup[(image_id, str(key))]] for key in image.get("artifact_keys", [])],
        }
    emit("agent_synthesis", "agent_task", {
        "type": "agent_task", "phase": "synthesis", "status": "running",
        "agent_id": plan["coordinator"]["id"], "agent_name": plan["coordinator"]["name"],
        "model": plan["coordinator"]["model"],
    })
    output = summarize_image_results(
        analyzer, normalized_images, image_results, investigation_context,
        progress_callback=progress_callback, cancel_check=cancelled,
    )
    synthesis_failed = (
        output.get("cross_image_summary_status") == "failed"
        or any(image.get("summary_status") == "failed" for image in output["images"].values())
    )
    output["multi_agent"] = {
        "plan": plan, "coordinator": plan["coordinator"], "agents": plan["agents"],
        "max_parallel_agents": max_parallel,
        "synthesis_status": "failed" if synthesis_failed else "success",
        "completed_tasks": len(plan["tasks"]) - len(failed_tasks),
        "failed_tasks": len(failed_tasks),
    }
    if failed_tasks:
        output.setdefault("processing_warnings", []).extend({
            "type": "agent_task_failed", "image_id": task["image_id"],
            "artifact_key": task["artifact_key"], "agent_id": task["agent_id"],
            "message": f"{task['image_label']}: {task['artifact_name']} could not be analyzed by {agents[task['agent_id']]['name']}; this is a data gap in the coordinator findings.",
        } for task in failed_tasks)
    emit("agent_synthesis", "agent_task", {
        "type": "agent_task", "phase": "synthesis", "status": "failed" if synthesis_failed else "complete",
        "agent_id": plan["coordinator"]["id"], "agent_name": plan["coordinator"]["name"],
        "model": plan["coordinator"]["model"],
    })
    return output

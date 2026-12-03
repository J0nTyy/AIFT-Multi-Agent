"""Behavioral contracts for reviewed plans and isolated parallel workers."""

from __future__ import annotations

from copy import deepcopy
import json
import logging
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from app.analyzer import agent_planner, core
from app.analyzer.agent_config import config_for_agent, coordinator_config, validate_agent_config
from app.analyzer.agent_planner import create_agent_plan, validate_agent_plan
from app.analyzer.cancellation import AnalysisCancelledError
from app.analyzer.multi_agent import run_multi_agent_analysis


@pytest.fixture
def config():
    return {
        "ai": {
            "provider": "claude",
            "claude": {"api_key": "secret-claude", "model": "original-claude"},
            "openai": {"api_key": "secret-openai", "model": "original-openai"},
            "local": {"base_url": "http://127.0.0.1:11434/v1", "api_key": "local-secret", "model": "original-local"},
            "multi_agent": {
                "enabled": True, "max_parallel_agents": 2,
                "coordinator": {"id": "coordinator", "name": "Coordinator", "provider": "local", "model": "coordinator-model", "context_window": 32768},
                "agents": [
                    {"id": "windows", "name": "Windows worker", "provider": "openai", "model": "windows-model", "context_window": 32768, "capabilities": "Windows execution and persistence"},
                    {"id": "linux", "name": "Linux worker", "provider": "local", "model": "linux-model", "context_window": 65536, "capabilities": "Linux authentication and shell activity"},
                ],
            },
        },
        "analysis": {"ai_max_tokens": 128000, "artifact_deduplication_enabled": False},
    }


@pytest.fixture
def images(tmp_path):
    result = []
    for image_id, os_type, artifact in (("win", "windows", "amcache"), ("lin", "linux", "bash_history")):
        parsed = tmp_path / "images" / image_id / "parsed"
        parsed.mkdir(parents=True)
        csv_path = parsed / f"{artifact}.csv"
        csv_path.write_text("ts,path,command,username\n2026-01-01T00:00:00Z,C:/sample.exe,whoami,tester\n", encoding="utf-8")
        result.append({
            "image_id": image_id, "label": image_id.upper(), "metadata": {"os_type": os_type, "hostname": image_id},
            "artifact_keys": [artifact], "parsed_dir": str(parsed), "artifact_csv_paths": {artifact: str(csv_path)},
        })
    return result


def reviewed_plan(config, images, prompt="Find persistence", dates=None):
    basis = agent_planner._plan_basis(config, images, prompt, dates)
    return {
        **basis, "plan_id": "reviewed-plan", "summary": "Review execution and persistence.",
        "tasks": [{**item, "agent_id": "windows" if item["image_id"] == "win" else "linux", "objective": f"Investigate {item['artifact_name']} with source citations.", "reason": "Relevant capability"} for item in basis["scope"]],
    }


def test_model_configuration_is_isolated_and_inherits_credentials(config):
    original = deepcopy(config)
    coordinator = coordinator_config(config)
    worker = config_for_agent(config, config["ai"]["multi_agent"]["agents"][0])
    assert config == original
    assert coordinator["ai"]["provider"] == "local"
    assert coordinator["ai"]["local"]["model"] == "coordinator-model"
    assert coordinator["ai"]["local"]["transport"] == "ollama"
    assert coordinator["ai"]["local"]["context_window"] == 32768
    assert coordinator["ai"]["multi_agent"]["enabled"] is True
    assert worker["ai"]["openai"]["api_key"] == "secret-openai"
    assert worker["ai"]["openai"]["model"] == "windows-model"
    assert worker["ai"]["provider"] == "openai"
    assert worker["ai"]["multi_agent"]["enabled"] is False
    assert worker["analysis"]["ai_max_tokens"] == 32768
    assert worker["analysis"]["ai_response_max_tokens"] < 32768


def test_config_rejects_invalid_enabled_roster_but_accepts_disabled_drafts(config):
    draft = {"ai": {"multi_agent": {"enabled": False, "coordinator": {"id": "", "model": ""}, "agents": []}}}
    assert validate_agent_config(draft) == []
    config["ai"]["multi_agent"]["max_parallel_agents"] = 9
    config["ai"]["multi_agent"]["agents"][1]["id"] = "windows"
    errors = validate_agent_config(config)
    assert any("between 1 and 4" in error for error in errors)
    assert any("duplicated" in error for error in errors)


@pytest.mark.parametrize("section", ["provider", "analysis"])
def test_malformed_settings_have_validation_errors(config, section):
    if section == "provider":
        config["ai"]["local"] = []
    else:
        config["analysis"] = []
    assert validate_agent_config(config)
    with pytest.raises(ValueError, match="must be an object"):
        coordinator_config(config)


def test_review_can_edit_assignment_and_objective_without_changing_scope(config, images):
    plan = reviewed_plan(config, images)
    plan["tasks"][0]["agent_id"] = "windows"
    plan["tasks"][0]["objective"] = "Check this user's shell commands."
    validated = validate_agent_plan(plan, coordinator_config(config), images, "Find persistence")
    assert validated["tasks"][0]["objective"] == "Check this user's shell commands."
    assert "secret-" not in json.dumps(validated)
    assert "local-secret" not in json.dumps(validated)


@pytest.mark.parametrize("mutation", ["unknown_agent", "duplicate", "missing", "changed_identity", "empty_objective"])
def test_plan_requires_complete_valid_assignments(config, images, mutation):
    plan = reviewed_plan(config, images)
    if mutation == "unknown_agent":
        plan["tasks"][0]["agent_id"] = "invented"
    elif mutation == "duplicate":
        plan["tasks"][1] = deepcopy(plan["tasks"][0])
    elif mutation == "missing":
        plan["tasks"].pop()
    elif mutation == "changed_identity":
        plan["tasks"][0]["image_id"] = "other-host"
    else:
        plan["tasks"][0]["objective"] = " "
    with pytest.raises(ValueError):
        validate_agent_plan(plan, config, images, "Find persistence")


@pytest.mark.parametrize("change", ["prompt", "csv", "dates", "capabilities", "selection", "endpoint"])
def test_plan_fingerprint_rejects_changed_inputs(config, images, change):
    dates = ("2026-01-01", "2026-01-02")
    plan = reviewed_plan(config, images, dates=dates)
    prompt = "Find persistence"
    if change == "prompt":
        prompt = "Find credential theft"
    elif change == "csv":
        path = Path(images[0]["artifact_csv_paths"]["amcache"])
        path.write_text(path.read_text() + "2026-01-02,x,y,z\n")
    elif change == "dates":
        dates = ("2026-01-01", "2026-02-01")
    elif change == "capabilities":
        config["ai"]["multi_agent"]["agents"][0]["capabilities"] = "Updated capabilities"
    elif change == "selection":
        images[0]["artifact_keys"].append("runkeys")
    else:
        config["ai"]["local"]["base_url"] = "http://another-machine:11434/v1"
    with pytest.raises(ValueError, match="stale"):
        validate_agent_plan(plan, config, images, prompt, dates)


def test_planner_repairs_once_without_sending_csv_contents(config, images, monkeypatch):
    calls = []

    class PlannerProvider:
        def get_model_info(self):
            return {"provider": "local", "model": "coordinator-model"}

        def analyze(self, system_prompt, user_prompt, max_tokens):
            calls.append(user_prompt)
            if len(calls) == 1:
                return '{"summary":"Bad plan","tasks":[]}'
            scope = reviewed_plan(config, images)["tasks"]
            return "```json\n" + json.dumps({"summary": "Corrected plan", "tasks": [{key: task[key] for key in ("task_id", "agent_id", "objective", "reason")} for task in scope]}) + "\n```"

    monkeypatch.setattr(agent_planner, "create_provider", lambda settings: PlannerProvider())
    plan = create_agent_plan(config, images, "Find persistence")
    assert len(calls) == 2
    assert len(plan["tasks"]) == 2
    assert all("C:/sample.exe" not in prompt for prompt in calls)
    assert "Windows execution and persistence" in calls[0]
    assert "secret-openai" not in calls[0]


def test_planner_never_falls_back_to_invented_assignments(config, images, monkeypatch):
    calls = []
    provider = SimpleNamespace(get_model_info=lambda: {"provider": "local", "model": "coordinator-model"},
                               analyze=lambda *args, **kwargs: calls.append(1) or "not JSON")
    monkeypatch.setattr(agent_planner, "create_provider", lambda settings: provider)
    with pytest.raises(ValueError, match="one repair"):
        create_agent_plan(config, images, "Find persistence")
    assert len(calls) == 2


class RecordingProvider:
    def __init__(self, settings, records, barrier=None):
        self.settings = settings
        self.provider = settings["ai"]["provider"]
        self.model = settings["ai"][self.provider]["model"]
        self.records = records
        self.barrier = barrier

    def get_model_info(self):
        return {"provider": self.provider, "model": self.model}

    def analyze(self, system_prompt, user_prompt, max_tokens):
        self.records.append({"model": self.model, "prompt": user_prompt, "settings": deepcopy(self.settings), "thread": threading.get_ident()})
        if self.barrier is not None and self.model != "coordinator-model":
            self.barrier.wait(timeout=10)
        return "Supported finding at row 1."


def test_parallel_workers_are_isolated_and_coordinator_summarizes(config, images, tmp_path, monkeypatch):
    records = []
    barrier = threading.Barrier(2)
    monkeypatch.setattr(core, "create_provider", lambda settings: RecordingProvider(settings, records, barrier))
    analyzer = core.ForensicAnalyzer(case_dir=tmp_path, config=config)
    events = []
    output = analyzer.run_multi_image_analysis(images, "Find persistence", execution_plan=reviewed_plan(config, images), progress_callback=lambda *event: events.append(event))
    worker_records = [record for record in records if record["model"] != "coordinator-model"]
    assert {record["thread"] for record in worker_records}.__len__() == 2
    assert {record["settings"]["analysis"]["ai_max_tokens"] for record in worker_records} == {32768, 65536}
    assert all(record["settings"]["ai"]["multi_agent"]["enabled"] is False for record in worker_records)
    assert len([record for record in records if record["model"] == "coordinator-model"]) == 3
    assert output["images"]["win"]["per_artifact"][0]["model"] == "windows-model"
    assert output["images"]["lin"]["per_artifact"][0]["agent_id"] == "linux"
    assert output["multi_agent"]["completed_tasks"] == 2
    assert output["multi_agent"]["failed_tasks"] == 0
    assert any(event[1] == "agent_task" and event[2]["status"] == "running" for event in events)
    assert len(list(tmp_path.glob("images/*/parsed_deduplicated/*.csv"))) == 2
    assert not (tmp_path / "parsed_deduplicated").exists()
    assert "secret-openai" not in json.dumps(output)


def test_worker_failure_is_explicit_without_changing_assignment(config, images, tmp_path, monkeypatch):
    monkeypatch.setattr(core, "create_provider", lambda settings: RecordingProvider(settings, []))
    original = core.ForensicAnalyzer.analyze_artifact

    def analyze(self, *args, **kwargs):
        if self.model_info["model"] == "linux-model":
            raise RuntimeError("Worker endpoint unavailable")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(core.ForensicAnalyzer, "analyze_artifact", analyze)
    analyzer = core.ForensicAnalyzer(case_dir=tmp_path, config=config)
    output = analyzer.run_multi_image_analysis(images, "Find persistence", execution_plan=reviewed_plan(config, images))
    failed = output["images"]["lin"]["per_artifact"][0]
    assert failed["status"] == "failed"
    assert failed["analysis_available"] is False
    assert failed["agent_id"] == "linux"
    assert "endpoint unavailable" in failed["error"]
    assert output["multi_agent"]["failed_tasks"] == 1
    assert output["processing_warnings"][0]["type"] == "agent_task_failed"
    assert output["processing_warnings"][0]["image_id"] == "lin"


def test_all_worker_failures_stop_before_coordinator_synthesis(config, images, tmp_path, monkeypatch):
    from app.ai_providers import AIProviderError

    calls = []
    monkeypatch.setattr(core, "create_provider", lambda settings: RecordingProvider(settings, calls))
    monkeypatch.setattr(core.ForensicAnalyzer, "analyze_artifact", lambda *args, **kwargs: {
        "status": "failed", "analysis_available": False, "error": "Endpoint unavailable", "analysis": "",
    })
    analyzer = core.ForensicAnalyzer(case_dir=tmp_path, config=config)
    with pytest.raises(AIProviderError, match="All assigned analysis agents failed"):
        analyzer.run_multi_image_analysis(images, "Find persistence", execution_plan=reviewed_plan(config, images))
    assert calls == []


def test_workers_inherit_case_application_log_context(config, images, tmp_path, monkeypatch):
    from app.logging.case_logging import case_log_context, register_case_log_handler, unregister_case_log_handler

    monkeypatch.setattr(core, "create_provider", lambda settings: RecordingProvider(settings, []))
    original = core.ForensicAnalyzer.analyze_artifact

    def analyze(self, *args, **kwargs):
        logging.getLogger("app.test_worker").warning("worker diagnostic %s", self.model_info["model"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(core.ForensicAnalyzer, "analyze_artifact", analyze)
    register_case_log_handler("test-agent-case", tmp_path)
    try:
        with case_log_context("test-agent-case"):
            analyzer = core.ForensicAnalyzer(case_dir=tmp_path, config=config)
            analyzer.run_multi_image_analysis(images, "Find persistence", execution_plan=reviewed_plan(config, images))
        contents = (tmp_path / "logs" / "application.log").read_text(encoding="utf-8")
        assert "worker diagnostic windows-model" in contents
        assert "worker diagnostic linux-model" in contents
    finally:
        unregister_case_log_handler("test-agent-case")


def test_cancel_waits_for_running_workers_before_returning(config, images, tmp_path, monkeypatch):
    cancel = threading.Event()
    entered = threading.Barrier(2)
    finished = []
    monkeypatch.setattr(core, "create_provider", lambda settings: RecordingProvider(settings, []))

    def analyze(self, *args, **kwargs):
        entered.wait(timeout=10)
        cancel.set()
        try:
            from app.analyzer.cancellation import raise_if_cancelled
            raise_if_cancelled(kwargs["cancel_check"])
        finally:
            finished.append(self.model_info["model"])

    monkeypatch.setattr(core.ForensicAnalyzer, "analyze_artifact", analyze)
    analyzer = core.ForensicAnalyzer(case_dir=tmp_path, config=config)
    with pytest.raises(AnalysisCancelledError):
        analyzer.run_multi_image_analysis(images, "Find persistence", execution_plan=reviewed_plan(config, images), cancel_check=cancel)
    assert set(finished) == {"windows-model", "linux-model"}


def test_pre_cancelled_plan_does_not_create_provider(config, images, monkeypatch):
    monkeypatch.setattr(agent_planner, "create_provider", lambda settings: pytest.fail("Provider must not be created"))
    with pytest.raises(AnalysisCancelledError):
        create_agent_plan(config, images, "Find persistence", cancel_check=lambda: True)


def test_planner_midstream_cancel_closes_native_provider_stream(config, images, monkeypatch):
    from app.ai_providers.ollama_provider import OllamaProvider

    cancel = threading.Event()
    closed = []
    provider = OllamaProvider(base_url="http://localhost:11434", model="coordinator-model", context_window=32768)

    def chunks(*args, **kwargs):
        try:
            cancel.set()
            yield '{"summary":"unfinished'
            pytest.fail("Planning must stop at the cancellation-aware progress callback")
        finally:
            closed.append(True)

    monkeypatch.setattr(provider, "analyze_stream", chunks)
    monkeypatch.setattr(agent_planner, "create_provider", lambda settings: provider)
    with pytest.raises(AnalysisCancelledError):
        create_agent_plan(config, images, "Find persistence", cancel_check=cancel)
    assert closed == [True]

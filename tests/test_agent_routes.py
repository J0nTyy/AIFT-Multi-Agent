"""Plan review, source binding, progress and exported agent provenance."""

import json
from unittest.mock import patch

import pytest

from app import create_app
from app.analyzer.cancellation import AnalysisCancelledError
from app.automation.json_export import _build_artifact_entry, export_json_report
from app.reporter.generator import ReportGenerator
from app.reporter.normalization import normalize_per_artifact_findings
from app.routes import agent_analysis, analysis, state, tasks
from app.utils.config import get_default_config
from tests.conftest import FakeAuditLogger, ImmediateThread


class PlannerProvider:
    def get_model_info(self):
        return {"provider": "local", "model": "coordinator-test"}

    def analyze(self, _system, prompt, max_tokens=4096):
        data = json.loads(prompt)
        return json.dumps({"summary": "Review persistence", "tasks": [
            {"task_id": item["task_id"], "agent_id": "worker-a",
             "objective": "Find evidence of persistence", "reason": "Registry analysis"}
            for item in data["artifacts"]
        ]})


@pytest.fixture
def case_client(tmp_path):
    config = get_default_config()
    config["ai"]["multi_agent"] = {
        "enabled": True, "max_parallel_agents": 2,
        "coordinator": {"id": "coordinator", "name": "Coordinator", "provider": "local",
                        "model": "coordinator-test", "context_window": 32768},
        "agents": [
            {"id": key, "name": key, "provider": "local", "model": model,
             "context_window": 8192, "capabilities": "Windows persistence"}
            for key, model in (("worker-a", "qwen-test"), ("worker-b", "dolphin-test"))
        ],
    }
    app = create_app(config=config)
    app.testing = True
    client = app.test_client()
    client.environ_base["HTTP_X_CSRF_TOKEN"] = app.config["CSRF_TOKEN"]
    case_dir = tmp_path / "case"
    parsed_dir = case_dir / "images" / "image-1" / "parsed"
    parsed_dir.mkdir(parents=True)
    csv = parsed_dir / "runkeys.csv"
    csv.write_text("name,value\nRun,test.exe\n", encoding="utf-8")
    case = {
        "case_id": "case", "case_dir": case_dir, "case_name": "Test case",
        "status": "parsed", "audit": FakeAuditLogger(), "analysis_results": {},
        "images": [{"image_id": "image-1", "label": "Host one"}],
        "image_states": {"image-1": {
            "analysis_artifacts": ["runkeys"], "artifact_options": [
                {"artifact_key": "runkeys", "mode": "parse_and_ai"}],
            "image_metadata": {"hostname": "Host one", "os_type": "windows"},
            "os_type": "windows", "csv_output_dir": str(parsed_dir),
        }},
        "image_artifact_csv_paths": {"image-1": {"runkeys": str(csv)}},
    }
    for store in (state.CASE_STATES, state.ANALYSIS_PROGRESS, state.PARSE_PROGRESS, state.CHAT_PROGRESS):
        store.clear()
    state.CASE_STATES["case"] = case
    with patch("app.analyzer.agent_planner.create_provider", return_value=PlannerProvider()):
        yield client, app, case, csv
    for store in (state.CASE_STATES, state.ANALYSIS_PROGRESS, state.PARSE_PROGRESS, state.CHAT_PROGRESS):
        store.clear()


def make_plan(client):
    response = client.post("/api/cases/case/analysis-plan", json={"prompt": "Investigate persistence"})
    assert response.status_code == 200, response.get_json()
    return response.get_json()["plan"]


def test_plan_requires_csrf_and_current_ai_selection(case_client):
    client, app, case, _ = case_client
    assert app.test_client().post("/api/cases/case/analysis-plan", json={}).status_code == 403
    case["image_states"]["image-1"]["analysis_artifacts"] = []
    case["image_states"]["image-1"]["artifact_options"][0]["mode"] = "parse_only"
    response = client.post("/api/cases/case/analysis-plan", json={"images": [
        {"image_id": "image-1", "artifacts": ["runkeys"]}]})
    assert response.status_code == 400


def test_review_edits_reach_execution_without_regenerating_plan(case_client):
    client, _app, case, _ = case_client
    plan = make_plan(client)
    assert case["status"] == "parsed"
    assert not case["analysis_results"]
    plan["tasks"][0]["agent_id"] = "worker-b"
    plan["tasks"][0]["objective"] = "Check this registry evidence against the reported IOC."
    with patch.object(analysis.threading, "Thread", ImmediateThread), patch.object(
        analysis, "run_multi_image_analysis_task"
    ) as worker, patch.object(agent_analysis, "create_agent_plan") as planner:
        response = client.post("/api/cases/case/analyze", json={
            "prompt": "Investigate persistence", "execution_plan": plan})
    assert response.status_code == 202, response.get_json()
    planner.assert_not_called()
    submitted = worker.call_args.args[3]["_execution_plan"]
    assert submitted["tasks"][0]["agent_id"] == "worker-b"
    assert submitted["tasks"][0]["objective"] == plan["tasks"][0]["objective"]


@pytest.mark.parametrize("change", ["prompt", "csv", "date", "model", "selection", "plan_id", "scope", "rationale"])
def test_execution_rejects_stale_or_tampered_plan(case_client, change):
    client, app, case, csv = case_client
    plan = make_plan(client)
    prompt = "Investigate persistence"
    if change == "prompt":
        prompt = "Investigate exfiltration"
    elif change == "csv":
        csv.write_text("name,value\nRun,changed-evidence.exe\n", encoding="utf-8")
    elif change == "date":
        case["analysis_date_range"] = {"start_date": "2026-01-01", "end_date": "2026-01-02"}
    elif change == "model":
        app.config["AIFT_CONFIG"]["ai"]["multi_agent"]["agents"][0]["model"] = "changed-model"
    elif change == "selection":
        case["image_states"]["image-1"]["analysis_artifacts"] = []
        case["image_states"]["image-1"]["artifact_options"][0]["mode"] = "parse_only"
    elif change == "plan_id":
        plan["plan_id"] = "forged"
    elif change == "scope":
        plan["tasks"][0]["image_id"] = "other-image"
    else:
        plan["tasks"][0]["reason"] = "edited protected rationale"
    with patch.object(analysis.threading, "Thread") as thread:
        response = client.post("/api/cases/case/analyze", json={"prompt": prompt, "execution_plan": plan})
    assert response.status_code in (400, 409), response.get_json()
    thread.assert_not_called()
    assert case["status"] == "parsed"


def test_requires_review_and_rejects_disabled_team(case_client):
    client, app, _, _ = case_client
    assert client.post("/api/cases/case/analyze", json={"prompt": "x"}).status_code == 409
    plan = make_plan(client)
    app.config["AIFT_CONFIG"]["ai"]["multi_agent"]["enabled"] = False
    assert client.post("/api/cases/case/analyze", json={"execution_plan": plan}).status_code == 409


def test_planning_interlocks_execution_and_cancel_releases_case(case_client):
    client, _, case, _ = case_client

    def blocked_plan(*_args, **_kwargs):
        assert state.active_operations_for_case("case")
        assert client.post("/api/cases/case/analyze", json={}).status_code == 409
        assert client.post("/api/cases/case/analysis-plan/cancel").status_code == 200
        assert state.ANALYSIS_PROGRESS["case"]["cancel_event"].is_set()
        raise AnalysisCancelledError("cancelled")

    with patch.object(agent_analysis, "create_agent_plan", side_effect=blocked_plan):
        response = client.post("/api/cases/case/analysis-plan", json={"prompt": "test"})
    assert response.status_code == 409
    assert not state.active_operations_for_case("case")
    assert case["status"] == "parsed"
    assert "analysis_plan" not in case


def test_progress_keeps_task_attribution_for_single_image():
    state.ANALYSIS_PROGRESS["progress-case"] = state.new_progress("running")
    callback = tasks._make_analysis_progress_callback("progress-case", include_image_context=False)
    callback("runkeys", "agent_task", {"task_id": "task-one", "image_id": "image-1",
             "agent_name": "Registry specialist", "status": "running", "model": "qwen-test"})
    event = state.ANALYSIS_PROGRESS.pop("progress-case")["events"][0]
    assert event["type"] == "agent_task"
    assert event["task_id"] == "task-one"
    assert event["image_id"] == "image-1"


def test_model_discovery_failure_is_actionable(case_client):
    client, _, _, _ = case_client
    from app.ai_providers import AIProviderError
    with patch("app.ai_providers.ollama.discover_ollama_models", side_effect=AIProviderError("offline")):
        response = client.post("/api/ollama/models", json={})
    assert response.status_code == 502
    assert "manually" in response.get_json()["error"]


def test_discovery_override_does_not_forward_saved_credentials(case_client):
    client, app, _, _ = case_client
    app.config["AIFT_CONFIG"]["ai"]["local"]["api_key"] = "saved-private-key"
    with patch("app.ai_providers.ollama.discover_ollama_models", return_value=[]) as discover:
        response = client.post("/api/ollama/models", json={"base_url": "http://another-server:11434/v1"})
        assert response.status_code == 200
        assert discover.call_args.kwargs["api_key"] == ""
        client.post("/api/ollama/models", json={})
        assert discover.call_args.kwargs["api_key"] == "saved-private-key"


def test_agent_provenance_survives_report_normalization_and_html(case_client, tmp_path):
    client, _, _, _ = case_client
    plan = make_plan(client)
    finding = {"artifact_key": "runkeys", "artifact_name": "Run keys", "analysis": "A supported lead.",
               "agent_id": "worker-a", "agent_name": "Registry specialist", "model": "qwen-test",
               "provider": "local", "task_id": "task-one", "task_objective": "Check <script> evidence."}
    output = {"case_id": "case", "images": {"image-1": {"label": "Host one", "per_artifact": [finding], "summary": "Summary"}},
              "model_info": {"provider": "local", "model": "coordinator-test"},
              "multi_agent": {"plan": plan, "agents": plan["agents"], "coordinator": plan["coordinator"], "max_parallel_agents": 2}}
    entry = _build_artifact_entry(normalize_per_artifact_findings(output["images"]["image-1"])[0])
    assert entry["agent_name"] == "Registry specialist"
    assert entry["task_objective"] == finding["task_objective"]
    report = ReportGenerator(cases_root=tmp_path).generate(output, {"image-1": {}}, {"image-1": {}}, "Prompt", [])
    html = report.read_text(encoding="utf-8")
    assert "Analysis Team" in html and "Registry specialist" in html and "qwen-test" in html
    assert "Check &lt;script&gt; evidence." in html
    json_path = export_json_report(
        "case", "Test case", output, {"image-1": {}}, {"image-1": {}},
        "Prompt", [], tmp_path / "team-report.json",
    )
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    assert exported["analysis"]["multi_agent"]["plan"] == plan
    assert exported["analysis"]["images"]["image-1"]["artifacts"][0]["agent_id"] == "worker-a"

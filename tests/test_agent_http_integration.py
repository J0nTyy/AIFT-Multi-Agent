"""End-to-end agent planning and execution against a loopback Ollama fixture."""

from __future__ import annotations

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace

import pytest

from app.ai_providers.ollama_provider import OllamaProvider
from app.analyzer import utils
from app.analyzer.agent_planner import create_agent_plan, validate_agent_plan
from app.analyzer.core import ForensicAnalyzer
from app.logging.audit import AuditLogger


@pytest.fixture
def ollama_http_server():
    """Run only a local protocol fixture; no inference server or models needed."""
    state = SimpleNamespace(
        requests=[], errors=[], lock=threading.Lock(), active_workers=0,
        peak_workers=0, barrier=None,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.connection.settimeout(10)
            is_worker = False
            try:
                if self.path != "/proxy/api/chat":
                    self.send_error(404)
                    return
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = payload["model"]
                system = payload["messages"][0]["content"]
                user = payload["messages"][1]["content"]
                with state.lock:
                    state.requests.append(payload)
                if "You coordinate forensic triage" in system:
                    inputs = json.loads(user)
                    answer = json.dumps({
                        "summary": "Assign each selected artifact to a specialist.",
                        "tasks": [
                            {"task_id": artifact["task_id"],
                             "agent_id": inputs["agents"][index % 2]["id"],
                             "objective": f"Check {artifact['artifact_name']} for suspicious activity.",
                             "reason": "Relevant specialist capability."}
                            for index, artifact in enumerate(inputs["artifacts"])
                        ],
                    })
                elif model in {"qwen-test", "dolphin-test"}:
                    is_worker = True
                    with state.lock:
                        state.active_workers += 1
                        state.peak_workers = max(state.peak_workers, state.active_workers)
                    if state.barrier is not None:
                        state.barrier.wait(timeout=10)
                    else:
                        # Give a mistakenly concurrent second request time to
                        # enter, making the configured one-worker cap observable.
                        threading.Event().wait(0.1)
                    answer = f"{model} observed EVIDENCE_SENTINEL in row 1. Manual verification is required."
                else:
                    answer = "Coordinator synthesis: specialist findings require manual verification."

                events = [
                    {"message": {"thinking": "Private fixture reasoning", "content": ""}, "done": False},
                    {"message": {"content": answer[:len(answer) // 2]}, "done": False},
                    {"message": {"content": answer[len(answer) // 2:]}, "done": True, "done_reason": "stop"},
                ]
                lines = [(json.dumps(event) + "\n").encode() for event in events]
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(sum(map(len, lines))))
                self.end_headers()
                for line in lines:
                    self.wfile.write(line)
                    self.wfile.flush()
            except Exception as error:
                with state.lock:
                    state.errors.append(str(error))
                self.send_error(500)
            finally:
                if is_worker:
                    with state.lock:
                        state.active_workers -= 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True)
    thread.start()
    state.base_url = f"http://127.0.0.1:{server.server_port}/proxy/v1"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.mark.concurrency
@pytest.mark.parametrize("parallel_limit", [1, 2])
def test_reviewed_team_plan_executes_over_real_ollama_http(
    ollama_http_server, parallel_limit, tmp_path, monkeypatch,
):
    server = ollama_http_server
    if parallel_limit == 2:
        server.barrier = threading.Barrier(2)
    # The production fallback estimator keeps this test fully offline even
    # on a fresh machine without tiktoken vocabulary data in its cache.
    monkeypatch.setattr(utils, "_TIKTOKEN_AVAILABLE", False)
    agents = [
        {"id": "qwen", "name": "Qwen analyst", "provider": "local", "model": "qwen-test",
         "context_window": 16384, "capabilities": "Windows execution artifacts"},
        {"id": "dolphin", "name": "Dolphin analyst", "provider": "local", "model": "dolphin-test",
         "context_window": 24576, "capabilities": "Linux command history"},
    ]
    config = {"ai": {
        "provider": "local",
        "local": {"base_url": server.base_url, "model": "unused-default", "request_timeout_seconds": 15},
        "multi_agent": {
            "enabled": True, "max_parallel_agents": parallel_limit, "agents": agents,
            "coordinator": {"id": "coordinator", "name": "Coordinator", "provider": "local",
                            "model": "coordinator-test", "context_window": 32768},
        },
    }, "analysis": {"artifact_deduplication_enabled": False}}
    images = []
    for image_id, os_type, artifact in (("win", "windows", "amcache"), ("lin", "linux", "bash_history")):
        parsed = tmp_path / "images" / image_id / "parsed"
        parsed.mkdir(parents=True)
        csv = parsed / f"{artifact}.csv"
        csv.write_text(
            "ts,path,command,username\n2026-01-01T00:00:00Z,C:/EVIDENCE_SENTINEL.exe,echo EVIDENCE_SENTINEL,tester\n",
            encoding="utf-8",
        )
        images.append({"image_id": image_id, "label": image_id.upper(),
                       "metadata": {"os_type": os_type, "hostname": image_id},
                       "artifact_keys": [artifact], "parsed_dir": str(parsed),
                       "artifact_csv_paths": {artifact: str(csv)}})
    prompt = "Investigate suspicious execution and shell activity."
    audit = AuditLogger(case_directory=tmp_path)
    plan = create_agent_plan(config, images, prompt, audit_logger=audit)
    assert len(server.requests) == 1
    assert "EVIDENCE_SENTINEL" not in server.requests[0]["messages"][1]["content"]
    reviewed = deepcopy(plan)
    for task in reviewed["tasks"]:
        task["agent_id"] = "dolphin" if task["agent_id"] == "qwen" else "qwen"
        task["objective"] += " Include the reviewer-requested provenance check."
    reviewed = validate_agent_plan(reviewed, config, images, prompt)

    analyzer = ForensicAnalyzer(case_dir=tmp_path, config=config, audit_logger=audit)
    assert isinstance(analyzer.ai_provider, OllamaProvider)
    output = analyzer.run_multi_image_analysis(images, prompt, execution_plan=reviewed)

    assert not server.errors
    assert server.active_workers == 0
    assert server.peak_workers == parallel_limit
    worker_calls = [item for item in server.requests if item["model"] in {"qwen-test", "dolphin-test"}]
    assert {item["model"]: item["options"]["num_ctx"] for item in worker_calls} == {
        "qwen-test": 16384, "dolphin-test": 24576,
    }
    assert len(worker_calls) == 2
    assert all("EVIDENCE_SENTINEL" in item["messages"][1]["content"] for item in worker_calls)
    assert all("reviewer-requested provenance check" in item["messages"][1]["content"] for item in worker_calls)
    assert all(0 < item["options"]["num_predict"] < item["options"]["num_ctx"] for item in server.requests)
    coordinator_calls = [item for item in server.requests if item["model"] == "coordinator-test"]
    assert len(coordinator_calls) == 4  # plan, two host summaries, cross-host synthesis
    assert all(item["options"]["num_ctx"] == 32768 for item in coordinator_calls)
    assert output["multi_agent"]["completed_tasks"] == 2
    assert output["multi_agent"]["failed_tasks"] == 0
    assert output["multi_agent"]["plan"] == reviewed
    for task in reviewed["tasks"]:
        finding = output["images"][task["image_id"]]["per_artifact"][0]
        expected_model = next(agent["model"] for agent in agents if agent["id"] == task["agent_id"])
        assert finding["agent_id"] == task["agent_id"]
        assert finding["task_id"] == task["task_id"]
        assert finding["model"] == expected_model
        assert finding["analysis_available"] is True
        assert expected_model in finding["analysis"]
    assert output["cross_image_summary"].startswith("Coordinator synthesis:")
    assert "Private fixture reasoning" not in json.dumps(output)
    actions = [json.loads(line)["action"] for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert "agent_plan_created" in actions and "agent_plan_executed" in actions
    assert actions.count("agent_task_completed") == 2

"""Bounded automation admission and failure cleanup across manager/REST/MCP."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
import threading

import pytest

from app import create_app
from app.automation.engine import AutomationRequest, AutomationResult
from app.automation.errors import AutomationCapacityError
from app.automation.run_manager import AutomationRunManager
from app.automation import mcp_server
from app.utils.config import get_default_config
from tests.conftest import ImmediateThread


def request():
    return AutomationRequest(evidence_path="synthetic.E01", prompt="Inspect")


def result(*args, **kwargs):
    return AutomationResult(success=True, case_id="synthetic", successful_images=1)


class PendingThread:
    """A not-yet-running worker whose slot must remain reserved."""

    def __init__(self, *, target, args, **kwargs):
        self.target = target
        self.args = args

    def start(self):
        pass

    def is_alive(self):
        return False

    def run(self):
        self.target(*self.args)


def test_concurrent_admission_reserves_pending_workers_atomically():
    manager = AutomationRunManager(run_automation_func=result, thread_factory=PendingThread)

    def attempt(_):
        try:
            return manager.start_run(request())["run_id"]
        except AutomationCapacityError:
            return None

    with ThreadPoolExecutor(max_workers=12) as callers:
        admitted = [value for value in callers.map(attempt, range(40)) if value]
    assert len(admitted) == 2
    assert len(manager.list_runs()["runs"]) == 2

    # A cancellation before thread startup must not make is_alive()==False
    # look like completed cleanup and release an occupied reservation.
    manager.cancel_run(admitted[0])
    with pytest.raises(AutomationCapacityError):
        manager.start_run(request())
    manager._runs[admitted[0]]["thread"].run()
    assert manager.start_run(request())["success"]


def test_cancelled_running_worker_keeps_slot_until_it_exits():
    entered = threading.Event()
    finish = threading.Event()

    def engine(*args, **kwargs):
        entered.set()
        assert finish.wait(5)
        return result()

    manager = AutomationRunManager(run_automation_func=engine, max_concurrent_runs=1)
    first = manager.start_run(request())["run_id"]
    worker = manager._runs[first]["thread"]
    try:
        assert entered.wait(5)
        assert manager.cancel_run(first)["success"]
        with pytest.raises(AutomationCapacityError):
            manager.start_run(request())
    finally:
        finish.set()
        worker.join(5)
    assert not worker.is_alive()
    second = manager.start_run(request())["run_id"]
    manager._runs[second]["thread"].join(5)
    assert manager.get_status(second)["status"] == "completed"


@pytest.mark.parametrize("fail_constructor", [False, True])
def test_thread_start_failure_releases_reservation(fail_constructor):
    class BrokenThread(PendingThread):
        def start(self):
            raise RuntimeError("worker unavailable")

    def factory(**kwargs):
        if fail_constructor:
            raise RuntimeError("worker unavailable")
        return BrokenThread(**kwargs)

    manager = AutomationRunManager(
        run_automation_func=result, thread_factory=factory, max_concurrent_runs=1,
    )
    with pytest.raises(RuntimeError, match="worker unavailable"):
        manager.start_run(request())
    assert manager.list_runs()["runs"] == []
    manager._thread_factory = ImmediateThread
    run_id = manager.start_run(request())["run_id"]
    assert manager.get_status(run_id)["status"] == "completed"


@pytest.mark.parametrize("limit", [0, -1, 9, True, "2", 1.5, None])
def test_invalid_capacity_is_rejected(limit):
    with pytest.raises(ValueError, match="between 1 and 8"):
        AutomationRunManager(max_concurrent_runs=limit)


def test_lowered_capacity_does_not_interrupt_existing_runs():
    manager = AutomationRunManager(run_automation_func=result, thread_factory=PendingThread)
    first = manager.start_run(request())["run_id"]
    second = manager.start_run(request())["run_id"]
    manager.max_concurrent_runs = 1
    manager._runs[first]["thread"].run()
    with pytest.raises(AutomationCapacityError):
        manager.start_run(request())
    assert manager.get_status(second)["status"] == "started"
    manager._runs[second]["thread"].run()
    assert manager.start_run(request())["success"]


@pytest.fixture
def capacity_route(tmp_path, monkeypatch):
    import app.routes.automation as routes

    config = get_default_config()
    config["automation"]["max_concurrent_runs"] = 1
    app = create_app(config=config, config_path=str(tmp_path / "config.yaml"))
    app.testing = True
    manager = AutomationRunManager(run_automation_func=result, thread_factory=PendingThread)
    monkeypatch.setattr(routes, "ROUTE_RUN_MANAGER", manager)
    monkeypatch.setattr(routes, "AUTOMATION_RUNS", manager._runs)
    monkeypatch.setattr(routes, "RUNS_LOCK", manager.lock)
    monkeypatch.setattr(routes, "CASES_ROOT", tmp_path / "cases")
    monkeypatch.setattr(routes, "_STAGING_ROOT_SWEPT", False)
    return app.test_client(), manager, routes


def test_rest_busy_response_obeys_server_config_and_cleans_upload(capacity_route):
    client, manager, routes = capacity_route
    response = client.post("/api/automation/run", json={
        "evidence_path": "synthetic.E01", "prompt": "Inspect",
    })
    assert response.status_code == 202
    assert manager.max_concurrent_runs == 1
    response = client.post("/api/automation/run", data={
        "prompt": "Inspect", "files": (BytesIO(b"synthetic"), "disk.E01"),
    })
    assert response.status_code == 429
    assert "capacity" in response.get_json()["error"].lower()
    assert list(routes._automation_upload_root().iterdir()) == []
    assert len(manager.list_runs()["runs"]) == 1


def test_rest_worker_start_failure_cleans_upload(capacity_route, monkeypatch):
    client, manager, routes = capacity_route
    monkeypatch.setattr(manager, "_thread_factory", Mock(side_effect=RuntimeError("thread failed")))
    response = client.post("/api/automation/run", data={
        "prompt": "Inspect", "files": (BytesIO(b"synthetic"), "disk.E01"),
    })
    assert response.status_code == 500
    assert "thread failed" not in response.get_json()["error"]
    assert list(routes._automation_upload_root().iterdir()) == []
    assert manager.list_runs()["runs"] == []


def test_mcp_capacity_returns_busy_payload_without_generic_failure(monkeypatch, tmp_path):
    evidence = tmp_path / "disk.E01"
    evidence.write_bytes(b"synthetic")
    manager = AutomationRunManager(
        run_automation_func=result, thread_factory=PendingThread, max_concurrent_runs=1,
    )
    manager.start_run(request())
    monkeypatch.setattr(mcp_server, "validate_evidence_path", lambda path: Path(path))
    response = mcp_server._start_triage_payload(
        manager, evidence_path=str(evidence), prompt="Inspect",
    )
    assert response["success"] is False
    assert response["status"] == "busy"
    assert response["status_code"] == 429
    assert "capacity" in response["errors"][0].lower()


def test_mcp_manager_uses_startup_capacity(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("automation:\n  max_concurrent_runs: 3\n", encoding="utf-8")
    manager = AutomationRunManager()
    monkeypatch.setattr("app.automation.run_manager.DEFAULT_RUN_MANAGER", manager)
    proxy = mcp_server._DefaultRunManagerProxy(config_path)
    assert proxy.list_runs()["success"]
    assert manager.max_concurrent_runs == 3
    config_path.write_text("automation:\n  max_concurrent_runs: 8\n", encoding="utf-8")
    proxy.list_runs()
    assert manager.max_concurrent_runs == 3

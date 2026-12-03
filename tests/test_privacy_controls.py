"""Privacy boundaries must fail before a model or discovery request is sent."""

import logging
import os
import stat
from unittest.mock import patch

import pytest
import yaml

from app import create_app
from app.ai_providers.factory import create_provider
from app.ai_providers.local_provider import LocalProvider
from app.ai_providers.ollama import discover_ollama_models
from app.ai_providers.ollama_provider import OllamaProvider
from app.analyzer.agent_config import config_for_agent
from app.analyzer.core import ForensicAnalyzer
from app.analyzer.utils import estimate_tokens
from app.utils.config import get_default_config, save_config, validate_config
from app.utils.privacy import require_loopback_endpoint


def local_config():
    config = get_default_config()
    config["security"]["local_only"] = True
    config["ai"]["provider"] = "local"
    config["ai"]["local"]["base_url"] = "http://localhost:11434/v1"
    return config


def team_config():
    config = local_config()
    config["ai"]["provider"] = "claude"  # Inactive single-model settings.
    config["ai"]["multi_agent"] = {
        "enabled": True, "max_parallel_agents": 2,
        "coordinator": {"id": "coordinator", "name": "Coordinator", "provider": "local",
                        "model": "coordinator-test", "context_window": 8192},
        "agents": [{"id": "worker", "name": "Worker", "provider": "local",
                    "model": "worker-test", "context_window": 8192, "capabilities": "Registry"}],
    }
    return config


@pytest.mark.parametrize("provider", ["claude", "openai", "kimi"])
def test_local_only_rejects_cloud_before_any_sdk_client_exists(provider):
    config = local_config()
    config["ai"]["provider"] = provider
    with patch("openai.OpenAI") as openai_client, patch("anthropic.Anthropic") as claude_client:
        with pytest.raises(ValueError, match="Local-only"):
            create_provider(config)
    openai_client.assert_not_called()
    claude_client.assert_not_called()


@pytest.mark.parametrize("endpoint", [
    "https://example.com/v1", "http://192.168.1.20:11434/v1", "http://localhost.evil/v1",
    "http://user:secret@localhost:11434/v1", "http://localhost:11434@evil.invalid/v1",
    "file:///tmp/model", "http://2130706433/v1", "http://0177.0.0.1/v1",
    "http://localhost./v1", "http://[::1]attacker.invalid:11434/v1", "http://localhost:",
    "http://[::1%eth0]:11434/v1", "http://localhost:11434/v1?redirect=evil", "http://localhost:11434/v1#evil",
    "http://localhost\\@evil.invalid/v1",
])
def test_local_only_rejects_remote_credentials_and_ambiguous_endpoints(endpoint):
    config = local_config()
    config["ai"]["local"]["base_url"] = endpoint
    with patch("openai.OpenAI") as client:
        with pytest.raises(ValueError, match="Local-only"):
            create_provider(config)
    client.assert_not_called()


@pytest.mark.parametrize("endpoint", ["http://localhost:11434/v1", "https://127.0.0.1:11434", "http://[::1]:11434", "http://127.0.0.2:11434/proxy/v1"])
def test_local_only_accepts_explicit_loopback_endpoints(endpoint):
    require_loopback_endpoint(endpoint)


def test_all_local_team_overrides_inactive_cloud_selection():
    config = team_config()
    assert validate_config(config) == []
    analyzer = ForensicAnalyzer(config=config)
    assert isinstance(analyzer.ai_provider, OllamaProvider)
    assert analyzer.model_info["model"] == "coordinator-test"
    worker_config = config_for_agent(config, config["ai"]["multi_agent"]["agents"][0])
    assert worker_config["security"]["local_only"] is True
    assert isinstance(create_provider(worker_config), OllamaProvider)


@pytest.mark.parametrize("entry", ["coordinator", "worker"])
def test_local_only_validation_rejects_cloud_team_members(entry):
    config = team_config()
    team = config["ai"]["multi_agent"]
    agent = team["coordinator"] if entry == "coordinator" else team["agents"][0]
    agent["provider"] = "openai"
    assert any("Local-only" in error for error in validate_config(config))


@pytest.mark.parametrize("transport", ["legacy", "native", "discovery"])
def test_local_transports_disable_environment_proxies_and_redirects(transport, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://untrusted-proxy.invalid:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://untrusted-proxy.invalid:8080")
    with patch("httpx.Client") as client, patch("openai.OpenAI"), patch(
        "app.ai_providers.ollama._read_json", return_value={"models": []}
    ):
        if transport == "legacy":
            LocalProvider("http://localhost:11434/v1", "test")
        elif transport == "native":
            OllamaProvider("http://localhost:11434", "test")._make_client()
        else:
            assert discover_ollama_models("http://localhost:11434") == []
    assert client.call_args.kwargs["trust_env"] is False
    assert client.call_args.kwargs["follow_redirects"] is False


def test_cold_tokenizer_cache_uses_offline_fallback_without_http(tmp_path, monkeypatch):
    tiktoken = pytest.importorskip("tiktoken")
    import tiktoken.load
    import tiktoken.registry

    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    # Restore the original entry after this test even when production installs
    # its permanent process guard on the first token-estimation call.
    monkeypatch.setattr(tiktoken.load, "read_file", tiktoken.load.read_file)
    text = "Sensitive synthetic evidence only " * 50
    with patch("requests.get", side_effect=AssertionError("Network must not be used")) as network:
        tokens = estimate_tokens(text, {"provider": "local", "model": "unknown-local-model"})
    network.assert_not_called()
    assert tokens == estimate_tokens(text, None)
    assert not (tmp_path / "empty-cache").exists()


@pytest.mark.parametrize("save_prompts", [False, True])
def test_evidence_prompt_files_require_explicit_opt_in(tmp_path, save_prompts):
    analyzer = ForensicAnalyzer.__new__(ForensicAnalyzer)
    analyzer.case_dir = tmp_path
    analyzer.config = get_default_config()
    analyzer.config["security"]["save_analysis_prompts"] = save_prompts
    analyzer.logger = logging.getLogger("test-privacy")
    analyzer._save_case_prompt("synthetic.txt", "Synthetic system text", "Sensitive synthetic row")
    prompt = tmp_path / "prompts" / "synthetic.txt"
    assert prompt.exists() is save_prompts
    if save_prompts:
        assert "Sensitive synthetic row" in prompt.read_text(encoding="utf-8")
    else:
        assert not prompt.parent.exists()


@pytest.mark.parametrize("local_only,check_updates", [(False, False), (True, False), (True, True)])
def test_external_version_check_requires_opt_in_and_is_blocked_in_local_only(local_only, check_updates):
    config = local_config()
    config["security"].update(local_only=local_only, check_for_updates=check_updates)
    app = create_app(config=config)
    with patch("app.routes.handlers.urlopen") as network:
        response = app.test_client().get("/api/version/check")
    assert response.status_code == 200
    assert response.json["disabled"] is True
    network.assert_not_called()


def test_version_check_can_be_explicitly_enabled():
    config = get_default_config()
    config["security"]["check_for_updates"] = True
    app = create_app(config=config)
    with patch("app.routes.handlers.urlopen") as network:
        network.return_value.__enter__.return_value.read.return_value = b'{"tag_name":"v1.0"}'
        response = app.test_client().get("/api/version/check")
    assert response.status_code == 200
    network.assert_called_once()


@pytest.mark.parametrize("endpoint", ["http://remote-server:11434", "http://user:secret@localhost:11434", "http://[::1]attacker.invalid:11434"])
def test_local_only_discovery_rejects_override_before_network(endpoint):
    app = create_app(config=local_config())
    with patch("app.ai_providers.ollama.discover_ollama_models") as discovery:
        response = app.test_client().post(
            "/api/ollama/models", json={"base_url": endpoint},
            headers={"X-CSRF-Token": app.config["CSRF_TOKEN"]},
        )
    assert response.status_code == 400
    discovery.assert_not_called()


def test_saved_upload_limits_apply_to_the_running_app(tmp_path):
    config_file = tmp_path / "config.yaml"
    save_config(get_default_config(), config_file)
    app = create_app(str(config_file))
    client = app.test_client()
    headers = {"X-CSRF-Token": app.config["CSRF_TOKEN"]}
    response = client.post("/api/settings", json={"evidence": {"large_file_threshold_mb": 1}}, headers=headers)
    assert response.status_code == 200
    assert app.config["MAX_CONTENT_LENGTH"] == 1024 * 1024
    response = client.post("/api/settings", json={"padding": "x" * (1024 * 1024)}, headers=headers)
    assert response.status_code == 413
    response = client.post("/api/settings", json={"evidence": {"large_file_threshold_mb": 0}}, headers=headers)
    assert response.status_code == 200
    assert app.config["MAX_CONTENT_LENGTH"] is None


def test_config_save_never_overwrites_a_predictable_temporary_path(tmp_path):
    config_file = tmp_path / "config.yaml"
    old_temporary = tmp_path / "config.yaml.tmp"
    old_temporary.write_text("Unrelated sentinel", encoding="utf-8")
    config = get_default_config()
    config["ai"]["openai"]["api_key"] = "synthetic-secret"
    save_config(config, config_file)
    assert yaml.safe_load(config_file.read_text())["ai"]["openai"]["api_key"] == "synthetic-secret"
    assert old_temporary.read_text() == "Unrelated sentinel"
    assert list(tmp_path.glob(".config.yaml.*.tmp")) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX owner-only modes do not describe Windows ACLs")
def test_config_temp_and_final_file_are_private_before_secrets_are_written(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("old config")
    config_file.chmod(0o666)
    original_dump = yaml.safe_dump
    seen_modes = []

    def check_private_before_dump(config, stream, **kwargs):
        seen_modes.append(stat.S_IMODE(os.fstat(stream.fileno()).st_mode))
        return original_dump(config, stream, **kwargs)

    with patch("app.utils.config.yaml.safe_dump", side_effect=check_private_before_dump):
        save_config(get_default_config(), config_file)
    assert seen_modes == [0o600]
    assert stat.S_IMODE(config_file.stat().st_mode) == 0o600

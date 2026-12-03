"""Configuration helpers for a coordinator and bounded analysis workers.

Agent entries contain model choices and capability descriptions, never a
second copy of provider credentials. Each agent inherits its provider's
connection settings from the existing ``ai`` configuration.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import re
from typing import Any

PROVIDERS = frozenset({"claude", "openai", "kimi", "local"})
MAX_AGENTS = 8
MAX_PARALLEL_AGENTS = 4
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def team_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the configured team section without mutating the caller."""
    ai = config.get("ai", {})
    team = ai.get("multi_agent", {}) if isinstance(ai, Mapping) else {}
    return dict(team) if isinstance(team, Mapping) else {}


def multi_agent_enabled(config: Mapping[str, Any]) -> bool:
    return team_config(config).get("enabled") is True


def validate_agent_config(config: Mapping[str, Any]) -> list[str]:
    """Validate team structure; disabled teams can retain incomplete drafts."""
    ai = config.get("ai", {})
    if not isinstance(ai, Mapping) or "multi_agent" not in ai:
        return []
    raw = ai["multi_agent"]
    if not isinstance(raw, Mapping):
        return ["ai.multi_agent must be an object."]
    errors: list[str] = []
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        errors.append("ai.multi_agent.enabled must be a boolean.")
    parallel = raw.get("max_parallel_agents", 2)
    if isinstance(parallel, bool) or not isinstance(parallel, int) or not 1 <= parallel <= MAX_PARALLEL_AGENTS:
        errors.append("ai.multi_agent.max_parallel_agents must be an integer between 1 and 4.")
    coordinator = raw.get("coordinator", {})
    agents = raw.get("agents", [])
    if not isinstance(coordinator, Mapping):
        errors.append("ai.multi_agent.coordinator must be an object.")
        coordinator = {}
    if not isinstance(agents, list):
        errors.append("ai.multi_agent.agents must be a list.")
        agents = []
    if len(agents) > MAX_AGENTS:
        errors.append("At most 8 analysis agents can be configured.")
    if enabled and not agents:
        errors.append("Enable at least one analysis agent before enabling multi-agent analysis.")
    if enabled and not isinstance(config.get("analysis", {}), Mapping):
        errors.append("analysis must be an object for multi-agent token settings.")
    seen: set[str] = set()
    for index, entry in enumerate([coordinator, *agents]):
        label = "Coordinator" if index == 0 else f"Agent {index}"
        if not isinstance(entry, Mapping):
            errors.append(f"{label} must be an object.")
            continue
        identifier = str(entry.get("id", "")).strip()
        if identifier:
            if not _ID_RE.fullmatch(identifier):
                errors.append(f"{label} ID must use 1-64 letters, digits, underscores or hyphens.")
            if identifier in seen:
                errors.append(f"Agent ID '{identifier}' is duplicated.")
            seen.add(identifier)
        elif enabled:
            errors.append(f"{label} needs an ID.")
        name = str(entry.get("name", "")).strip()
        model = str(entry.get("model", "")).strip()
        provider = str(entry.get("provider", "")).strip().lower()
        if enabled and not name:
            errors.append(f"{label} needs a name.")
        if len(name) > 120 or len(model) > 200:
            errors.append(f"{label} name/model is too long (limits: 120/200 characters).")
        if enabled and not model:
            errors.append(f"{label} needs a model.")
        if (enabled or provider) and provider not in PROVIDERS:
            errors.append(f"{label} provider must be claude, openai, kimi or local.")
        if enabled and provider in PROVIDERS and not isinstance(ai.get(provider, {}), Mapping):
            errors.append(f"ai.{provider} must be an object containing provider settings.")
        context = entry.get("context_window", 32768)
        if isinstance(context, bool) or not isinstance(context, int) or not 1024 <= context <= 2_000_000:
            errors.append(f"{label} context_window must be an integer between 1024 and 2000000.")
        capabilities = entry.get("capabilities", "")
        if not isinstance(capabilities, str) or len(capabilities) > 8000:
            errors.append(f"{label} capabilities must be text of at most 8000 characters.")
        if enabled and index and not str(capabilities).strip():
            errors.append(f"{label} needs a capability description.")
        # Unknown connection/secret fields are not copied into agent specs.
        if any(key in entry for key in ("api_key", "base_url", "password", "token")):
            errors.append(f"{label} must inherit connection settings from its provider; remove per-agent credentials/endpoints.")
    return errors


def public_agent(agent: Mapping[str, Any], *, coordinator: bool = False) -> dict[str, Any]:
    """Return only model metadata safe to persist in plans and reports."""
    result = {
        "id": str(agent.get("id", "coordinator" if coordinator else "")).strip(),
        "name": str(agent.get("name", "Coordinator" if coordinator else "")).strip(),
        "provider": str(agent.get("provider", "local")).strip().lower(),
        "model": str(agent.get("model", "")).strip(),
        "context_window": int(agent.get("context_window", 32768)),
    }
    if not coordinator:
        result["capabilities"] = str(agent.get("capabilities", "")).strip()
    return result


def config_for_agent(
    config: Mapping[str, Any], agent: Mapping[str, Any], preserve_team: bool = False,
) -> dict[str, Any]:
    """Build isolated provider and token-budget settings for one model."""
    result = deepcopy(dict(config))
    if not isinstance(result.get("ai", {}), Mapping):
        raise ValueError("ai must be an object containing provider settings.")
    ai = result["ai"] = dict(result.get("ai", {}))
    provider = str(agent.get("provider", "local")).strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported agent provider: {provider}")
    model = str(agent.get("model", "")).strip()
    if not model:
        raise ValueError("An agent model is required.")
    ai["provider"] = provider
    if not isinstance(ai.get(provider, {}), Mapping):
        raise ValueError(f"ai.{provider} must be an object containing provider settings.")
    provider_settings = ai[provider] = dict(ai.get(provider, {}))
    provider_settings["model"] = model
    # Local OpenAI-compatible servers do not need remote file uploads.
    if provider == "local":
        provider_settings["attach_csv_as_file"] = False
        provider_settings["transport"] = "ollama"
        provider_settings["context_window"] = agent.get("context_window", 32768)
    if not preserve_team:
        if not isinstance(ai.get("multi_agent", {}), Mapping):
            raise ValueError("ai.multi_agent must be an object.")
        ai["multi_agent"] = {**ai.get("multi_agent", {}), "enabled": False}
    context = agent.get("context_window", 32768)
    if isinstance(context, bool) or not isinstance(context, int) or not 1024 <= context <= 2_000_000:
        raise ValueError("Agent context_window must be between 1024 and 2000000.")
    if not isinstance(result.get("analysis", {}), Mapping):
        raise ValueError("analysis must be an object containing token settings.")
    analysis = result["analysis"] = dict(result.get("analysis", {}))
    analysis["ai_max_tokens"] = context
    # Recompute response/safety reservations for this model; inherited cloud
    # budgets can otherwise consume a local worker's entire input window.
    analysis["ai_response_max_tokens"] = min(16384, max(256, context // 5))
    analysis["ai_input_safety_margin_tokens"] = max(64, context // 20)
    return result


def coordinator_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Use coordinator settings when enabled, preserving the roster for dispatch."""
    if not multi_agent_enabled(config):
        return deepcopy(dict(config))
    errors = validate_agent_config(config)
    if errors:
        raise ValueError(" ".join(errors))
    return config_for_agent(config, team_config(config)["coordinator"], preserve_team=True)

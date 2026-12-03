"""Explicit privacy boundaries shared by GUI, CLI, REST and MCP analysis."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit


def local_only_enabled(config: Mapping[str, Any]) -> bool:
    security = config.get("security", {})
    return isinstance(security, Mapping) and security.get("local_only") is True


def require_loopback_endpoint(endpoint: str) -> None:
    """Reject remote/ambiguous endpoints without resolving untrusted DNS."""
    try:
        parsed = urlsplit(endpoint)
        host = parsed.hostname or ""
        port = parsed.port
        if (parsed.scheme not in {"http", "https"} or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment
                or any(char.isspace() or ord(char) < 32 for char in endpoint) or "\\" in endpoint
                or re.fullmatch(r"(?:\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9.-]+)(?::[0-9]+)?", parsed.netloc) is None):
            raise ValueError
        # Canonical localhost is permitted; no other DNS names are resolved.
        local = host.lower() == "localhost"
        if not local:
            local = ipaddress.ip_address(host).is_loopback
        if not local or (port is not None and not 1 <= port <= 65535):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Local-only mode requires an HTTP(S) AI endpoint on localhost or a loopback IP."
        ) from exc


def enforce_provider_privacy(config: Mapping[str, Any]) -> None:
    """Fail before constructing a cloud client when local-only mode is active."""
    if not local_only_enabled(config):
        return
    ai = config.get("ai", {})
    if str(ai.get("provider", "claude")).strip().lower() != "local":
        raise ValueError("Local-only mode blocks cloud AI providers, including coordinators and chat.")
    require_loopback_endpoint(ai.get("local", {}).get("base_url", "http://localhost:11434/v1"))


def disable_tokenizer_downloads() -> None:
    """Keep tiktoken cache reads working but refuse cache-miss network access.

    This permanent process policy avoids temporary monkey-patch races between
    analysis workers. tiktoken still validates its expected vocabulary hashes.
    Missing vocabularies cause the caller to use the offline token heuristic.
    """
    import tiktoken.load

    current = tiktoken.load.read_file
    if getattr(current, "_aift_offline", False):
        return

    def read_local_file(path: str) -> bytes:
        if "://" in path or path.startswith(("\\\\", "//")):
            raise OSError("Automatic tokenizer downloads are disabled in AIFT.")
        return current(path)

    read_local_file._aift_offline = True
    tiktoken.load.read_file = read_local_file

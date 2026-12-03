"""Bounded, read-only discovery for native Ollama servers."""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from .base import AIProviderError, DEFAULT_LOCAL_BASE_URL

_MAX_METADATA_BYTES = 2 * 1024 * 1024
_MAX_MODELS = 100
_MAX_MODEL_DETAILS = 8


def normalize_ollama_base_url(base_url: str) -> str:
    """Validate an HTTP endpoint, preserving any reverse-proxy path prefix."""
    value = str(base_url or DEFAULT_LOCAL_BASE_URL).strip()
    try:
        parts = urlsplit(value)
        valid = (
            parts.scheme.lower() in {"http", "https"}
            and parts.hostname
            and not parts.username
            and not parts.password
            and not parts.query
            and not parts.fragment
            and not any(char.isspace() or ord(char) < 32 for char in value)
        )
        # Accessing port also validates malformed/out-of-range port values.
        _ = parts.port
    except ValueError:
        valid = False
    if not valid:
        raise AIProviderError(
            "Ollama base URL must be an http(s) URL without credentials, query, or fragment."
        )
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parts.scheme.lower(), parts.netloc, path, "", ""))


def ollama_headers(api_key: str = "") -> dict[str, str]:
    """Return optional bearer authentication without a dummy local key."""
    key = str(api_key or "").strip()
    return {"Authorization": f"Bearer {key}"} if key and key != "not-needed" else {}


def _read_json(client: httpx.Client, method: str, url: str, **kwargs: Any) -> Any:
    """Read a metadata response with an explicit byte ceiling."""
    with client.stream(method, url, **kwargs) as response:
        response.raise_for_status()
        chunks: list[bytes] = []
        size = 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > _MAX_METADATA_BYTES:
                raise ValueError("Ollama metadata response exceeded the size limit.")
            chunks.append(chunk)
        return json.loads(b"".join(chunks))


def _context_window(details: dict[str, Any]) -> int | None:
    """Read the advertised model context limit, independent of runtime allocation."""
    info = details.get("model_info")
    if not isinstance(info, dict):
        return None
    architecture = info.get("general.architecture")
    preferred = info.get(f"{architecture}.context_length") if architecture else None
    candidates = [preferred, *(
        value for key, value in info.items() if key.endswith(".context_length")
    )]
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def discover_ollama_models(base_url: str, api_key: str = "") -> list[dict[str, Any]]:
    """List installed models; optionally enrich a bounded subset with metadata.

    No generation, model loading, downloads, or evidence transmission occurs.
    Context limits are advertised model maxima, not currently allocated contexts.
    Metadata failures leave a usable model list with unknown capabilities.
    """
    root = normalize_ollama_base_url(base_url)
    try:
        with httpx.Client(
            timeout=httpx.Timeout(5.0, connect=3.0),
            headers=ollama_headers(api_key),
            follow_redirects=False,
            trust_env=False,
        ) as client:
            payload = _read_json(client, "GET", f"{root}/api/tags")
            if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
                raise ValueError("Ollama returned an invalid model list.")
            models: list[dict[str, Any]] = []
            seen: set[str] = set()
            for raw in payload["models"][:_MAX_MODELS]:
                if not isinstance(raw, dict):
                    continue
                name = raw.get("name") or raw.get("model")
                if not isinstance(name, str) or not name.strip() or name in seen:
                    continue
                seen.add(name)
                details = raw.get("details")
                details = details if isinstance(details, dict) else {}
                size = raw.get("size", 0)
                models.append({
                    "name": name,
                    "size": size if isinstance(size, int) and not isinstance(size, bool) else 0,
                    "parameter_size": str(details.get("parameter_size") or ""),
                    "quantization_level": str(details.get("quantization_level") or ""),
                    "family": str(details.get("family") or ""),
                    "capabilities": [],
                })
            deadline = time.monotonic() + 8.0
            for model in models[:_MAX_MODEL_DETAILS]:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    details = _read_json(
                        client, "POST", f"{root}/api/show",
                        json={"model": model["name"], "verbose": False},
                        timeout=min(2.0, remaining),
                    )
                    if not isinstance(details, dict):
                        continue
                    capabilities = details.get("capabilities")
                    if isinstance(capabilities, list):
                        model["capabilities"] = [item for item in capabilities if isinstance(item, str)]
                    context = _context_window(details)
                    if context is not None:
                        model["context_window"] = context
                except (httpx.HTTPError, ValueError, TypeError):
                    continue
            return models
    except httpx.TimeoutException as exc:
        raise AIProviderError("Ollama model discovery timed out. Check that the server is running.") from exc
    except httpx.HTTPStatusError as exc:
        raise AIProviderError(
            f"Ollama model discovery failed (HTTP {exc.response.status_code}). Check the endpoint and API key."
        ) from exc
    except httpx.HTTPError as exc:
        raise AIProviderError("Unable to connect to Ollama. Start the server and check its base URL.") from exc
    except (ValueError, TypeError) as exc:
        raise AIProviderError("Ollama returned invalid or oversized model metadata.") from exc

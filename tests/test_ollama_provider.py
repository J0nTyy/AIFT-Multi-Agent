"""Native Ollama contracts, exercised without a server or model downloads."""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest

from app.ai_providers.base import AIProviderError
from app.ai_providers.factory import create_provider
from app.ai_providers.ollama import discover_ollama_models, normalize_ollama_base_url
from app.ai_providers.ollama_provider import OllamaProvider


def _event(content="", *, thinking="", done=False):
    return {"message": {"content": content, "thinking": thinking}, "done": done}


class RecordingStream(httpx.SyncByteStream):
    def __init__(self, events):
        self.events = events
        self.closed = False
        self.consumed = 0

    def __iter__(self):
        for event in self.events:
            self.consumed += 1
            yield (json.dumps(event) + "\n").encode()

    def close(self):
        self.closed = True


def _streaming_provider(events, **kwargs):
    stream = RecordingStream(events)
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, stream=stream)

    provider = OllamaProvider("http://localhost:11434/proxy/v1", "test:8b", **kwargs)
    client = httpx.Client(transport=httpx.MockTransport(handle))
    provider._make_client = lambda: client
    return provider, requests, stream


@pytest.mark.parametrize(("raw", "expected"), [
    ("http://localhost:11434/v1/", "http://localhost:11434"),
    ("https://example.test/ollama/v1", "https://example.test/ollama"),
    ("https://example.test/proxy/v1/internal/", "https://example.test/proxy/v1/internal"),
])
def test_base_url_preserves_proxy_prefix(raw, expected):
    assert normalize_ollama_base_url(raw) == expected


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "http://", "http://host:99999", "http://user:secret@host",
    "http://host?token=secret", "http://host/#fragment", "http://host/a b",
])
def test_base_url_rejects_invalid_or_ambiguous_urls(url):
    with pytest.raises(AIProviderError):
        normalize_ollama_base_url(url)


def test_native_request_sets_runtime_context_and_completion_budget():
    provider, requests, stream = _streaming_provider(
        [_event(thinking="Reasoning"), _event("Evidence finding", done=True)],
        context_window=16384, keep_alive="2m",
    )
    chunks = list(provider.analyze_stream("system", "question", max_tokens=1024))
    assert "".join(chunks) == "Evidence finding"
    assert chunks[0].reasoning_text == "Reasoning"
    assert stream.closed
    assert str(requests[0].url) == "http://localhost:11434/proxy/api/chat"
    payload = json.loads(requests[0].content)
    assert payload["options"] == {"num_ctx": 16384, "num_predict": 1024, "temperature": 0.1}
    assert payload["keep_alive"] == "2m"
    assert payload["stream"] is True
    assert "tools" not in payload
    assert provider.attach_csv_as_file is False


def test_reasoning_markup_never_becomes_answer():
    provider, _, _ = _streaming_provider([
        _event("<thi"), _event("nk>private"), _event("</think>Finding", done=True),
    ])
    assert provider.analyze("system", "question") == "Finding"


@pytest.mark.parametrize("events,match", [
    ([_event(thinking="Reasoning only", done=True)], "empty answer"),
    ([_event("Partial finding")], "before completion"),
    ([{"error": "model requires more memory"}], "requires more memory"),
    ([{"message": {"content": ["wrong type"]}, "done": True}], "invalid chat text"),
])
def test_stream_failures_are_not_accepted_as_findings(events, match):
    provider, _, stream = _streaming_provider(events)
    with pytest.raises(AIProviderError, match=match):
        provider.analyze("system", "question")
    assert stream.closed


def test_token_limit_completion_is_not_accepted_as_complete_finding():
    event = {**_event("Incomplete forensic finding", done=True), "done_reason": "length"}
    provider, _, stream = _streaming_provider([event])
    with pytest.raises(AIProviderError, match="token limit.*incomplete"):
        provider.analyze("system", "question")
    assert stream.closed


def test_generator_close_stops_consumption_and_closes_http():
    provider, _, recorded = _streaming_provider([_event("one"), _event("two", done=True)])
    stream = provider.analyze_stream("system", "question")
    assert next(stream) == "one"
    stream.close()
    assert recorded.closed
    assert recorded.consumed == 1


def test_progress_cancellation_propagates_unchanged_and_closes_stream():
    provider, _, stream = _streaming_provider([_event("one"), _event("two", done=True)])
    cancelled = RuntimeError("cancelled by caller")

    def abort(_):
        raise cancelled

    with pytest.raises(RuntimeError) as error:
        provider.analyze_with_progress("system", "question", abort)
    assert error.value is cancelled
    assert stream.closed
    assert stream.consumed == 1


def test_progress_separates_channels_and_inlines_attachments(tmp_path):
    csv = tmp_path / "artifact.csv"
    csv.write_text("name,value\nrow,123\n", encoding="utf-8")
    provider, requests, _ = _streaming_provider([
        _event(thinking="Reasoning"), _event("Finding", done=True),
    ])
    progress = []
    answer = provider.analyze_with_progress(
        "system", "question", progress.append,
        attachments=[{"path": str(csv), "name": "artifact.csv", "mime_type": "text/csv"}],
    )
    assert answer == "Finding"
    assert progress[-1]["thinking_text"] == "Reasoning"
    assert progress[-1]["partial_text"] == "Finding"
    payload = json.loads(requests[0].content)
    assert "row,123" in payload["messages"][1]["content"]
    assert len(requests) == 1


@pytest.mark.parametrize("failure,match", [
    (httpx.ReadTimeout("timeout"), "timed out"),
    (httpx.ConnectError("connection"), "Unable to communicate"),
    (404, "HTTP 404"),
    (200, "malformed streaming JSON"),
])
def test_transport_errors_are_provider_errors(failure, match):
    def handle(_):
        if isinstance(failure, Exception):
            raise failure
        return httpx.Response(failure, content=b"not JSON\n")

    provider = OllamaProvider("http://localhost:11434", "test")
    provider._make_client = lambda: httpx.Client(transport=httpx.MockTransport(handle))
    with pytest.raises(AIProviderError, match=match):
        provider.analyze("system", "question")


def test_factory_selects_native_transport_only_when_requested():
    config = {"ai": {"provider": "local", "local": {
        "transport": "ollama", "model": "test:8b", "context_window": 8192,
        "request_timeout_seconds": 120, "keep_alive": 0,
    }}}
    provider = create_provider(config)
    assert isinstance(provider, OllamaProvider)
    assert provider.context_window == 8192
    assert provider.keep_alive == 0
    assert provider.request_timeout_seconds == 120
    assert provider.get_model_info()["provider"] == "local"
    config["ai"]["local"].pop("transport")
    with patch("app.ai_providers.local_provider.LocalProvider") as legacy:
        create_provider(config)
    legacy.assert_called_once()


def test_discovery_enriches_models_without_generation_or_loading():
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.path.endswith("/tags"):
            return httpx.Response(200, json={"models": [{
                "name": "test:8b", "size": 123,
                "details": {"parameter_size": "8B", "family": "llama", "quantization_level": "Q4"},
            }]})
        return httpx.Response(200, json={
            "capabilities": ["completion", "thinking"],
            "model_info": {"general.architecture": "llama", "llama.context_length": 131072},
            "parameters": "num_ctx 2048",
        })

    client = httpx.Client(transport=httpx.MockTransport(handle))
    with patch("app.ai_providers.ollama.httpx.Client", return_value=client):
        models = discover_ollama_models("http://localhost:11434/proxy/v1")
    assert models == [{
        "name": "test:8b", "size": 123, "parameter_size": "8B", "family": "llama",
        "quantization_level": "Q4", "capabilities": ["completion", "thinking"],
        "context_window": 131072,
    }]
    assert [request.url.path for request in requests] == ["/proxy/api/tags", "/proxy/api/show"]
    assert json.loads(requests[1].content) == {"model": "test:8b", "verbose": False}


def test_discovery_limits_metadata_requests_and_survives_show_failures():
    show_calls = []

    def handle(request):
        if request.url.path.endswith("/tags"):
            return httpx.Response(200, json={"models": [{"name": f"model:{i}"} for i in range(12)]})
        show_calls.append(request)
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    with patch("app.ai_providers.ollama.httpx.Client", return_value=client):
        models = discover_ollama_models("http://localhost:11434")
    assert len(models) == 12
    assert len(show_calls) == 8
    assert "context_window" not in models[0]


@pytest.mark.parametrize("payload", [{}, {"models": "invalid"}, b"not JSON"])
def test_discovery_rejects_invalid_list(payload):
    def handle(_):
        return httpx.Response(200, content=payload) if isinstance(payload, bytes) else httpx.Response(200, json=payload)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    with patch("app.ai_providers.ollama.httpx.Client", return_value=client):
        with pytest.raises(AIProviderError, match="metadata"):
            discover_ollama_models("http://localhost:11434")

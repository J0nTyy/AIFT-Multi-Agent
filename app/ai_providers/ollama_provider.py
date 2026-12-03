"""Native Ollama streaming adapter with explicit runtime context allocation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import httpx

from .base import (
    AIProvider, AIProviderError, DEFAULT_LOCAL_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_MAX_TOKENS, _resolve_timeout_seconds,
)
from .ollama import normalize_ollama_base_url, ollama_headers
from .progress import (
    ProgressCallbackError, finalize_progress_stream_response, stream_progress_chunks,
)
from .utils import (
    StreamedResponseChunk, _LeadingReasoningStreamSplitter,
    _inline_attachment_data_into_prompt,
)


class OllamaProvider(AIProvider):
    """Use /api/chat for local inference without file uploads or tool execution."""

    _provider_display_name = "Ollama"
    attach_csv_as_file = False

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        context_window: int = 32768,
        request_timeout_seconds: float = DEFAULT_LOCAL_REQUEST_TIMEOUT_SECONDS,
        keep_alive: str | int = "5m",
    ) -> None:
        self.base_url = normalize_ollama_base_url(base_url)
        if not isinstance(model, str) or not model.strip():
            raise AIProviderError("An installed Ollama model name is required.")
        if isinstance(context_window, bool) or not isinstance(context_window, int) or context_window <= 0:
            raise AIProviderError("Ollama context_window must be a positive integer.")
        self.model = model.strip()
        self.context_window = context_window
        self._api_key = api_key
        self.keep_alive = keep_alive
        self.request_timeout_seconds = _resolve_timeout_seconds(
            request_timeout_seconds, DEFAULT_LOCAL_REQUEST_TIMEOUT_SECONDS,
        )

    def _make_client(self) -> httpx.Client:
        return httpx.Client(
            timeout=httpx.Timeout(self.request_timeout_seconds, connect=10.0),
            headers=ollama_headers(self._api_key),
            follow_redirects=False,
            trust_env=False,
        )

    def analyze_stream(
        self, system_prompt: str, user_prompt: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> Iterator[str]:
        """Yield separate answer/thinking chunks, closing HTTP on cancellation.

        The consumer may close this generator to stop inference. Incomplete or
        malformed streams fail instead of silently returning a partial report.
        """
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise AIProviderError("Ollama max_tokens must be a positive integer.")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.context_window,
                "num_predict": max_tokens,
                "temperature": 0.1,
            },
        }
        completed = False
        has_answer = False
        splitter = _LeadingReasoningStreamSplitter()
        try:
            with self._make_client() as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        if len(line) > 4 * 1024 * 1024:
                            raise AIProviderError("Ollama returned an oversized stream message.")
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            raise AIProviderError("Ollama returned an invalid stream message.")
                        if event.get("error"):
                            raise AIProviderError(f"Ollama inference failed: {str(event['error'])[:500]}")
                        message = event.get("message", {})
                        if not isinstance(message, dict):
                            raise AIProviderError("Ollama returned an invalid chat message.")
                        content = message.get("content") or ""
                        thinking = message.get("thinking") or ""
                        if not isinstance(content, str) or not isinstance(thinking, str):
                            raise AIProviderError("Ollama returned invalid chat text.")
                        split = splitter.split(content)
                        chunk = StreamedResponseChunk(
                            answer_text=split.answer_text,
                            reasoning_text=thinking + split.reasoning_text,
                        )
                        has_answer = has_answer or bool(chunk.answer_text.strip())
                        if chunk.has_answer() or chunk.has_reasoning():
                            yield chunk
                        if event.get("done") is True:
                            if event.get("done_reason") == "length":
                                raise AIProviderError(
                                    "Ollama stopped at its token limit; the answer is incomplete. "
                                    "Increase the output token budget/context window or reduce the task scope."
                                )
                            completed = True
                            break
                    if not completed:
                        raise AIProviderError("Ollama response ended before completion. Retry the request.")
                    tail = splitter.flush()
                    has_answer = has_answer or bool(tail.answer_text.strip())
                    if tail.has_answer() or tail.has_reasoning():
                        yield tail
                    if not has_answer:
                        raise AIProviderError("Ollama returned an empty answer. Increase output tokens or choose another model.")
        except AIProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise AIProviderError("Ollama inference timed out. Increase the local request timeout or choose a smaller model.") from exc
        except httpx.HTTPStatusError as exc:
            raise AIProviderError(
                f"Ollama request failed (HTTP {exc.response.status_code}). Check the server, installed model name, and API key."
            ) from exc
        except httpx.HTTPError as exc:
            raise AIProviderError("Unable to communicate with Ollama. Check that the server is running.") from exc
        except (ValueError, TypeError) as exc:
            raise AIProviderError("Ollama returned malformed streaming JSON.") from exc

    def analyze_with_progress(
        self, system_prompt: str, user_prompt: str,
        progress_callback: Callable[[dict[str, str]], None] | None,
        attachments: list[Mapping[str, str]] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> str:
        """Preserve existing GUI progress and callback cancellation contracts."""
        if progress_callback is None:
            return self.analyze_with_attachments(system_prompt, user_prompt, attachments, max_tokens)
        if attachments:
            user_prompt, _ = _inline_attachment_data_into_prompt(user_prompt, attachments)
        thinking: list[str] = []
        answer: list[str] = []
        stream = self.analyze_stream(system_prompt, user_prompt, max_tokens)
        try:
            for _ in stream_progress_chunks(stream, progress_callback, thinking, answer):
                pass
        except ProgressCallbackError as exc:
            raise exc.original from None
        finally:
            stream.close()
        return finalize_progress_stream_response(
            thinking, answer, empty_response_message="Ollama returned an empty answer.",
        )

    def get_model_info(self) -> dict[str, str]:
        return {"provider": "local", "model": self.model, "transport": "ollama"}

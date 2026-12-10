"""Provider adapters: OpenAI-compatible chat-completions, Anthropic messages,
and a scripted fake.

No SDK and no new dependency: `urllib.request` is enough for one JSON POST,
and it keeps the packaged app from growing a second HTTP stack. The adapters
own three responsibilities:

- turning a configured endpoint into the protocol's URL,
- attaching the credential without ever logging or persisting it,
- classifying a failure as retryable (429, 5xx, a timeout) or not (401/403, a
  malformed request).

The two protocols differ in where the key goes (`Authorization: Bearer` vs
`x-api-key`), how the system prompt is carried (a message vs a top-level
field), and how the text comes back (`choices[0].message.content` vs a
`content` list). Everything above the adapter sees one `ProviderResponse`.

The fake is a first-class part of the module, not a test fixture: the agent's
own tests and a "dry run" mode use it, and it proves the orchestrator works
with no network and no credential at all.
"""
from __future__ import annotations

import json
import logging
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from core.agent.model import Connection

logger = logging.getLogger(__name__)

USER_AGENT = "OCR-Manager-Agent/1"
DEFAULT_TIMEOUT = 120.0


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = bool(retryable)
        self.status = status


@dataclass
class ProviderResponse:
    text: str
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0


class Transport(Protocol):
    def __call__(self, url: str, headers: dict[str, str], body: bytes,
                 timeout: float) -> tuple[int, bytes]: ...


def urllib_transport(url: str, headers: dict[str, str], body: bytes,
                     timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise ProviderError(f"network error: {reason}", retryable=True) from None


def chat_url(endpoint: str) -> str:
    """The chat-completions URL for a base endpoint or a full one."""
    endpoint = (endpoint or "").strip()
    if not endpoint:
        raise ProviderError("no endpoint configured")
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/chat/completions"):
        return endpoint
    return endpoint + "/chat/completions"


def _content_text(message) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):                       # content parts
        parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        return "".join(part for part in parts if isinstance(part, str))
    if isinstance(message, dict) and isinstance(message.get("text"), str):
        return message["text"]
    return ""


@dataclass
class OpenAICompatibleProvider:
    connection: Connection
    api_key: str
    transport: Transport = urllib_transport
    json_mode: bool = False

    def complete(self, messages: Sequence[dict], *, cancel_event=None,
                 max_tokens: int | None = None) -> ProviderResponse:
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderError("cancelled", retryable=False)
        url = chat_url(self.connection.endpoint)
        body = {
            "model": self.connection.model,
            "messages": list(messages),
            "temperature": 0.2,
            "stream": False,
            "max_tokens": int(max_tokens or self.connection.max_output_tokens),
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json; charset=utf-8", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        started = time.monotonic()
        status, payload = self.transport(url, headers, encoded,
                                         float(self.connection.timeout_s or DEFAULT_TIMEOUT))
        latency = time.monotonic() - started
        if status in (401, 403):
            raise ProviderError("the provider rejected the credential", retryable=False, status=status)
        if status == 429 or 500 <= status < 600:
            raise ProviderError(f"provider returned HTTP {status}", retryable=True, status=status)
        if status != 200:
            detail = payload[:300].decode("utf-8", "replace") if payload else ""
            raise ProviderError(f"provider returned HTTP {status}: {detail}", retryable=False, status=status)
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ProviderError("provider response is not JSON", retryable=True) from None
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderError("provider response has no choices", retryable=True)
        text = _content_text(choices[0].get("message", choices[0]))
        if not text.strip():
            raise ProviderError("provider returned an empty message", retryable=True)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        logger.debug("provider %s answered in %.2fs (%s)", self.connection.name, latency,
                     "usage present" if usage else "no usage")
        return ProviderResponse(text=text, usage=usage, latency_s=latency)


def anthropic_url(endpoint: str) -> str:
    """The messages URL for a base endpoint or a full one."""
    endpoint = (endpoint or "").strip()
    if not endpoint:
        raise ProviderError("no endpoint configured")
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/messages"):
        return endpoint
    if endpoint.endswith("/v1"):
        return endpoint + "/messages"
    return endpoint + "/v1/messages"


def _anthropic_text(data) -> str:
    """The text parts of an Anthropic `content` list, concatenated."""
    blocks = data.get("content") if isinstance(data, dict) else None
    if not isinstance(blocks, list):
        return ""
    return "".join(block.get("text", "") for block in blocks
                   if isinstance(block, dict) and block.get("type") == "text")


@dataclass
class AnthropicProvider:
    """Anthropic Messages API (`POST /v1/messages`)."""

    connection: Connection
    api_key: str
    transport: Transport = urllib_transport
    json_mode: bool = False

    def complete(self, messages: Sequence[dict], *, cancel_event=None,
                 max_tokens: int | None = None) -> ProviderResponse:
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderError("cancelled", retryable=False)
        url = anthropic_url(self.connection.endpoint)
        system_parts: list[str] = []
        turns: list[dict] = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if role == "system":
                system_parts.append(content if isinstance(content, str) else str(content))
                continue
            turns.append({"role": "assistant" if role == "assistant" else "user",
                          "content": content})
        body = {
            "model": self.connection.model,
            "max_tokens": int(max_tokens or self.connection.max_output_tokens),
            "temperature": 0.2,
            "messages": turns,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json; charset=utf-8", "User-Agent": USER_AGENT,
                   "anthropic-version": "2023-06-01"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        started = time.monotonic()
        status, payload = self.transport(url, headers, encoded,
                                         float(self.connection.timeout_s or DEFAULT_TIMEOUT))
        latency = time.monotonic() - started
        if status in (401, 403):
            raise ProviderError("the provider rejected the credential", retryable=False, status=status)
        if status == 429 or 500 <= status < 600:
            raise ProviderError(f"provider returned HTTP {status}", retryable=True, status=status)
        if status != 200:
            detail = payload[:300].decode("utf-8", "replace") if payload else ""
            raise ProviderError(f"provider returned HTTP {status}: {detail}", retryable=False, status=status)
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ProviderError("provider response is not JSON", retryable=True) from None
        text = _anthropic_text(data)
        if not text.strip():
            raise ProviderError("provider returned an empty message", retryable=True)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        logger.debug("provider %s answered in %.2fs (%s)", self.connection.name, latency,
                     "usage present" if usage else "no usage")
        return ProviderResponse(text=text, usage=usage, latency_s=latency)


Responder = Callable[[Sequence[dict]], str]


class FakeProvider:
    """A provider that answers from a Python callable and records the prompts.

    `errors` is consumed first, one per call, so a test can make the first
    attempt fail and the retry succeed. Every call is kept in `calls`, which
    is what the prompt tests inspect.
    """

    def __init__(self, responder: Responder | None = None, errors: list[Exception] | None = None,
                 latency_s: float = 0.0):
        self.responder = responder or _echo_responder
        self.errors = list(errors or [])
        self.latency_s = latency_s
        self.calls: list[list[dict]] = []

    def complete(self, messages: Sequence[dict], *, cancel_event=None,
                 max_tokens: int | None = None) -> ProviderResponse:
        self.calls.append(list(messages))
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderError("cancelled")
        if self.errors:
            raise self.errors.pop(0)
        if self.latency_s:
            time.sleep(self.latency_s)
        return ProviderResponse(text=self.responder(messages), usage={"fake": True}, latency_s=self.latency_s)


def _echo_responder(messages: Sequence[dict]) -> str:
    """The fake's default: a structurally valid answer that keeps the source.

    It is intentionally not a translation -- a fake that invented English
    would hide a broken prompt behind plausible-looking output. Tests that
    care about the text pass their own responder.
    """
    try:
        payload = json.loads(messages[-1]["content"])
    except (KeyError, IndexError, TypeError, ValueError):
        return "{}"
    if payload.get("task") == "glossary":
        return json.dumps({"terms": []}, ensure_ascii=False)
    cues = [{"id": cue.get("id"), "text": cue.get("text"), "role": cue.get("role")}
            for cue in payload.get("cues", [])]
    return json.dumps({"cues": cues, "terms": [], "issues": []}, ensure_ascii=False)
"""Connection-local Responses continuation for the local desktop gateway."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

import httpx

from litellm.llms.chatgpt.common_utils import CHATGPT_API_BASE

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection

ENDPOINT: Final = CHATGPT_API_BASE + "/responses"
IDLE_SECONDS: Final = 300
MAX_IDLE: Final = 32


def fingerprint(items: object) -> bytes:
    return hashlib.sha256(
        json.dumps(items, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).digest()


@dataclass
class Saved:
    socket: ClientConnection
    identity: bytes
    response_id: str
    length: int
    digest: bytes
    expiry: asyncio.TimerHandle


class Sessions:
    def __init__(self) -> None:
        self.idle: dict[str, Saved] = {}

    def take(self, key: str) -> Saved | None:
        entry = self.idle.pop(key, None)
        if entry:
            entry.expiry.cancel()
        return entry

    def discard(self, key: str) -> None:
        entry = self.take(key)
        if entry:
            asyncio.create_task(entry.socket.close())

    def save(self, key: str, socket: ClientConnection, identity: bytes, response_id: str, history: list) -> None:
        digest = fingerprint(history)
        self.discard(key)
        if len(self.idle) >= MAX_IDLE:
            self.discard(next(iter(self.idle)))
        expiry = asyncio.get_running_loop().call_later(IDLE_SECONDS, self.discard, key, context=Context())
        self.idle[key] = Saved(socket, identity, response_id, len(history), digest, expiry)

    async def close(self) -> None:
        for entry in self.idle.values():
            entry.expiry.cancel()
        sockets = [entry.socket for entry in self.idle.values()]
        self.idle.clear()
        await asyncio.gather(*(socket.close() for socket in sockets))


current: Final[ContextVar[tuple[Sessions, str] | None]] = ContextVar("desktop_session", default=None)


@dataclass
class ResponseStream(httpx.AsyncByteStream):
    socket: ClientConnection
    first: dict
    items: list
    identity: bytes
    sessions: Sessions
    key: str
    timeout: float
    saved: bool = field(default=False, init=False)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        event = self.first
        output = []
        try:
            while True:
                kind = event.get("type")
                if kind == "response.output_item.done":
                    output.append(event["item"])
                if kind == "response.completed":
                    response = event["response"]
                    if not isinstance(response, dict):
                        raise ValueError("Invalid response.completed payload")
                    history = self.items + (response.get("output") or output)
                    if response.get("id") and len(history) > len(self.items):
                        self.sessions.save(self.key, self.socket, self.identity, response["id"], history)
                        self.saved = True
                yield b"data: " + json.dumps(event).encode() + b"\n\n"
                if kind in ("response.completed", "response.failed", "response.incomplete", "error"):
                    return
                event = await receive(self.socket, self.timeout)
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        if not self.saved:
            await self.socket.close()


async def receive(socket: ClientConnection, timeout: float) -> dict[str, object]:  # mutable-ok: decoded JSON event
    async with asyncio.timeout(timeout):
        while True:
            event = json.loads(await socket.recv())
            if event.get("type") not in ("rate_limits.updated", "codex.rate_limits"):
                return event


async def open_socket(url: str, headers: Mapping[str, str]) -> ClientConnection | None:
    from websockets.asyncio.client import connect
    from websockets.exceptions import InvalidHandshake, InvalidStatus

    class Direct(connect):
        def process_redirect(self, exc: Exception) -> Exception:
            return exc

    handshake = dict(headers)
    user_agent = handshake.pop("user-agent", None)
    try:
        return await Direct(
            url.replace("https://", "wss://", 1).replace("http://", "ws://", 1),
            user_agent_header=user_agent,
            additional_headers={**handshake, "OpenAI-Beta": "responses_websockets=2026-02-06"},
            proxy=None,
            compression=None,
            open_timeout=8,
            close_timeout=2,
            max_size=128 * 1024**2,
        )
    except InvalidStatus as exc:
        if exc.response.status_code in (401, 403, 429):
            httpx.Response(exc.response.status_code, request=httpx.Request("POST", url)).raise_for_status()
    except (OSError, InvalidHandshake):
        pass
    return None


def _error_status(status: object, code: object, error_type: object) -> int:
    if status:
        return status if isinstance(status, int) and 400 <= status < 600 else 502
    if code in ("rate_limit_exceeded", "usage_limit_reached"):
        return 429
    if code in ("server_error", "service_unavailable", "overloaded") or error_type == "server_error":
        return 503
    return 400


async def post(
    url: str, headers: Mapping[str, object], data: Mapping[str, object], timeout: float | httpx.Timeout | None
) -> httpx.Response | None:
    session = current.get()
    items = data.get("input")
    if session is None or url != ENDPOINT or not isinstance(items, list) or data.get("previous_response_id"):
        return None
    from websockets.protocol import State

    sessions, key = session
    safe = {
        k.lower(): v
        for k, v in headers.items()
        if isinstance(v, str)
        and k.lower() in ("authorization", "chatgpt-account-id", "originator", "session_id", "user-agent")
    }
    if not safe.get("authorization"):
        return None
    identity = fingerprint([data.get("model"), safe["authorization"], safe.get("chatgpt-account-id")])
    previous = sessions.take(key)
    payload = dict(data, type="response.create")
    if (
        previous
        and previous.socket.state is State.OPEN
        and previous.identity == identity
        and len(items) > previous.length
        and fingerprint(items[: previous.length]) == previous.digest
    ):
        socket = previous.socket
        payload.update(input=items[previous.length :], previous_response_id=previous.response_id)
    else:
        if previous:
            await previous.socket.close()
        socket = await open_socket(url, safe)
        if socket is None:
            return None

    seconds = (timeout.read if isinstance(timeout, httpx.Timeout) else timeout) or 600
    try:
        await socket.send(json.dumps(payload, ensure_ascii=False))
        request = httpx.Request("POST", url)
        try:
            first: Final = await receive(socket, seconds)
        except TimeoutError as exc:
            raise httpx.HTTPStatusError(
                "Subscription upstream read timed out",
                request=request,
                response=httpx.Response(504, request=request, text="Subscription upstream read timed out"),
            ) from exc
        if first.get("type") in ("error", "response.failed"):
            from litellm.litellm_core_utils.core_helpers import as_str_mapping

            response: Final = as_str_mapping(first.get("response")) or first
            error: Final[Mapping[str, object]] = as_str_mapping(response.get("error")) or {}
            code = error.get("code")
            message = str(error.get("message", "")).lower()
            missing = code == "previous_response_id_not_found" or (
                code == "invalid_request_error"
                and ("previous_response_id" in message or error.get("param") == "previous_response_id")
                and ("not found" in message or "expired" in message)
            )
            if "previous_response_id" in payload and missing:
                await socket.close()
                return None
            status: Final = _error_status(first.get("status") or error.get("status"), code, error.get("type"))
            httpx.Response(status, json={"error": error}, request=request).raise_for_status()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            request=request,
            stream=ResponseStream(socket, first, items, identity, sessions, key, seconds),
        )
    except BaseException:
        await socket.close()
        raise

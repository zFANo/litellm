"""Loopback transport for the Mac's built-in Codex provider."""

import argparse
import asyncio
import hmac
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from uuid import uuid4

import aiohttp
from aiohttp import web

from litellm.llms.chatgpt.managed_auth import read_private


@dataclass(frozen=True)
class Connection:
    auth_file: Path
    desktop_key: Path
    gateway: str


CONFIG = web.AppKey("config", Connection)
CLIENT = web.AppKey("client", aiohttp.ClientSession)
SOL = "gpt-6.2-sol"
MAX = 128 * 1024**2
LOG = logging.getLogger("bridge")


def authorized(request):
    if request.remote != "127.0.0.1" or "Origin" in request.headers:
        return False
    try:
        auth = json.loads(read_private(request.app[CONFIG].auth_file))
        token = auth["tokens"]["access_token"]
        provided = request.headers.getall("Authorization", [])
        return (
            auth.get("auth_mode") == "chatgpt"
            and bool(token)
            and len(provided) == 1
            and hmac.compare_digest(provided[0], "Bearer " + token)
        )
    except (ValueError, KeyError, OSError, TypeError):
        return False


def headers(request):
    try:
        key = read_private(request.app[CONFIG].desktop_key).strip()
    except OSError:
        raise web.HTTPServiceUnavailable() from None
    if not key:
        raise web.HTTPServiceUnavailable()
    return {"x-litellm-api-key": key, "Accept-Encoding": "identity"}


def prepare(body, request):
    # Codex embeds the prediction tag in serialized turn metadata on some transports.
    if not isinstance(body, dict):
        raise ValueError("Expected object")
    data = json.dumps(body.pop("client_metadata", None)) + request.headers.get("x-codex-turn-metadata", "")
    prediction = "composer_predictions" in data or "prediction_source_thread_id" in data
    if prediction:
        body["model"] = SOL
    model = body.get("model", "")
    if not isinstance(model, str) or not re.fullmatch(r"gpt-[0-9]+(?:\.[0-9]+)?(?:-[a-z0-9]+)*", model):
        raise ValueError("Unrecognized model")
    # Forward Responses fields only. Provider, deployment and credentials belong to the gateway.
    for k in body.keys() - {
        "model",
        "input",
        "instructions",
        "previous_response_id",
        "generate",
        "stream",
        "stream_options",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "reasoning",
        "text",
        "include",
        "store",
        "max_output_tokens",
        "max_tool_calls",
        "temperature",
        "top_p",
        "truncation",
        "service_tier",
        "prompt_cache_key",
        "prompt_cache_retention",
        "context_management",
        "safety_identifier",
    }:
        del body[k]
    return "prediction" if prediction else "turn"


async def sse(stream):
    buf = bytearray()
    async for chunk in stream.iter_any():
        buf.extend(chunk)
        start = 0
        while (end := buf.find(b"\n", start)) != -1:
            line = buf[start:end].rstrip(b"\r")
            start = end + 1
            if line.startswith(b"data:"):
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                if data:
                    yield json.loads(data)
        del buf[:start]
        if len(buf) > MAX:
            raise ValueError("Event too large")


async def fail(ws, status, code, message):
    LOG.warning("ws %s %s", status, code)
    default_type: Final = "invalid_request_error" if status < 500 else "server_error"
    error_type: Final = "rate_limit_error" if status == 429 else default_type
    await ws.send_json(
        {
            "type": "error",
            "status": status,
            "error": {
                "type": error_type,
                "code": code,
                "message": message,
            },
        }
    )


async def respond(ws, session, body, history, request):
    if body.pop("type", "") != "response.create":
        return await fail(ws, 400, "invalid_type", "Expected response.create")
    kind = prepare(body, request)
    model = body["model"]
    previous = body.pop("previous_response_id", None)
    items = body.get("input", [])
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list):
        return await fail(ws, 400, "invalid_input", "Expected text or an array")
    if previous:
        if previous != history.get("id") or model != history.get("model"):
            return await fail(ws, 400, "previous_response_id_not_found", "Resend the complete input")
        items = history["items"] + items
    if body.pop("generate", True) is False:
        rid = "resp_" + uuid4().hex
        history.update(id=rid, items=items, model=model, session=None)
        for state in ("created", "completed"):
            await ws.send_json(
                {
                    "type": "response." + state,
                    "response": {
                        "id": rid,
                        "object": "response",
                        "model": model,
                        "output": [],
                        "status": "completed" if state == "completed" else "in_progress",
                    },
                }
            )
        return
    body.update(input=items, stream=True)
    body.pop("stream_options", None)
    LOG.info("ws %s %s start previous=%s", kind, model, bool(previous))
    session_id = history.get("session") if previous else None
    session_id = session_id or uuid4().hex
    turn_headers = {**headers(request), "x-desktop-session": session_id}
    output = []
    async with session.post(
        request.app[CONFIG].gateway + "/v1/responses", json=body, headers=turn_headers, allow_redirects=False
    ) as res:
        if res.status != 200:
            if res.status == 504:
                return await fail(ws, 504, "request_timeout", "Upstream read timed out")
            if res.status == 503:
                return await fail(ws, 503, "service_unavailable", "Service unavailable")
            if res.status == 429:
                return await fail(ws, 429, "rate_limit_exceeded", "Rate limit exceeded")
            return await fail(ws, res.status, "gateway_error", f"LiteLLM returned HTTP {res.status}")
        async for event in sse(res.content):
            event_type = event.get("type")
            if event_type == "response.output_item.done":
                output.append(event["item"])
            if event_type == "response.completed":
                response = event["response"]
                history.update(
                    id=response["id"], model=model, session=session_id, items=items + (response.get("output") or output)
                )
            await ws.send_json(event)
            if event_type in ("response.completed", "response.failed", "response.incomplete", "error"):
                LOG.info("ws %s %s %s", kind, model, event_type)
                return
    await fail(ws, 502, "incomplete_stream", "LiteLLM stream ended early")


async def websocket(request, session):
    ws = web.WebSocketResponse(max_msg_size=MAX, heartbeat=45)
    await ws.prepare(request)
    history = {}
    current = None
    try:
        async for frame in ws:
            if frame.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                break
            if not authorized(request):
                await ws.close(code=1008)
                break
            try:
                data = frame.json()
                if not isinstance(data, dict):
                    raise ValueError
            except ValueError:
                await fail(ws, 400, "invalid_body", "Expected a JSON object")
                continue
            if current and not current.done():
                if data.get("type") != "response.cancel":
                    await fail(ws, 409, "in_progress", "One request at a time")
                    continue
                current.cancel()
                await asyncio.gather(current, return_exceptions=True)
                continue
            current = asyncio.create_task(deliver(ws, session, data, history, request))
    finally:
        if current:
            current.cancel()
            await asyncio.gather(current, return_exceptions=True)
    return ws


async def deliver(ws, session, body, history, request):
    try:
        await respond(ws, session, body, history, request)
    except Exception as exc:
        LOG.warning("ws failure %s", type(exc).__name__)
        if not ws.closed:
            await fail(ws, 502, "bridge_error", "Local gateway request failed")


async def handle(request):
    if not authorized(request):
        raise web.HTTPUnauthorized()
    session = request.app[CLIENT]
    if request.method == "GET" and request.path == "/v1/responses":
        return await websocket(request, session)
    body = None
    if request.method == "POST":
        try:
            body = await request.json()
            kind = prepare(body, request)
        except ValueError:
            raise web.HTTPBadRequest() from None
        LOG.info("http %s %s %s", request.path, kind, body["model"])
    params = {k: v for k, v in request.query.items() if k == "client_version"}
    try:
        async with session.request(
            request.method,
            request.app[CONFIG].gateway + request.path,
            params=params,
            headers=headers(request),
            json=body,
            allow_redirects=False,
        ) as res:
            allowed = ("Content-Type", "Cache-Control", "ETag", "Retry-After", "x-request-id")
            out = web.StreamResponse(
                status=res.status, headers={k: res.headers[k] for k in allowed if k in res.headers}
            )
            await out.prepare(request)
            async for chunk in res.content.iter_any():
                await out.write(chunk)
            return out
    except (aiohttp.ClientError, TimeoutError):
        raise web.HTTPBadGateway(text="LiteLLM unavailable") from None


async def client(app):
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=600)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False, cookie_jar=aiohttp.DummyCookieJar()) as session:
        app[CLIENT] = session
        yield


def application(config: Connection):
    app = web.Application(client_max_size=MAX)
    app[CONFIG] = config
    app.cleanup_ctx.append(client)
    app.router.add_get("/v1/models", handle, allow_head=False)
    app.router.add_get("/v1/responses", handle, allow_head=False)
    for path in ("/v1/responses", "/v1/responses/compact", "/v1/responses/input_tokens"):
        app.router.add_post(path, handle)
    return app


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth-file", type=Path, required=True)
    parser.add_argument("--desktop-key", type=Path, required=True)
    parser.add_argument("--gateway-port", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if args.port == args.gateway_port or not all(0 < port < 65536 for port in (args.port, args.gateway_port)):
        parser.error("Expected distinct loopback ports")
    config = Connection(args.auth_file, args.desktop_key, f"http://127.0.0.1:{args.gateway_port}")
    web.run_app(
        application(config),
        host="127.0.0.1",
        port=args.port,
        access_log=None,
        print=None,
        handler_cancellation=True,
        shutdown_timeout=5,
    )

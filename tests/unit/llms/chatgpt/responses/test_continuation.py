import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from websockets.asyncio.client import connect
from websockets.protocol import State

from litellm.llms.chatgpt.responses import continuation as ws


@pytest.fixture
def sockets(monkeypatch):
    connections = []

    async def dial():
        connection = AsyncMock()
        connection.state = State.OPEN
        connection.recv.return_value = json.dumps(
            {
                "type": "response.completed",
                "response": {"id": "resp_parent", "output": [CALL]},
            }
        )
        connections.append(connection)
        return connection

    monkeypatch.setattr(connect, "__await__", lambda self: dial().__await__())
    return connections


QUESTION = {"role": "user", "content": "Look it up"}
CALL = {"type": "function_call", "name": "lookup", "call_id": "call_a", "arguments": "{}"}
ANSWER = {"type": "function_call_output", "call_id": "call_a", "output": "done"}


async def turn(items, token="first", model="test"):
    return await ws.post(ws.ENDPOINT, {"Authorization": token}, {"input": items, "model": model, "stream": True}, 10)


@pytest_asyncio.fixture
async def active(sockets):
    sessions = ws.Sessions()
    token = ws.current.set((sessions, "thread"))
    try:
        response = await turn([QUESTION])
        await response.aread()
        yield sockets
    finally:
        ws.current.reset(token)
        await sessions.close()


@pytest.mark.asyncio
async def test_first_read_timeout_closes_socket_and_reports_timeout(active):
    active[0].recv.side_effect = TimeoutError()
    with pytest.raises(httpx.HTTPStatusError) as error:
        await turn([QUESTION, CALL, ANSWER])
    assert error.value.response.status_code == 504
    active[0].close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "status"), [("server_error", 503), ("rate_limit_exceeded", 429)])
async def test_statusless_upstream_error(active, code, status):
    active[0].recv.return_value = json.dumps({"type": "error", "error": {"code": code}})
    with pytest.raises(httpx.HTTPStatusError) as error:
        await turn([QUESTION, CALL, ANSWER])
    assert error.value.response.status_code == status
    active[0].close.assert_awaited_once()


@pytest.mark.asyncio
async def test_only_new_tool_result_crosses_the_socket(active):
    response = await turn([QUESTION, CALL, ANSWER])
    await response.aread()
    assert len(active) == 1
    payload = json.loads(active[0].send.await_args.args[0])
    assert payload["previous_response_id"] == "resp_parent"
    assert payload["input"] == [ANSWER]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["account", "model", "question", "output", "closed"])
async def test_replacement_never_carries_a_previous_id(active, change):
    history = [QUESTION, CALL, ANSWER]
    if change == "question":
        history[0] = {"role": "user", "content": "different"}
    if change == "output":
        history[1] = {**CALL, "arguments": "changed"}
    if change == "closed":
        active[0].state = State.CLOSED
    response = await turn(
        history, token="second" if change == "account" else "first", model="other" if change == "model" else "test"
    )
    await response.aread()
    assert len(active) == 2
    payload = json.loads(active[1].send.await_args.args[0])
    assert "previous_response_id" not in payload
    assert payload["input"] == history
    active[0].close.assert_awaited()


@pytest.mark.asyncio
async def test_no_session_keeps_the_http_transport(sockets):
    assert await turn([QUESTION]) is None
    assert not sockets


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["previous_response_id_not_found", "invalid_request_error"])
async def test_explicit_expiry_allows_full_http_input(active, code):
    active[0].recv.return_value = json.dumps(
        {"type": "error", "error": {"code": code, "message": "previous_response_id not found"}}
    )
    assert await turn([QUESTION, CALL, ANSWER]) is None
    active[0].close.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 429, 503])
async def test_preserve_status_without_replaying(active, status):
    active[0].recv.return_value = json.dumps({"type": "error", "status": status, "error": {"message": "failed"}})
    with pytest.raises(httpx.HTTPStatusError) as caught:
        await turn([QUESTION, CALL, ANSWER])
    assert caught.value.response.status_code == status
    assert active[0].send.await_count == 2


@pytest.mark.asyncio
async def test_cancel_after_partial_output_invalidates_connection(active):
    active[0].recv.side_effect = [
        json.dumps({"type": "response.output_text.delta", "delta": "partial"}),
        asyncio.CancelledError(),
    ]
    response = await turn([QUESTION, CALL, ANSWER])
    with pytest.raises(asyncio.CancelledError):
        await response.aread()
    active[0].close.assert_awaited()
    assert active[0].send.await_count == 2
    await (await turn([QUESTION, CALL, ANSWER])).aread()
    assert len(active) == 2

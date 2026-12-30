import asyncio
import json
from typing import Final

import httpx
import pytest

from litellm.proxy.common_utils.codex_model_catalog import (
    CodexCatalogRow,
    codex_models_response_json,
    local_catalog_order,
)
from litellm.proxy.common_utils.local_catalog import Conflict, Line, api_catalog, deployments


def test_numeric_order_preserves_other_slots_and_priorities() -> None:
    names: Final = ("gpt-6.2-b-api", "standalone", "gpt-6.2-b", "gpt-6.10-a", "gpt-6.2-a", "gpt-6")
    ordered: Final = local_catalog_order(tuple(CodexCatalogRow(id=name) for name in names))
    expected: Final = ("gpt-6.10-a", "standalone", "gpt-6.2-a", "gpt-6.2-b", "gpt-6.2-b-api", "gpt-6")
    body: Final = codex_models_response_json(ordered, stock={}, instructions="")
    assert body.listed == expected
    assert [row["priority"] for row in json.loads(body.json)["models"]] == list(range(len(names)))
    trimmed: Final = codex_models_response_json(
        ordered, stock={}, instructions="", byte_limit=len(body.json.encode()) - 1
    )
    assert trimmed.listed == expected[:-1]
    assert trimmed.left_out == expected[-1:]


def test_manual_credential_never_joins_default_deployments() -> None:
    lines: Final = tuple(
        Line(f"{kind}-{plan}", binding, f"{kind}-{plan}", prefix, order)
        for order, plan in enumerate((200, 100), 1)
        for kind, binding, prefix in (
            ("pro", "chatgpt_auth_file", "chatgpt/"),
            ("api", "litellm_credential_name", "openai/responses/"),
        )
    )
    routes: Final = deployments(lines, {"example": "Example"})
    assert len(routes) == 4
    for identifier, route in routes.items():
        assert route.params["order"] == (1 if identifier.endswith("-200") else 2)
        if route.alias == "example":
            assert route.params["model"] == "chatgpt/example"
            assert "litellm_credential_name" not in route.params
        else:
            assert route.alias == "example-api"
            assert route.label == "Example (API)"
            assert route.params["model"] == "openai/responses/example"
            assert "chatgpt_auth_file" not in route.params


@pytest.mark.parametrize("last_id", [None, "", "loop"])
def test_truncated_catalog_rejected(last_id: str | None) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "partial"}], "has_more": True, "last_id": last_id})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with pytest.raises(Conflict, match="pagination"):
                await api_catalog(client, "<API_KEY>")

    asyncio.run(run())

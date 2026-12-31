import asyncio
import json
from pathlib import Path
from typing import Final

import httpx
import pytest

from litellm.proxy.common_utils.codex_model_catalog import (
    CodexCatalogRow,
    codex_models_response_json,
    local_catalog_order,
)
from litellm.proxy.common_utils.local_catalog import Conflict, Line, api_catalog, deployments
from litellm.proxy.common_utils.local_subscriptions import MODEL_PREFERENCE, registered_deployments, registrations


def private_file(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload))
    path.chmod(0o600)


@pytest.fixture
def subscription(tmp_path: Path) -> Path:
    for plan in ("100", "200"):
        folder = tmp_path / f"chatgpt-pro-{plan}"
        folder.mkdir(mode=0o700)
        private_file(folder / "auth.json", {"account_id": plan})
    directory: Final = tmp_path / "subscriptions"
    directory.mkdir(mode=0o700)
    job: Final = directory / ("a" * 24)
    job.mkdir(mode=0o700)
    private_file(job / "auth.json", {"account_id": "third"})
    private_file(
        job / "registration.json",
        {"name": "third", "owner": "admin", "model": MODEL_PREFERENCE[0], "provider": "chatgpt"},
    )
    return job


def test_incomplete_registration_tracks_db_commit_without_referencing_source_files(
    tmp_path: Path, subscription: Path
) -> None:
    source: Final = tmp_path / "offline"
    identifier: Final = "local-subscription-" + subscription.name
    alias: Final = MODEL_PREFERENCE[0] + "-sub-" + subscription.name[:12]
    assert registered_deployments(tmp_path, source, {}) == {}
    routes: Final = registered_deployments(tmp_path, source, {identifier: alias})
    assert routes[identifier].alias == alias
    assert routes[identifier].params == {
        "model": "chatgpt/" + MODEL_PREFERENCE[0],
        "chatgpt_auth_file": str(source / "subscriptions" / subscription.name / "auth.json"),
    }


def test_registration_rejects_existing_pool_account(tmp_path: Path, subscription: Path) -> None:
    private_file(subscription / "auth.json", {"account_id": "200"})
    with pytest.raises(Conflict, match="duplicate"):
        registered_deployments(tmp_path, tmp_path, {"local-subscription-" + subscription.name: "alias"})


def test_registration_rejects_manual_alias(tmp_path: Path, subscription: Path) -> None:
    path: Final = subscription / "registration.json"
    private_file(path, {**json.loads(path.read_text()), "complete": True, "alias": MODEL_PREFERENCE[0] + "-api"})
    with pytest.raises(Conflict, match="alias"):
        registrations(tmp_path)


def test_registration_rejects_linked_directory(tmp_path: Path, subscription: Path) -> None:
    (subscription.parent / ("b" * 24)).symlink_to(subscription, target_is_directory=True)
    with pytest.raises(PermissionError):
        registrations(tmp_path)


def test_registration_skips_cancelled_job_but_rejects_partial_credentials(tmp_path: Path, subscription: Path) -> None:
    empty: Final = subscription.parent / ("b" * 24)
    empty.mkdir(mode=0o700)
    assert list(registrations(tmp_path)) == [subscription.name]
    private_file(empty / "auth.json", {"account_id": "interrupted"})
    with pytest.raises(Conflict, match="Incomplete"):
        registrations(tmp_path)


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
    assert len(routes) == 6
    assert {key for key, route in routes.items() if route.blocked} == {
        f"local-codex-auto-native-example-reserve-api-{plan}" for plan in (200, 100)
    }
    for identifier, route in routes.items():
        if route.blocked:
            assert route.params["api_base"] == "local-reserve://disabled"
            continue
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

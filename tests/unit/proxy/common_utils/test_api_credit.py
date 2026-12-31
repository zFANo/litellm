import asyncio
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.proxy.common_utils.api_credit import ApiCredits
from litellm.proxy.common_utils.subscription_fallback import SubscriptionFallback
from litellm.proxy.common_utils.subscription_routes import PREFIX
from litellm.proxy.common_utils.subscription_usage import SubscriptionUsage
from litellm.types.utils import CallTypes, CredentialItem


@pytest.fixture
def credits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ApiCredits:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name=name, credential_values={"api_key": "sk-example-" + name}, credential_info={}
            )
            for name in ("first", "second")
        ],
    )
    usage: Final = SubscriptionUsage(tmp_path)
    usage.api = ApiCredits(usage, {"api-200": "first", "api-100": "second"}, "")
    return usage.api


def config(credits: ApiCredits, initial: str = "0.30") -> dict[str, object]:
    return {"name": "first", "total": "5", "initial": initial, "revision": credits.status()[0]["revision"]}


def test_single_balance_across_routes_and_restart(credits: ApiCredits, tmp_path: Path) -> None:
    params: Final = {"litellm_credential_name": "first", "litellm_call_id": "a"}
    manual: Final = PREFIX + "one-api-200"
    reserve: Final = PREFIX + "two-reserve-api-200"
    assert credits.allowed(manual, params)
    assert credits.reset(config(credits))
    assert credits.allowed(manual, params, send=True)
    assert credits.allowed(reserve, {**params, "litellm_call_id": "b"}, send=True)
    credits.settle("a", manual, 0.1)
    credits.settle("a", manual, 0.1)
    credits.settle("b", manual, 1.0)
    assert credits.status()[0]["remaining"] == "0.20"
    resumed: Final = ApiCredits(SubscriptionUsage(tmp_path), credits.names, "")
    resumed.settle("b", reserve, Decimal("0.2"))
    assert not resumed.allowed(manual, params)
    assert not resumed.allowed(reserve, params)
    assert resumed.allowed(PREFIX + "one-api-100", {"litellm_credential_name": "second"})
    assert "sk-example" not in str(resumed.status()) + credits.usage.path.read_text()


def test_reset_discards_previous_cycle_and_rejects_stale_page(credits: ApiCredits) -> None:
    stale: Final = config(credits)
    assert credits.reset(stale)
    assert not credits.reset(stale)
    assert credits.allowed("manual", {"litellm_credential_name": "first", "litellm_call_id": "a"}, send=True)
    assert credits.reset(config(credits, "2"))
    credits.settle("a", "manual", 0.1)
    assert credits.status()[0]["remaining"] == "2"


def test_replaced_credential_gets_its_own_balance(credits: ApiCredits, monkeypatch: pytest.MonkeyPatch) -> None:
    assert credits.reset(config(credits, "0"))
    previous: Final = config(credits)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="first", credential_values={"api_key": "sk-replaced"}, credential_info={})],
    )
    assert not credits.reset(previous)
    assert credits.status()[0]["total"] is None
    assert credits.allowed(PREFIX + "one-api-200", {"litellm_credential_name": "first"})


@pytest.mark.parametrize("initial", ["5.01", "-1", "1e2", "NaN", "", True, None, "0.0000000001"])
def test_reject_invalid_amounts(credits: ApiCredits, initial: object) -> None:
    with pytest.raises(ValueError):
        credits.reset({**config(credits), "initial": initial})
    assert credits.status()[0]["total"] is None


def test_failed_stream_debits_and_blocks_at_send_time(credits: ApiCredits) -> None:
    guard: Final = SubscriptionFallback((), None)
    guard.usage = credits.usage
    model: Final = PREFIX + "one-api-200"
    data: Final = {"model_info": {"id": model}, "litellm_credential_name": "first", "litellm_call_id": "partial"}
    assert credits.reset(config(credits))
    asyncio.run(guard.async_pre_call_deployment_hook(data, CallTypes.aresponses))
    logged: Final = {
        "litellm_call_id": "partial",
        "standard_logging_object": {"model_id": model, "response_cost": 0.31},
    }
    now: Final = datetime(2026, 1, 1)
    asyncio.run(guard.async_log_failure_event(logged, None, now, now))
    assert credits.status()[0]["remaining"] == "0"
    assert credits.status()[0]["spent"] == "0.31"
    with pytest.raises(PermissionError):
        asyncio.run(guard.async_pre_call_deployment_hook(data, CallTypes.aresponses))


@pytest.mark.parametrize("bridge", [CallTypes.acompletion, CallTypes.anthropic_messages])
def test_only_the_upstream_call_is_pending(credits: ApiCredits, bridge: CallTypes) -> None:
    guard: Final = SubscriptionFallback((), None)
    guard.usage = credits.usage
    model: Final = PREFIX + "one-api-200"
    params: Final = {"model_info": {"id": model}, "litellm_credential_name": "first", "litellm_call_id": "outer"}
    assert credits.reset(config(credits))
    asyncio.run(guard.async_pre_call_deployment_hook(params, bridge))
    assert credits.status()[0]["pending"] == 0
    with pytest.raises(PermissionError):
        asyncio.run(guard.async_pre_call_deployment_hook({**params, "api_key": "different"}, CallTypes.aresponses))
    assert credits.status()[0]["pending"] == 0
    inner: Final = {**params, "litellm_call_id": "inner"}
    asyncio.run(guard.async_pre_call_deployment_hook(inner, CallTypes.aresponses))
    assert credits.status()[0]["pending"] == 1
    credits.settle("inner", model, 0.30)
    assert credits.status()[0]["pending"] == 0
    assert not guard.allowed(model, None, params)
    with pytest.raises(PermissionError):
        asyncio.run(guard.async_pre_call_deployment_hook(params, bridge))


def test_float_tail_cannot_keep_exhausted_key_available(credits: ApiCredits) -> None:
    params: Final = {"litellm_credential_name": "first", "litellm_call_id": "long"}
    assert credits.reset(config(credits, "1.903807"))
    assert credits.allowed("manual", params, send=True)
    credits.settle("long", "manual", 1.9038069999999998)
    assert Decimal(str(credits.status()[0]["remaining"])) == 0
    assert not credits.allowed("manual", params)


def test_direct_chat_debits_named_key_for_non_openai_provider(credits: ApiCredits) -> None:
    guard: Final = SubscriptionFallback((), None)
    guard.usage = credits.usage
    assert credits.reset(config(credits))
    params: Final = {
        "model": "cerebras/test",
        "model_info": {"id": "direct-chat"},
        "litellm_credential_name": "first",
        "litellm_call_id": "chat",
    }
    asyncio.run(guard.async_pre_call_deployment_hook(params, CallTypes.acompletion))
    credits.logged(
        {"litellm_call_id": "chat", "standard_logging_object": {"model_id": "direct-chat", "response_cost": 0.2}}
    )
    assert credits.status()[0]["remaining"] == "0.10"

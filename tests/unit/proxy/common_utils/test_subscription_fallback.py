import asyncio
from typing import Final

import pytest

from litellm.proxy.common_utils.local_catalog import Line, deployments
from litellm.proxy.common_utils.subscription_fallback import DISABLED_BASE, PREFIX, SubscriptionFallback
from litellm.types.utils import CallTypes

MODEL: Final = "example"
OTHER: Final = "other"
LINES: Final = (
    Line("pro-200", "chatgpt_auth_file", "first", "chatgpt/", 1),
    Line("pro-100", "chatgpt_auth_file", "second", "chatgpt/", 2),
    Line("api-200", "litellm_credential_name", "primary", "openai/responses/", 1),
    Line("api-100", "litellm_credential_name", "secondary", "openai/responses/", 2),
)
ROUTES: Final = deployments(LINES, {MODEL: "Example", OTHER: "Other"}, reserves=True)


class Clock:
    now: float = 0

    def __call__(self) -> float:
        return self.now


class Limited(Exception):
    status_code = 429


def make_guard(clock: Clock) -> SubscriptionFallback:
    guard: Final = SubscriptionFallback(LINES, 12345, clock)
    guard.publish(ROUTES)
    return guard


def attempt(suffix: str, model: str = MODEL) -> dict[str, object]:
    identifier: Final = f"{PREFIX}{model}-{suffix}"
    route: Final = ROUTES[identifier]
    return {
        **route.params,
        "model_info": {"id": identifier},
        "litellm_metadata": {"model_group": route.alias},
        "custom_llm_provider": "chatgpt" if suffix.startswith("pro") else "openai",
    }


def limited(guard: SubscriptionFallback, suffix: str, model: str = MODEL) -> None:
    asyncio.run(guard.async_post_call_failure_deployment_hook(attempt(suffix, model), Limited(), CallTypes.aresponses))


def test_classifier_subcall_uses_router_group_without_discarding_conflicts() -> None:
    guard: Final = make_guard(Clock())
    request: Final = attempt("pro-200")
    request["metadata"] = request["litellm_metadata"]
    request["litellm_metadata"] = {"user_api_key_end_user_id": "test"}
    assert asyncio.run(guard.async_pre_call_deployment_hook(request, CallTypes.acompletion)) is None
    request["litellm_metadata"] = {"model_group": OTHER}
    with pytest.raises(PermissionError):
        asyncio.run(guard.async_pre_call_deployment_hook(request, CallTypes.acompletion))


def test_cross_request_window_and_send_time_expiry() -> None:
    clock: Final = Clock()
    guard: Final = make_guard(clock)
    limited(guard, "pro-200")
    limited(guard, "pro-200")
    limited(guard, "pro-100", OTHER)
    assert not guard.ready(MODEL)
    assert not guard.ready(OTHER)
    clock.now = 59
    limited(guard, "pro-100")
    assert guard.ready(MODEL)
    reserve: Final = attempt("reserve-api-200")
    row: Final = {"model_info": reserve["model_info"], "litellm_params": reserve, "model_name": MODEL}
    assert asyncio.run(guard.async_filter_deployments(MODEL, [row])) == [row]
    assert not make_guard(clock).ready(MODEL)
    clock.now = 60
    assert not guard.ready(MODEL)
    assert not asyncio.run(guard.async_filter_deployments(MODEL, [row]))
    with pytest.raises(PermissionError):
        asyncio.run(guard.async_pre_call_deployment_hook(reserve, CallTypes.aresponses))


@pytest.mark.parametrize("suffix", ["pro-200", "pro-100"])
def test_completion_and_other_failure_close_reserve(suffix: str) -> None:
    guard: Final = make_guard(Clock())
    limited(guard, "pro-200")
    limited(guard, "pro-100")
    assert guard.ready(MODEL)
    metadata: Final = {"model_info": attempt(suffix)["model_info"]}
    completed: Final = {"litellm_params": {"metadata": metadata}}
    asyncio.run(guard.async_post_call_success_deployment_hook(completed, object(), CallTypes.responses))
    assert not guard.ready(MODEL)
    limited(guard, suffix)
    assert guard.ready(MODEL)
    asyncio.run(guard.async_post_call_failure_deployment_hook(attempt(suffix), TimeoutError(), CallTypes.aresponses))
    assert not guard.ready(MODEL)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_info", {}),
        ("model_info", {"id": "unrelated"}),
        ("litellm_metadata", {"model_group": "example-api"}),
        ("model", "openai/responses/other"),
        ("order", 1),
        ("litellm_credential_name", "secondary"),
        ("custom_llm_provider", "chatgpt"),
        ("api_base", "http://127.0.0.1:1"),
        ("api_key", "<OVERRIDE>"),
    ],
)
def test_drift_rejected_even_with_two_limits(field: str, value: object) -> None:
    guard: Final = make_guard(Clock())
    limited(guard, "pro-200")
    limited(guard, "pro-100")
    reserve: Final = attempt("reserve-api-200")
    assert reserve["api_base"] == DISABLED_BASE
    assert guard.allowed(f"{PREFIX}{MODEL}-reserve-api-200", MODEL, reserve)
    changed: Final = {**reserve, field: value}
    with pytest.raises(PermissionError):
        asyncio.run(guard.async_pre_call_deployment_hook(changed, CallTypes.aresponses))
    if field == "model_info":
        assert not guard.ready(MODEL)


def test_chat_bridge_still_requires_matching_credential_and_both_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

    monkeypatch.setattr(CredentialAccessor, "get_credential_values", lambda name: {"api_key": name})
    guard: Final = make_guard(Clock())
    inner: Final = attempt("reserve-api-200")
    identifier: Final = f"{PREFIX}{MODEL}-reserve-api-200"
    inner.pop("order")
    inner.update(model=f"openai/{MODEL}", api_key="primary")
    limited(guard, "pro-200")
    assert not guard.allowed(identifier, MODEL, inner, CallTypes.aresponses)
    limited(guard, "pro-100")
    assert guard.allowed(identifier, MODEL, inner, CallTypes.aresponses)
    assert not guard.allowed(identifier, MODEL, inner, CallTypes.acompletion)
    assert not guard.allowed(identifier, MODEL, {**inner, "api_key": "secondary"}, CallTypes.aresponses)
    assert not guard.allowed(identifier, MODEL, {**inner, "model": "openai/other"}, CallTypes.aresponses)


def test_unregistered_guard_cannot_activate_reserve() -> None:
    guard: Final = make_guard(Clock())
    limited(guard, "pro-200")
    limited(guard, "pro-100")
    with pytest.raises(PermissionError):
        asyncio.run(guard.async_pre_call_deployment_hook(attempt("reserve-api-100"), CallTypes.aresponses))


def test_opt_in_destination_only_replaces_sentinel_inside_window() -> None:
    import litellm

    clock: Final = Clock()
    guard: Final = SubscriptionFallback(LINES, "openai", clock)
    guard.publish(ROUTES)
    request: Final = attempt("reserve-api-200")
    litellm.logging_callback_manager.add_litellm_callback(guard)
    try:
        limited(guard, "pro-200")
        with pytest.raises(PermissionError):
            asyncio.run(guard.async_pre_call_deployment_hook(request, CallTypes.aresponses))
        limited(guard, "pro-200")
        limited(guard, "pro-100")
        outgoing: Final = asyncio.run(guard.async_pre_call_deployment_hook(request, CallTypes.aresponses))
        assert outgoing and outgoing["api_base"] == "https://api.openai.com/v1"
        assert request["api_base"] == DISABLED_BASE
        clock.now = 60
        with pytest.raises(PermissionError):
            asyncio.run(guard.async_pre_call_deployment_hook(request, CallTypes.aresponses))
    finally:
        litellm.logging_callback_manager.remove_callback_from_list_by_object(
            litellm.callbacks, guard, require_self=False
        )

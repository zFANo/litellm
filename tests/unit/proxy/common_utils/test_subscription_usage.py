import asyncio
from pathlib import Path

import pytest

from litellm.proxy.common_utils.subscription_fallback import PREFIX, SubscriptionFallback
from litellm.proxy.common_utils.subscription_usage import Settings, SubscriptionUsage, Usage
from litellm.types.utils import CallTypes


def window(seconds: int, used: float) -> dict[str, object]:
    return {"limit_window_seconds": seconds, "used_percent": used, "reset_at": 2000000000}


def test_duration_survives_reordering_and_early_reset(tmp_path: Path) -> None:
    usage = SubscriptionUsage(tmp_path)
    key = usage.register(tmp_path / "chatgpt-pro-200/auth.json")
    week = window(604800, 80)
    short = window(18000, 40)
    usage.samples[key] = Usage.model_validate(
        {"rate_limit": {"primary_window": week, "secondary_window": short}}
    ).percentages()
    usage.configure({"id": key, "limits": {"18000": 45, "604800": 80}})
    assert usage.state(key) == "limited"
    usage.samples[key] = Usage.model_validate(
        {"rate_limit": {"primary_window": short, "secondary_window": window(604800, 0)}}
    ).percentages()
    assert usage.state(key) == "ok"
    usage.samples[key] = {"604800": 1}
    assert usage.state(key) == "paused"
    assert SubscriptionUsage(tmp_path).state(key) == "paused"


@pytest.mark.parametrize("value", [-1, 101, True, "50", None, float("nan")])
def test_invalid_percent_is_not_zero(value: object) -> None:
    with pytest.raises(ValueError):
        Usage.model_validate({"rate_limit": {"primary_window": {"limit_window_seconds": 18000, "used_percent": value}}})


@pytest.mark.parametrize("windows", [{}, {"primary_window": window(7200, 2), "secondary_window": window(7200, 80)}])
def test_ambiguous_usage_is_rejected(windows: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Usage.model_validate({"rate_limit": windows}).percentages()


def test_no_reserve_and_send_time_recheck(tmp_path: Path) -> None:
    usage = SubscriptionUsage(tmp_path)
    path = tmp_path / "chatgpt-pro-200/auth.json"
    account = usage.register(path)
    usage.samples[account] = {"604800": 80}
    guard = SubscriptionFallback((), None)
    guard.usage = usage
    row = {"model_info": {"id": PREFIX + "one-pro-200"}, "litellm_params": {"chatgpt_auth_file": str(path)}}
    assert asyncio.run(guard.async_filter_deployments("one", [row])) == [row]
    usage.configure({"id": account, "limits": {"604800": 80}})
    assert not asyncio.run(guard.async_filter_deployments("one", [row]))
    with pytest.raises(PermissionError):
        asyncio.run(guard.async_pre_call_deployment_hook({"chatgpt_auth_file": str(path)}, CallTypes.aresponses))
    assert guard.allowed(PREFIX + "one-api-200", "one-api", {})
    assert not guard.allowed(PREFIX + "one-reserve-api-200", "one", {})


def test_failed_observation_cannot_unlock_paid_route(tmp_path: Path) -> None:
    usage = SubscriptionUsage(tmp_path)
    guard = SubscriptionFallback((), 12345)
    guard.usage = usage
    for plan in (200, 100):
        key = usage.register(tmp_path / f"chatgpt-pro-{plan}/auth.json")
        usage.samples[key] = {"604800": 81}
        usage.configure({"id": key, "limits": {"604800": 80}})
    assert not guard.ready("one")
    usage.save(Settings(accounts=usage.settings.accounts, reserve_on_limit=True))
    assert guard.ready("one")
    usage.failed.add("chatgpt-pro-100")
    assert not guard.ready("one")
    assert usage.state("chatgpt-pro-100") == "paused"


def test_private_cache_throttles_failed_refresh_and_separates_accounts(tmp_path: Path) -> None:
    import json

    from litellm.proxy.common_utils.provider_cache import INTERVAL, Observation, query

    assert INTERVAL == 1800
    calls = []

    async def fetch() -> dict[str, float]:
        calls.append(True)
        if len(calls) == 3:
            raise TimeoutError
        return {"604800": float(len(calls))}

    async def scenario() -> None:
        schema = Observation[dict[str, float]]
        first = await query(tmp_path, "usage", "first", schema, fetch)
        assert (await query(tmp_path, "usage", "first", schema, fetch)) == first
        assert first.current() == {"604800": 1.0}
        (path,) = tmp_path.glob("usage-*.json")
        assert path.stat().st_mode & 0o077 == 0
        assert (await query(tmp_path, "usage", "second", schema, fetch)).current() == {"604800": 2.0}
        expired = json.loads(path.read_text())
        expired["attempted"] -= INTERVAL
        path.write_text(json.dumps(expired))
        with pytest.raises(TimeoutError):
            await query(tmp_path, "usage", "first", schema, fetch)
        cached = await query(tmp_path, "usage", "first", schema, fetch)
        assert cached.value == first.value
        with pytest.raises(ValueError):
            cached.current()
        assert len(calls) == 3

    asyncio.run(scenario())

import asyncio
from pathlib import Path
from typing import Final

import pytest

from litellm.llms.chatgpt.authenticator import register_file_authenticator
from litellm.llms.chatgpt.managed_auth import ManagedAuthenticator
from litellm.proxy.common_utils import provider_cache
from litellm.proxy.common_utils.subscription_fallback import PREFIX, SubscriptionFallback
from litellm.proxy.common_utils.subscription_usage import Settings, SubscriptionUsage, Usage
from litellm.types.utils import CallTypes


def window(seconds: int, used: float) -> dict[str, object]:
    return {"limit_window_seconds": seconds, "used_percent": used, "reset_at": 2000000000}


def test_restart_keeps_exhausted_account_paused_until_usage_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth: Final = tmp_path / "chatgpt-pro-200" / "auth.json"
    auth.parent.mkdir()
    auth.write_text('{"account_id":"first"}')
    auth.chmod(0o600)
    register_file_authenticator(ManagedAuthenticator(auth))

    async def exhausted() -> dict[str, float]:
        return {"604800": 100.0}

    monkeypatch.setattr(provider_cache, "time", lambda: 1000)
    asyncio.run(
        provider_cache.query(tmp_path, "usage", "first", provider_cache.Observation[dict[str, float]], exhausted)
    )
    warm: Final = SubscriptionUsage(tmp_path)
    account: Final = warm.register(auth)
    assert warm.state(account) == "limited"
    monkeypatch.setattr(provider_cache, "time", lambda: 1000 + provider_cache.INTERVAL)
    expired: Final = SubscriptionUsage(tmp_path)
    expired.register(auth)
    assert expired.state(account) == "paused"
    assert expired.status(account)["usage"] == [{"seconds": 604800, "used": 100.0, "limit": 100}]


def test_stale_form_cannot_overwrite_a_new_limit(tmp_path: Path) -> None:
    usage: Final = SubscriptionUsage(tmp_path)
    account: Final = usage.register(tmp_path / "chatgpt-pro-200/auth.json")
    usage.samples[account] = {"18000": 10, "604800": 74}
    previous: Final = {"18000": 100, "604800": 100}
    limits: Final = {"18000": 91, "604800": 73}
    usage.configure({"id": account, "limits": limits, "previous": previous})
    with pytest.raises(ValueError, match="changed"):
        usage.configure({"id": account, "limits": {"18000": 92, "604800": 100}, "previous": previous})
    assert usage.state(account) == "limited"
    assert SubscriptionUsage(tmp_path).settings.accounts == {account: limits}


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

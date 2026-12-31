from __future__ import annotations

from pathlib import Path
from typing import Final

import httpx
import pytest

from litellm.proxy.common_utils import local_pricing as pricing

MODEL: Final = "test-model"
GROUPS: Final = (MODEL, MODEL + "-api")


@pytest.mark.asyncio
async def test_daily_refresh_keeps_last_success_and_manual_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[str] = []
    live: dict[str, dict[str, float]] = {}
    clock = [100000.0]

    async def get(client: httpx.AsyncClient, url: str) -> httpx.Response:
        requests.append(url)
        row = {field: len(requests) / 1_000_000 for field in pricing.COLUMNS}
        if len(requests) == 3:
            row.pop("output_cost_per_token")
        return httpx.Response(
            200, request=httpx.Request("GET", url), json={MODEL: {"litellm_provider": "openai", **row}}
        )

    def publish(rows: dict[str, dict[str, float]], *, persist_across_reloads: bool) -> None:
        live.update(rows)

    monkeypatch.setattr(pricing, "time", lambda: clock[0])
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(pricing.litellm, "register_model", publish)
    prices = pricing.LocalPricing(tmp_path)
    prices.catalog(GROUPS)
    await prices.refresh()
    assert live[MODEL]["input_cost_per_token"] == 1e-6
    first = prices.info(MODEL)["local_pricing"]
    assert isinstance(first, dict)
    change = {"model": MODEL, "revision": first["revision"], "per_million": [3, 0, 12, 6, 0, 18]}
    assert prices.edit(change)
    assert not prices.edit(change)
    clock[0] += 86399
    restored = pricing.LocalPricing(tmp_path)
    restored.catalog(GROUPS)
    await restored.refresh()
    assert len(requests) == 1
    clock[0] += 1
    await restored.refresh()
    assert live[MODEL]["input_cost_per_token"] == 3e-6
    assert live[MODEL]["cache_read_input_token_cost"] == 0
    assert restored.info(MODEL) == restored.info(MODEL + "-api")
    current = restored.info(MODEL)["local_pricing"]
    assert isinstance(current, dict)
    assert restored.edit({"model": MODEL, "revision": current["revision"], "per_million": None})
    assert live[MODEL]["input_cost_per_token"] == 2e-6
    clock[0] += 86400
    await restored.refresh()
    again = pricing.LocalPricing(tmp_path)
    again.catalog(GROUPS)
    await again.refresh()
    assert requests == [pricing.PRICE_URL] * 3
    assert again.table.attempted > again.table.updated
    assert live[MODEL]["input_cost_per_token"] == 2e-6


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), "1", None])
def test_invalid_rate_cannot_replace_valid_prices(value: object) -> None:
    row: Final = {"litellm_provider": "openai", **dict.fromkeys(pricing.COLUMNS, 1e-6), "input_cost_per_token": value}
    with pytest.raises(ValueError, match="pricing"):
        pricing.download_rows({MODEL: row}, {MODEL})


def test_failed_write_does_not_publish_new_rates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prices = pricing.LocalPricing(tmp_path)
    prices.catalog(GROUPS)
    monkeypatch.setattr(prices, "publish", lambda table: pytest.fail("Published unsaved prices"))
    prices.path.mkdir()
    with pytest.raises(OSError):
        prices.save(pricing.PriceTable(official={MODEL: dict.fromkeys(pricing.COLUMNS, 1e-6)}))
    assert not prices.table.official

"""Provider-specific Standard rates for the single-worker local gateway."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from collections.abc import Iterable, Mapping
from decimal import Decimal
from pathlib import Path
from time import time
from typing import Annotated, Final

import httpx
from pydantic import BaseModel, Field, field_validator

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.llms.chatgpt.managed_auth import _replace, read_private
from litellm.proxy.common_utils.usage_cost import FIELDS, prices

PRICE_FILE: Final = "model-pricing.json"
PRICE_URL: Final = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
DAY: Final = 86400
LONG: Final = "_above_272k_tokens"
COLUMNS: Final = tuple(FIELDS[name] + suffix for suffix in ("", LONG) for name in ("input", "cached", "output"))
Rate = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]


class PriceTable(BaseModel, frozen=True, strict=True, extra="forbid", allow_inf_nan=False):
    attempted: float = 0
    updated: float = 0
    synced: dict[str, float] = Field(default_factory=dict)
    official: dict[str, dict[str, Rate]] = Field(default_factory=dict)
    manual: dict[str, dict[str, Rate]] = Field(default_factory=dict)

    @field_validator("official", "manual")
    @classmethod
    def complete(cls, rows: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        if any(set(row) != set(COLUMNS) for row in rows.values()):
            raise ValueError("Incomplete pricing")
        return rows


class Edit(BaseModel, frozen=True, strict=True, extra="forbid"):
    provider: str = "openai"
    model: str
    revision: str
    per_million: list[Rate] | None

    @field_validator("per_million")
    @classmethod
    def check_values(cls, values: list[float] | None) -> list[float] | None:
        if values is not None and (
            len(values) != len(COLUMNS) or any(v >= 1e9 or Decimal(str(v)) * 1_000_000_000 % 1 != 0 for v in values)
        ):
            raise ValueError("Invalid price precision")
        return values


def price_key(provider: str, model: str) -> str:
    # Existing unqualified entries belong exclusively to the original OpenAI catalog.
    return model if provider == "openai" and "/" not in model else f"{provider}/{model}"


def split_key(key: str) -> tuple[str, str]:
    provider, _, model = key.partition("/")
    return (provider, model) if model else ("openai", key)


def deployment_price(deployment: Mapping[str, object]) -> str | None:
    params: Final = as_str_mapping(deployment.get("litellm_params")) or {}
    info: Final = as_str_mapping(deployment.get("model_info")) or {}
    model: Final = params.get("model")
    custom: Final = params.get("custom_llm_provider")
    if not isinstance(model, str) or "*" in model or info.get("mode") not in (None, "chat", "responses", "completion"):
        return None
    try:
        name, transport = resolve_model_and_provider_for_metadata(
            model=model, custom_llm_provider=custom if isinstance(custom, str) else None
        )
    except (litellm.BadRequestError, ValueError):
        return None
    provider: Final = info.get("pricing_provider") or transport
    if not isinstance(provider, str) or not provider or "/" in provider:
        return None
    base: Final = info.get("base_model") or params.get("base_model")
    slug: Final = (
        base.removeprefix(provider + "/") if isinstance(base, str) and base else name.removeprefix("responses/")
    )
    return price_key("openai" if provider == "chatgpt" else provider, slug)


def rates_for(data: Mapping[str, object], key: str, previous: Mapping[str, float] | None = None) -> dict[str, float]:
    provider, model = split_key(key)
    row: Final = as_str_mapping(data.get(f"{provider}/{model}")) or as_str_mapping(data.get(model))
    if not row or row.get("litellm_provider") != provider:
        return {}
    # Flat tariffs without a cache discount charge all input at the ordinary rate.
    flat: Final = not any(field in row for field in COLUMNS[3:])
    if previous and flat:
        if any(previous[k] != previous[k + LONG] for k in COLUMNS[:3]):
            return {}
        if COLUMNS[1] not in row and previous[COLUMNS[1]] != previous[COLUMNS[0]]:
            return {}
    fields: Final = COLUMNS[:3] if flat else COLUMNS
    values: Final = {k: row.get(k, row.get(COLUMNS[0]) if flat and k == COLUMNS[1] else None) for k in fields}
    if any(type(v) not in (int, float, Decimal) for v in values.values()):
        return {}
    try:
        rates: Final = {k: float(str(v)) for k, v in values.items()}
    except (ValueError, OverflowError):
        return {}
    if any(not math.isfinite(v) or v < 0 for v in rates.values()) or not any(rates.values()):
        return {}
    return {**rates, **{k + LONG: v for k, v in rates.items()}} if flat else rates


def download_rows(
    document: object, models: set[str], previous: Mapping[str, dict[str, float]] | None = None
) -> dict[str, dict[str, float]]:
    data: Final = as_str_mapping(document) or {}
    result: Final = {
        key: rates for key in models if (rates := rates_for(data, key, previous.get(key) if previous else None))
    }
    if not result:
        raise ValueError("No valid pricing")
    return result


class LocalPricing:
    def __init__(self, private: Path):
        self.path = private / PRICE_FILE
        self.table = PriceTable.model_validate_json(read_private(self.path)) if self.path.exists() else PriceTable()
        self.groups: dict[str, set[str]] = {}
        self.models: set[str] = set()

    def catalog(self, deployments: Iterable[Mapping[str, object]]) -> None:
        groups: Final[dict[str, set[str]]] = {}
        for deployment in deployments:
            name: Final = deployment.get("model_name")
            key: Final = deployment_price(deployment)
            if isinstance(name, str) and key:
                groups.setdefault(name, set()).add(key)
        self.groups = groups
        self.models = set().union(*groups.values())
        self.publish(self.table)

    def effective(self, model: str, table: PriceTable) -> dict[str, float]:
        if model in table.manual:
            return table.manual[model]
        if model in table.official:
            return table.official[model]
        return rates_for(prices()[0], model)

    def publish(self, table: PriceTable) -> None:
        rows: Final = {
            model: {**row, "litellm_provider": split_key(model)[0]}
            for model in self.models
            if (row := self.effective(model, table))
        }
        if rows:
            litellm.register_model(rows, persist_across_reloads=False)
        self.table = table

    def save(self, table: PriceTable) -> None:
        previous: Final = self.table
        _replace(self.path, table.model_dump(mode="json"))
        try:
            self.publish(table)
        except (ValueError, RuntimeError):
            _replace(self.path, previous.model_dump(mode="json"))
            self.publish(previous)
            raise

    def info(self, group: str) -> dict[str, object]:
        keys: Final = sorted(self.groups.get(group, ()))
        if not keys:
            return {}
        quotes: Final = [self.quote(key) for key in keys]
        row: Final = self.effective(keys[0], self.table) if len(keys) == 1 else {}
        return {
            "input_cost_per_token": row.get(COLUMNS[0]),
            "output_cost_per_token": row.get(COLUMNS[2]),
            "local_pricing": quotes[0] if len(keys) == 1 else {"quotes": quotes},
        }

    def quote(self, key: str) -> dict[str, object]:
        provider, model = split_key(key)
        row: Final = self.effective(key, self.table)
        source: Final[str]
        if key in self.table.manual:
            source = "manual"
        elif key in self.table.official:
            source = "official"
        else:
            source = "bundled" if row else "missing"
        updated: Final = self.table.synced.get(key, self.table.updated if key in self.table.official else 0)
        values: Final = [float(Decimal(str(row[k])) * 1_000_000) if k in row else None for k in COLUMNS]
        revision: Final = hashlib.sha256(repr((key, source, values, updated)).encode()).hexdigest()[:24]
        return {
            "provider": provider,
            "model": model,
            "revision": revision,
            "source": source,
            "can_reset": key in self.table.official or bool(rates_for(prices()[0], key)),
            "per_million": values,
            "updated": updated,
            "failed": self.table.attempted > updated,
        }

    def edit(self, body: object) -> bool:
        change: Final = Edit.model_validate(body)
        model: Final = price_key(change.provider, change.model)
        if (
            split_key(model) != (change.provider, change.model)
            or model not in self.models
            or change.revision != self.quote(model)["revision"]
        ):
            return False
        manual: Final = self.table.manual.copy()
        if change.per_million is None:
            if model not in self.table.official and not rates_for(prices()[0], model):
                raise ValueError("No automatic price available")
            manual.pop(model, None)
        else:
            manual[model] = {
                k: float(Decimal(str(v)) / 1_000_000) for k, v in zip(COLUMNS, change.per_million, strict=True)
            }
        self.save(self.table.model_copy(update={"manual": manual}))
        return True

    async def refresh(self) -> None:
        now: Final = time()
        if not self.models or now < self.table.attempted + DAY:
            return
        try:
            attempt: Final = self.table.model_copy(update={"attempted": now})
            _replace(self.path, attempt.model_dump(mode="json"))
            self.table = attempt
            async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
                response: Final = await client.get(PRICE_URL)
                response.raise_for_status()
            keys: Final = self.models.copy()
            rows: Final = await asyncio.to_thread(lambda: download_rows(response.json(), keys, attempt.official))
            previous: Final = self.table
            synced: Final = {k: previous.synced.get(k, previous.updated) for k in previous.official}
            self.save(
                PriceTable(
                    attempted=now,
                    updated=now,
                    official={**previous.official, **rows},
                    manual=previous.manual,
                    synced={**synced, **dict.fromkeys(rows, now)},
                )
            )
        except (OSError, ValueError, httpx.HTTPError, OverflowError, RuntimeError) as exc:
            logging.getLogger(__name__).warning("Keeping previous local prices (%s)", type(exc).__name__)

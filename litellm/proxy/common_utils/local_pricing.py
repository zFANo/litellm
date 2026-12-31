"""Per-model Standard rates for the single-worker local gateway."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
from collections.abc import Iterable, Mapping
from decimal import Decimal
from pathlib import Path
from time import time
from typing import Annotated, Final

import httpx
from pydantic import BaseModel, Field, field_validator

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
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
    official: dict[str, dict[str, Rate]] = Field(default_factory=dict)
    manual: dict[str, dict[str, Rate]] = Field(default_factory=dict)

    @field_validator("official", "manual")
    @classmethod
    def complete(cls, rows: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        if any(set(row) != set(COLUMNS) for row in rows.values()):
            raise ValueError("Incomplete pricing")
        return rows


class Edit(BaseModel, frozen=True, strict=True, extra="forbid"):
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


def extract(row: Mapping[str, object]) -> dict[str, float]:
    return {key: float(str(row[key])) for key in COLUMNS if row.get(key) is not None}


def download_rows(document: object, models: set[str]) -> dict[str, dict[str, float]]:
    data: Final = as_str_mapping(document)
    if not data or not models:
        raise ValueError("Empty catalog")
    result: Final[dict[str, dict[str, float]]] = {}
    for model in models:
        row: Final = as_str_mapping(data.get(model))
        if not row or row.get("litellm_provider") != "openai":
            raise ValueError("Missing model")
        if any(type(row.get(k)) not in (int, float) for k in COLUMNS):
            raise ValueError("Incomplete pricing")
        rates: Final = extract(row)
        if any(not math.isfinite(v) or v < 0 for v in rates.values()) or not any(rates.values()):
            raise ValueError("Invalid pricing")
        result[model] = rates
    return result


class LocalPricing:
    def __init__(self, private: Path):
        self.path = private / PRICE_FILE
        self.table = PriceTable.model_validate_json(read_private(self.path)) if self.path.exists() else PriceTable()
        self.models: set[str] = set()

    def catalog(self, names: Iterable[str]) -> None:
        groups: Final = set(names)
        self.models = {name for name in groups if name + "-api" in groups}
        self.publish(self.table)

    def effective(self, model: str, table: PriceTable) -> dict[str, float]:
        if model in table.manual:
            return table.manual[model]
        if model in table.official:
            return table.official[model]
        return extract(as_str_mapping(prices()[0].get(model)) or {})

    def publish(self, table: PriceTable) -> None:
        rows: Final = {
            model: self.effective(model, table)
            for model in self.models
            if model in table.manual or model in table.official or model in self.table.manual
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
        model: Final = re.sub(r"-sub-[0-9a-f]{12}$", "", group.removesuffix("-api"))
        if model not in self.models:
            return {}
        row: Final = self.effective(model, self.table)
        source: Final = (
            "manual" if model in self.table.manual else "official" if model in self.table.official else "bundled"
        )
        values: Final = [float(Decimal(str(row[key])) * 1_000_000) if key in row else None for key in COLUMNS]
        revision: Final = hashlib.sha256(repr((model, source, values, self.table.updated)).encode()).hexdigest()[:24]
        return {
            "input_cost_per_token": row.get(COLUMNS[0]),
            "output_cost_per_token": row.get(COLUMNS[2]),
            "local_pricing": {
                "model": model,
                "revision": revision,
                "source": source,
                "per_million": values,
                "updated": self.table.updated,
                "failed": self.table.attempted > self.table.updated,
            },
        }

    def edit(self, body: object) -> bool:
        change: Final = Edit.model_validate(body)
        model: Final = change.model
        info: Final = as_str_mapping(self.info(model).get("local_pricing"))
        if model not in self.models or not info or change.revision != info["revision"]:
            return False
        manual: Final = self.table.manual.copy()
        if change.per_million is None:
            if model not in self.table.official and not prices()[0].get(model):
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
            rows: Final = await asyncio.to_thread(lambda: download_rows(response.json(), self.models.copy()))
            self.save(
                PriceTable(
                    attempted=now, updated=now, official={**self.table.official, **rows}, manual=self.table.manual
                )
            )
        except (OSError, ValueError, httpx.HTTPError, OverflowError, RuntimeError) as exc:
            logging.getLogger(__name__).warning("Keeping previous local prices (%s)", type(exc).__name__)

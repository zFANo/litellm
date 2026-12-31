"""Append-only Standard token audit for the single-worker local gateway."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from functools import lru_cache
from importlib.metadata import version
from importlib.resources import files
from typing import Final

import psycopg
from fastapi import FastAPI
from psycopg.rows import class_row
from psycopg.types.json import Jsonb

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.common_utils.subscription_routes import PLANS, PREFIX, reserve_id, subscription_account

DDL: Final = """
CREATE SCHEMA IF NOT EXISTS gateway_cost;
CREATE TABLE IF NOT EXISTS gateway_cost.entries (
    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id text UNIQUE NOT NULL,
    started timestamp NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    provider text NOT NULL,
    route text NOT NULL,
    model text NOT NULL,
    status text NOT NULL,
    prompt bigint NOT NULL,
    output bigint NOT NULL,
    cached bigint,
    long_context boolean NOT NULL,
    source text NOT NULL,
    parts jsonb NOT NULL,
    token_usd numeric,
    api_spend numeric,
    pending text,
    CHECK (provider = 'openai' OR api_spend IS NULL)
);
CREATE INDEX IF NOT EXISTS entry_date ON gateway_cost.entries(started);
ALTER TABLE gateway_cost.entries
    ADD COLUMN IF NOT EXISTS model_id text,
    ADD COLUMN IF NOT EXISTS model_group text,
    ADD COLUMN IF NOT EXISTS native_spend numeric,
    ADD COLUMN IF NOT EXISTS service_tier text,
    ADD COLUMN IF NOT EXISTS tool_usd numeric;
"""
SOURCE: Final = """
SELECT s.request_id, s."startTime" AS started, s.custom_llm_provider AS provider, s.model, s.model_id,
       s.model_group, s.status, s.prompt_tokens AS prompt, s.completion_tokens AS output, s.spend::numeric,
       s.metadata->'usage_object' AS usage, s.metadata->'cost_breakdown' AS breakdown
FROM "LiteLLM_SpendLogs" s
WHERE s.custom_llm_provider IN ('chatgpt', 'openai')
  AND (s.prompt_tokens > 0 OR s.completion_tokens > 0 OR s.spend > 0)
  AND NOT EXISTS (SELECT 1 FROM gateway_cost.entries e WHERE e.request_id = s.request_id)
"""
RECENT: Final = """ AND s."startTime" >= (now() AT TIME ZONE 'UTC') - interval '2 hours'"""
INSERT: Final = """
INSERT INTO gateway_cost.entries
(request_id, started, provider, route, model, status, prompt, output, cached, long_context,
 source, parts, token_usd, api_spend, pending, model_id, model_group, native_spend, service_tier, tool_usd)
VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
ON CONFLICT (request_id) DO NOTHING
"""
FIELDS: Final = {
    "input": "input_cost_per_token",
    "cached": "cache_read_input_token_cost",
    "write": "cache_creation_input_token_cost",
    "write12": "cache_creation_input_token_cost_above_12hr",
    "output": "output_cost_per_token",
}


@dataclass(frozen=True, slots=True)
class Spend:
    request_id: str
    started: datetime
    provider: str
    model: str
    model_id: str | None
    model_group: str | None
    status: str | None
    prompt: int
    output: int
    spend: Decimal
    usage: object
    breakdown: object


@lru_cache(maxsize=1)
def prices() -> tuple[Mapping[str, object], str]:
    content: Final = files("litellm").joinpath("model_prices_and_context_window_backup.json").read_bytes()
    source: Final = f"LiteLLM {version('litellm')} Standard sha256:{hashlib.sha256(content).hexdigest()}"
    return json.loads(content, parse_float=Decimal), source


def route(row: Spend, model: str) -> str | None:
    if row.provider == "chatgpt":
        account: Final = subscription_account(row.model_id or "")
        if (
            account
            and row.model_id == f"local-subscription-{account}"
            and row.model_group == f"{model}-sub-{account[:12]}"
        ):
            return "Subscription"
        for plan in PLANS:
            if row.model_group == model and row.model_id == f"{PREFIX}{model}-pro-{plan}":
                return f"Pro {plan}"
    elif row.provider == "openai":
        for plan in PLANS:
            if row.model_id == f"{PREFIX}{model}-api-{plan}" and row.model_group == f"{model}-api":
                return f"API {plan}"
            if row.model_id == reserve_id(model, plan) and row.model_group == model:
                return f"Reserve API {plan}"
    return None


def quantities(row: Spend) -> Mapping[str, int] | None:
    usage: Final = as_str_mapping(row.usage) or {}
    details: Final = as_str_mapping(usage.get("prompt_tokens_details") or usage.get("input_tokens_details")) or {}
    cached: Final = details.get("cached_tokens")
    writes: Final = details.get("cache_write_tokens", details.get("cache_creation_tokens", 0))
    if details.get("cache_creation_tokens", writes) != writes:
        return None
    for field, expected in (
        ("prompt_tokens", row.prompt),
        ("input_tokens", row.prompt),
        ("completion_tokens", row.output),
        ("output_tokens", row.output),
        ("total_tokens", row.prompt + row.output),
    ):
        if usage.get(field, expected) != expected:
            return None
    output: Final = as_str_mapping(usage.get("completion_tokens_details") or usage.get("output_tokens_details")) or {}
    reasoning: Final = output.get("reasoning_tokens")
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= row.output):
        return None
    ttl: Final = as_str_mapping(details.get("cache_creation_token_details", {}))
    if ttl is None or type(cached) is not int or type(writes) is not int:
        return None
    long_writes: Final = ttl.get("ephemeral_12h_input_tokens", 0)
    if type(long_writes) is not int or not (
        0 <= cached <= row.prompt and 0 <= long_writes <= writes <= row.prompt - cached
    ):
        return None
    if row.output < 0 or row.prompt + row.output == 0:
        return None
    return {
        "input": row.prompt - cached - writes,
        "cached": cached,
        "write": writes - long_writes,
        "write12": long_writes,
        "output": row.output,
    }


def money(value: object) -> Decimal | None:
    if type(value) not in (Decimal, float, int):
        return None
    number: Final = Decimal(str(value))
    return number if number.is_finite() and number >= 0 else None


@dataclass(frozen=True, slots=True)
class Part:
    tokens: int | None
    rate: Decimal | None

    @property
    def cost(self) -> Decimal | None:
        if self.tokens == 0:
            return Decimal(0)
        return None if self.tokens is None or self.rate is None else self.tokens * self.rate

    def record(self) -> Mapping[str, object]:
        return {
            "tokens": self.tokens,
            "per_million": str(self.rate * 1_000_000) if self.rate is not None else None,
            "usd": str(self.cost) if self.cost is not None else None,
        }


def entry(row: Spend, rates: Mapping[str, object], source: str) -> tuple[object, ...]:
    model: Final = row.model.removeprefix("chatgpt/").removeprefix("openai/").removeprefix("responses/")
    line: Final = route(row, model)
    rate: Final = as_str_mapping(rates.get(model)) or {}
    counts: Final = quantities(row)
    suffix: Final = "_above_272k_tokens" if row.prompt > 272000 else ""
    breakdown: Final = as_str_mapping(row.breakdown) or {}
    snapshot: Final = as_str_mapping(breakdown.get("local_token_rates"))
    parts: Final = {
        name: Part(
            counts[name] if counts else None, money(snapshot.get(name) if snapshot else rate.get(field + suffix))
        )
        for name, field in FIELDS.items()
    }
    tier: Final = breakdown.get("service_tier")
    spend: Final = money(row.spend)
    pending: Final[str | None]
    if row.status != "success":
        pending = "Unconfirmed request"
    elif line is None:
        pending = "Unknown deployment"
    elif counts is None or spend is None:
        pending = "Missing or inconsistent usage"
    elif any(part.cost is None for part in parts.values()):
        pending = "Missing unit price"
    else:
        pending = None
    amount: Final = None if pending else sum((p.cost for p in parts.values() if p.cost is not None), Decimal(0))
    return (
        row.request_id,
        row.started,
        row.provider,
        line or "Unknown",
        model,
        row.status or "unknown",
        row.prompt,
        row.output,
        parts["cached"].tokens,
        bool(suffix),
        "LiteLLM billed rates" if snapshot else source,
        Jsonb({k: v.record() for k, v in parts.items()}),
        amount,
        spend if row.provider == "openai" else None,
        pending,
        row.model_id,
        row.model_group,
        spend,
        tier if isinstance(tier, str) else None,
        money(breakdown.get("tool_usage_cost")),
    )


async def sync(dsn: str, *, full: bool) -> None:
    rates, source = await asyncio.to_thread(prices)
    async with await psycopg.AsyncConnection.connect(dsn, connect_timeout=3) as db:
        await db.execute("SET LOCAL statement_timeout = '20s'")
        if full:
            await db.execute(DDL)
            await db.commit()
            await db.execute("SET LOCAL statement_timeout = '20s'")
        async with db.cursor(name="ledger_source", row_factory=class_row(Spend)) as reader, db.cursor() as writer:
            await reader.execute(SOURCE if full else SOURCE + RECENT)
            while batch := await reader.fetchmany(400):
                await writer.executemany(INSERT, (entry(row, rates, source) for row in batch))


async def run_ledger(dsn: str) -> None:
    scans = 0  # rebind-ok: count only completed scans towards the next full pass
    while True:
        try:
            await sync(dsn, full=scans % 12 == 0)
        except Exception as exc:
            logging.getLogger(__name__).error("Local ledger scan failed (%s)", type(exc).__name__)
        else:
            scans += 1
        await asyncio.sleep(300)


def mount(app: FastAPI, dsn: str) -> None:
    original: Final = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[object]:
        async with original(application) as state:
            task: Final = asyncio.create_task(run_ledger(dsn))
            try:
                yield state
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    app.router.lifespan_context = lifespan

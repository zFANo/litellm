"""Official usage windows for the local single-worker subscription pool."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Final, Literal

import httpx
from pydantic import BaseModel, Field, JsonValue

from litellm.llms.chatgpt.authenticator import get_cached_authenticator
from litellm.llms.chatgpt.common_utils import get_chatgpt_default_headers
from litellm.llms.chatgpt.managed_auth import ManagedAuthenticator, _replace, read_private
from litellm.proxy.common_utils.api_credit import ApiCredits, Credit
from litellm.proxy.common_utils.local_pricing import LocalPricing
from litellm.proxy.common_utils.provider_cache import Observation, cached, query

Percent = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
USAGE_URL: Final = "https://chatgpt.com/backend-api/wham/usage"
SETTINGS: Final = "subscription-limits.json"
Limit = Annotated[int, Field(ge=1, le=100)]
Duration = Annotated[str, Field(pattern=r"^[1-9][0-9]{0,9}$")]
State = Literal["ok", "limited", "paused"]
UsageSample = Observation[dict[Duration, Percent]]


class LimitsChanged(ValueError):
    pass


class Settings(BaseModel, frozen=True, strict=True, extra="forbid"):
    credits: dict[str, Credit] = Field(default_factory=dict)
    accounts: dict[str, dict[Duration, Limit]] = Field(default_factory=dict)
    reserve_on_limit: bool = False


class Update(BaseModel, frozen=True, strict=True, extra="forbid"):
    id: str
    limits: dict[Duration, Limit] = Field(min_length=1)
    previous: dict[Duration, Limit] | None = None


class Window(BaseModel, frozen=True, strict=True):
    limit_window_seconds: int = Field(gt=0, le=9999999999)
    used_percent: Percent


class RateLimit(BaseModel, frozen=True, strict=True):
    primary_window: Window | None = None
    secondary_window: Window | None = None


class Usage(BaseModel, frozen=True, strict=True):
    rate_limit: RateLimit

    def percentages(self) -> dict[str, float]:
        limits: Final = self.rate_limit
        windows: Final = [w for w in (limits.primary_window, limits.secondary_window) if w is not None]
        result: Final = {str(w.limit_window_seconds): w.used_percent for w in windows}
        if not windows or len(windows) != len(result):
            raise ValueError("Missing or ambiguous subscription windows")
        return result


class SubscriptionUsage:
    def __init__(self, private: Path):
        self.pricing: LocalPricing | None = None
        self.path = private / SETTINGS
        self.settings = (
            Settings.model_validate_json(read_private(self.path))
            if self.path.exists() or self.path.is_symlink()
            else Settings()
        )
        self.paths: dict[str, Path] = {}
        self.samples: dict[str, dict[str, float]] = {}
        self.updated: dict[str, float] = {}
        self.failed: set[str] = set()
        self.lock = asyncio.Lock()
        self.api: ApiCredits | None = None

    def register(self, path: Path) -> str:
        identifier: Final = path.parent.name
        self.paths[identifier] = path
        auth: Final = get_cached_authenticator(str(path))
        if isinstance(auth, ManagedAuthenticator):
            _, sample = cached(self.path.parent, "usage", auth.account, UsageSample)
            if sample:
                self.observe(identifier, sample)
        return identifier

    def observe(self, identifier: str, sample: UsageSample) -> None:
        if sample.value and sample.updated is not None:
            self.samples[identifier] = sample.value
            self.updated[identifier] = sample.updated
        if not sample.value or sample.attempted != sample.updated or not sample.fresh():
            self.failed.add(identifier)
        else:
            self.failed.discard(identifier)

    def save(self, settings: Settings) -> None:
        payload: Final[dict[str, JsonValue]] = settings.model_dump(mode="json")
        _replace(self.path, payload)
        self.settings = settings

    def configure(self, body: object) -> None:
        update: Final = Update.model_validate(body)
        if update.id not in self.paths:
            raise ValueError("Unknown subscription")
        windows: Final = self.windows(update.id)
        caps: Final = self.settings.accounts.get(update.id, {})
        if update.limits.keys() != windows or (
            update.previous is not None and update.previous != {key: caps.get(key, 100) for key in windows}
        ):
            raise LimitsChanged("Usage windows or limits changed")
        accounts: Final = {**self.settings.accounts, update.id: update.limits}
        self.save(self.settings.model_copy(update={"accounts": accounts}))

    def windows(self, identifier: str) -> set[str]:
        return self.samples.get(identifier, {}).keys() | self.settings.accounts.get(identifier, {}).keys()

    def state(self, identifier: str) -> State:
        sample: Final = self.samples.get(identifier, {})
        caps: Final = self.settings.accounts.get(identifier, {})
        if identifier in self.failed or not sample:
            if any(cap < 100 for cap in caps.values()) or any(value >= 100 for value in sample.values()):
                return "paused"
            return "ok"
        if any(value >= caps.get(seconds, 100) for seconds, value in sample.items()):
            return "limited"
        if any(cap < 100 and seconds not in sample for seconds, cap in caps.items()):
            return "paused"
        return "ok"

    def status(self, identifier: str) -> dict[str, object]:
        sample: Final = self.samples.get(identifier, {})
        caps: Final = self.settings.accounts.get(identifier, {})
        return {
            "id": identifier,
            "usage_state": self.state(identifier),
            "usage_updated": self.updated.get(identifier),
            "usage_failed": identifier in self.failed,
            "usage": [
                dict(seconds=int(key), used=sample.get(key), limit=caps.get(key, 100))
                for key in sorted(self.windows(identifier), key=int)
            ],
        }

    async def poll(self, client: httpx.AsyncClient, identifier: str) -> None:
        try:
            auth: Final = get_cached_authenticator(str(self.paths[identifier]))
            if not isinstance(auth, ManagedAuthenticator):
                raise ValueError("Unregistered subscription")

            async def fetch() -> dict[str, float]:
                token: Final = await asyncio.to_thread(auth.get_access_token)
                headers: Final = get_chatgpt_default_headers(token, auth.account)
                headers["accept"] = "application/json"
                response: Final = await client.get(USAGE_URL, headers=headers)
                return Usage.model_validate_json(response.raise_for_status().content).percentages()

            sample: Final = await query(self.path.parent, "usage", auth.account, UsageSample, fetch)
            self.observe(identifier, sample)
        except Exception:
            self.failed.add(identifier)

    async def refresh(self) -> None:
        if self.lock.locked():
            async with self.lock:
                return
        async with self.lock, httpx.AsyncClient(trust_env=False, timeout=8) as client:
            await asyncio.gather(*(self.poll(client, identifier) for identifier in self.paths))

    async def run(self) -> None:
        while True:
            await self.refresh()
            if self.pricing:
                await self.pricing.refresh()
            await asyncio.sleep(300)
            if self.api:
                await self.api.reconcile()

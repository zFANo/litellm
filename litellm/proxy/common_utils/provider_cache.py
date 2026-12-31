"""Single-worker provider polling. Callers serialize discovery and usage separately."""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from time import time
from typing import Final, Generic, TypeVar

from pydantic import BaseModel, Field

from litellm.llms.chatgpt.managed_auth import _replace, read_private

INTERVAL: Final = 30 * 60
T = TypeVar("T")


class Observation(BaseModel, Generic[T], frozen=True, strict=True, allow_inf_nan=False):
    attempted: float = Field(ge=0)
    updated: float | None = None
    value: T | None = None

    def fresh(self) -> bool:
        return time() - self.attempted < INTERVAL

    def current(self) -> T:
        if self.value is None or self.attempted != self.updated:
            raise ValueError("Provider query failed, waiting for next refresh")
        return self.value


def cached(private: Path, kind: str, identity: str, schema: type[Observation[T]]) -> tuple[Path, Observation[T] | None]:
    digest: Final = hashlib.sha256(identity.encode()).hexdigest()
    path: Final = private / f"{kind}-{digest}.json"
    try:
        return path, schema.model_validate_json(read_private(path))
    except (FileNotFoundError, ValueError):
        return path, None


async def query(
    private: Path, kind: str, identity: str, schema: type[Observation[T]], fetch: Callable[[], Awaitable[T]]
) -> Observation[T]:
    path, sample = cached(private, kind, identity, schema)
    if sample and sample.fresh():
        return sample
    now: Final = time()
    # Persist the attempt before I/O, including failures and interrupted requests.
    attempt: Final = sample.model_copy(update={"attempted": now}) if sample else schema(attempted=now)
    _replace(path, attempt.model_dump(mode="json"))
    value = await fetch()
    result: Final = schema(attempted=now, updated=now, value=value)
    _replace(path, result.model_dump(mode="json"))
    return result

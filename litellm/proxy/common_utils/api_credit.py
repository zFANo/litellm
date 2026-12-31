"""Per-credential USD allowances for the local single-worker gateway."""

from __future__ import annotations

import hashlib
import logging
import secrets
from collections.abc import Mapping
from decimal import Decimal
from itertools import chain
from typing import TYPE_CHECKING, Annotated, Final

import psycopg
from pydantic import BaseModel, Field

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.proxy.common_utils.subscription_routes import PREFIX
from litellm.proxy.common_utils.usage_cost import money

if TYPE_CHECKING:
    from litellm.proxy.common_utils.subscription_usage import SubscriptionUsage

Amount = Annotated[str, Field(pattern=r"^[0-9]{1,12}(\.[0-9]{1,9})?$")]


class CreditUpdate(BaseModel, frozen=True, strict=True, extra="forbid"):
    name: str
    revision: str
    total: Amount
    initial: Amount


class Credit(BaseModel, frozen=True, strict=True, extra="forbid"):
    total: Decimal = Field(ge=0)
    initial: Decimal = Field(ge=0)
    spent: Decimal = Field(default=Decimal(0), ge=0)
    cycle: str = Field(default_factory=lambda: secrets.token_hex(16))
    pending: dict[str, str] = Field(default_factory=dict)

    @property
    def remaining(self) -> Decimal:
        return max(Decimal(0), self.initial - self.spent)


def identity(name: str, supplied: object = None) -> str | None:
    key: Final = CredentialAccessor.get_credential_values(name).get("api_key")
    if supplied and supplied != key:
        return None
    return hashlib.sha256(key.encode()).hexdigest() if isinstance(key, str) and key else None


def revision(key: str, credit: Credit | None) -> str:
    return hashlib.sha256((key + (credit.cycle if credit else "")).encode()).hexdigest()[:24]


class ApiCredits:
    def __init__(self, usage: SubscriptionUsage, names: dict[str, str], dsn: str):
        self.usage = usage
        self.names = names
        self.dsn = dsn

    def status(self) -> list[dict[str, object]]:
        rows: Final[list[dict[str, object]]] = []
        for suffix, name in self.names.items():
            key: Final = identity(name)
            credit: Final = self.usage.settings.credits.get(key) if key else None
            rows.append(
                dict(
                    name=name,
                    plan="Pro " + suffix.removeprefix("api-"),
                    revision=revision(key, credit) if key else None,
                    total=format(credit.total, "f") if credit else None,
                    initial=format(credit.initial, "f") if credit else None,
                    spent=format(credit.spent, "f") if credit else None,
                    remaining=format(credit.remaining, "f") if credit else None,
                    pending=len(credit.pending) if credit else 0,
                )
            )
        return rows

    def save(self, key: str, credit: Credit) -> None:
        settings: Final = self.usage.settings
        self.usage.save(settings.model_copy(update={"credits": {**settings.credits, key: credit}}))

    def reset(self, body: object) -> bool:
        update: Final = CreditUpdate.model_validate(body)
        if update.name not in self.names.values() or Decimal(update.initial) > Decimal(update.total):
            raise ValueError("Invalid API credit")
        key: Final = identity(update.name)
        if not key or revision(key, self.usage.settings.credits.get(key)) != update.revision:
            return False
        self.save(key, Credit(total=Decimal(update.total), initial=Decimal(update.initial)))
        return True

    def allowed(self, deployment: str, params: Mapping[str, object], *, send: bool = False) -> bool:
        if not self.usage.settings.credits:
            return True
        name: Final = params.get("litellm_credential_name")
        expected: Final = next(
            (
                n
                for suffix, n in self.names.items()
                if deployment.startswith(PREFIX) and deployment.endswith("-" + suffix)
            ),
            None,
        )
        if expected and expected != name:
            return False
        if not isinstance(name, str) or name not in self.names.values():
            return True
        key: Final = identity(name, params.get("api_key"))
        if not key:
            return False
        credit: Final = self.usage.settings.credits.get(key)
        if not credit:
            return True
        if not credit.remaining:
            return False
        if send:
            call: Final = params.get("litellm_call_id")
            if not isinstance(call, str) or not call or not deployment:
                return False
            if credit.pending.get(call) != deployment:
                self.save(key, credit.model_copy(update={"pending": {**credit.pending, call: deployment}}))
        return True

    def settle(self, call: object, deployment: object, cost: object) -> None:
        # Match PostgreSQL spend::numeric at 15 significant digits, including an exact final debit.
        amount: Final = (
            Decimal(format(cost, ".15g")) if isinstance(cost, float) and 0 <= cost < float("inf") else money(cost)
        )
        if not isinstance(call, str) or not isinstance(deployment, str) or amount is None:
            return
        for key, credit in self.usage.settings.credits.items():
            if credit.pending.get(call) == deployment:
                pending: Final = {k: v for k, v in credit.pending.items() if k != call}
                self.save(key, credit.model_copy(update={"spent": credit.spent + amount, "pending": pending}))
                return

    def logged(self, kwargs: Mapping[str, object]) -> None:
        if not self.usage.settings.credits:
            return
        log: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.settle(kwargs.get("litellm_call_id"), log.get("model_id"), log.get("response_cost"))

    async def reconcile(self) -> None:
        pending: Final = list(chain.from_iterable(credit.pending for credit in self.usage.settings.credits.values()))
        if not pending:
            return
        try:
            async with await psycopg.AsyncConnection.connect(self.dsn, connect_timeout=3) as db:
                rows: Final = await db.execute(
                    """
                    SELECT metadata->>'litellm_call_id',model_id,spend::numeric
                    FROM "LiteLLM_SpendLogs" WHERE custom_llm_provider <> 'chatgpt'
                    AND metadata->>'litellm_call_id'=ANY(%s) AND spend>0""",
                    (pending,),
                )
                for call, deployment, cost in await rows.fetchall():
                    self.settle(call, deployment, cost)
        except (psycopg.Error, OSError):
            logging.getLogger(__name__).warning("API credit reconciliation failed")

"""Identity rules shared by the local gateway, restore tool and usage ledger."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

PLANS: Final = (200, 100)
PREFIX: Final = "local-codex-auto-native-"
DISABLED_BASE: Final = "local-reserve://disabled"
JOB_ID: Final = re.compile(r"[0-9a-f]{24}\Z")


def auth_file(plan: int) -> Path:
    return Path(f"chatgpt-pro-{plan}") / "auth.json"


def subscription_account(identifier: str) -> str | None:
    if identifier.startswith("local-subscription-"):
        job = identifier.removeprefix("local-subscription-")
        return job if JOB_ID.fullmatch(job) else None
    if identifier.startswith(PREFIX):
        for plan in PLANS:
            if identifier.endswith(f"-pro-{plan}"):
                return auth_file(plan).parent.name
    return None


def reserve_id(model: str, plan: int) -> str:
    return f"{PREFIX}{model}-reserve-api-{plan}"

from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import Final

import pytest

from litellm.proxy.common_utils.usage_cost import Spend, entry

RATE: Final = {
    "input_cost_per_token": 2,
    "output_cost_per_token": 11,
    "cache_read_input_token_cost": 1,
    "cache_creation_input_token_cost": 3,
    "cache_creation_input_token_cost_above_12hr": 7,
}
RATES: Final = {"test": {**RATE, **{key + "_above_272k_tokens": value * 2 for key, value in RATE.items()}}}
BASE: Final = Spend(
    "request",
    datetime(2026, 1, 1),
    "chatgpt",
    "chatgpt/test",
    "local-codex-auto-native-test-pro-200",
    "test",
    "success",
    100,
    10,
    Decimal("8.2"),
    {
        "input_tokens_details": {
            "cached_tokens": 30,
            "cache_write_tokens": 20,
            "cache_creation_token_details": {"ephemeral_12h_input_tokens": 5},
        },
        "output_tokens_details": {"reasoning_tokens": 8},
    },
    {"service_tier": "priority", "tool_usage_cost": 0.5},
)


def test_independent_subscription_requires_matching_alias_and_deployment() -> None:
    row: Final = replace(BASE, model_id="local-subscription-" + "a" * 24, model_group="test-sub-" + "a" * 12)
    result: Final = entry(row, RATES, "fixture")
    assert result[3] == "Subscription"
    assert result[12] is not None and result[13:15] == (None, None)
    for drift in (replace(row, provider="openai"), replace(row, model_group="test"), replace(row, model_id="other")):
        assert entry(drift, RATES, "fixture")[14] == "Unknown deployment"


@pytest.mark.parametrize(("prompt", "factor"), [(271999, 1), (272000, 1), (272001, 2)])
def test_standard_counts_cached_written_and_reasoning_tokens_once(prompt: int, factor: int) -> None:
    result: Final = entry(replace(BASE, prompt=prompt), RATES, "fixture")
    assert result[12:15] == (factor * ((prompt - 50) * 2 + 30 + 15 * 3 + 5 * 7 + 10 * 11), None, None)
    assert result[17:] == (Decimal("8.2"), "priority", Decimal("0.5"))


@pytest.mark.parametrize(
    ("deployment", "group", "line"),
    [
        ("api-100", "test-api", "API 100"),
        ("reserve-api-100", "test", "Reserve API 100"),
        ("api-200", "test-api", "API 200"),
        ("reserve-api-200", "test", "Reserve API 200"),
    ],
)
def test_actual_api_spend_is_independent_of_standard_price(deployment: str, group: str, line: str) -> None:
    row: Final = replace(
        BASE,
        provider="openai",
        model="openai/responses/test",
        model_id="local-codex-auto-native-test-" + deployment,
        model_group=group,
    )
    result: Final = entry(row, RATES, "fixture")
    assert result[3] == line
    assert result[12:15] == (320, Decimal("8.2"), None)


@pytest.mark.parametrize(
    "row",
    [
        replace(BASE, status="failure"),
        replace(BASE, status=None),
        replace(BASE, model_group="test-api"),
        replace(BASE, model_id="unknown"),
        replace(BASE, provider="openai"),
        replace(BASE, usage=None),
        replace(BASE, usage={"prompt_tokens_details": {"cached_tokens": True}}),
        replace(BASE, usage={"prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": -1}}),
        replace(
            BASE,
            usage={
                "prompt_tokens_details": {
                    "cached_tokens": 10,
                    "cache_write_tokens": 1,
                    "cache_creation_token_details": {"ephemeral_12h_input_tokens": 2},
                }
            },
        ),
        replace(BASE, usage={"prompt_tokens_details": {"cached_tokens": 101}}),
        replace(
            BASE,
            usage={
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 11},
            },
        ),
        replace(BASE, usage={"prompt_tokens_details": {"cached_tokens": 0}, "total_tokens": 100}),
        replace(BASE, spend=Decimal("NaN")),
        replace(BASE, prompt=0, output=0),
    ],
)
def test_uncertain_cost_stays_pending(row: Spend) -> None:
    result: Final = entry(row, RATES, "fixture")
    assert result[12] is None
    assert result[14]


def test_missing_or_invalid_price_only_blocks_nonzero_quantities() -> None:
    row: Final = replace(BASE, usage={"prompt_tokens_details": {"cached_tokens": 0}})
    rates: Final = {"test": {"input_cost_per_token": 2, "output_cost_per_token": 11, "cache_read_input_token_cost": -1}}
    assert entry(row, rates, "fixture")[12] == 310
    assert entry(BASE, rates, "fixture")[12] is None
    assert entry(row, {}, "fixture")[12] is None


def test_ledger_replays_billed_rates_after_price_changes() -> None:
    snapshot = {"input": 2, "cached": 1, "write": 3, "write12": 7, "output": 11}
    row = replace(BASE, breakdown={"local_token_rates": snapshot})
    result = entry(row, {}, "newer rates")
    assert result[12] == 50 * 2 + 30 + 15 * 3 + 5 * 7 + 10 * 11
    assert result[14] is None

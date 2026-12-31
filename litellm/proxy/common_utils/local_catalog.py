"""Opt-in catalog reconciliation for the single-worker local gateway."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final, Literal

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request
from psycopg.types.json import Jsonb

from litellm.llms.chatgpt.authenticator import get_cached_authenticator
from litellm.llms.chatgpt.common_utils import get_chatgpt_default_headers
from litellm.llms.chatgpt.managed_auth import ManagedAuthenticator, read_private
from litellm.proxy.common_utils.api_credit import ApiCredits
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_if_encrypted_with, encrypt_value_helper
from litellm.proxy.common_utils.provider_cache import Observation, query
from litellm.proxy.common_utils.subscription_fallback import SubscriptionFallback, mount
from litellm.proxy.common_utils.subscription_routes import DISABLED_BASE, PLANS, PREFIX, auth_file, reserve_id
from litellm.types.proxy.auth.user_api_key_auth import hash_token
from litellm.types.router import LiteLLM_Params

ANCHOR: Final = "gpt-6.2-sol"
MESSAGES: Final = frozenset((ANCHOR, "gpt-6.1-terra", "gpt-6.3-astra"))
EXCLUDED: Final = frozenset(("gpt-6-sol", "gpt-6-luna", "gpt-5.6-luna"))
VERSION: Final = "0.180.0"
SUBSCRIPTION_URL: Final = "https://chatgpt.com/backend-api/codex/models"
API_URL: Final = "https://api.openai.com/v1/models"
SLUG: Final = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}")
SPECIAL_GRANTS: Final = frozenset(("all-proxy-models", "all-team-models", "no-default-models"))


class Conflict(Exception):
    """Only static, credential-free messages are returned to the administrator."""


@dataclass(frozen=True)
class Line:
    suffix: str
    binding: str
    value: str
    prefix: str
    order: int


def sources(path: Path, private: Path) -> tuple[Line, ...]:
    rows: Final = json.loads(path.read_text())
    params: Final = {row["model_name"]: row["litellm_params"] for row in rows}
    if len(params) != len(rows) or len(rows) != 4:
        raise Conflict("Expected four distinct sources")
    lines: Final[list[Line]] = []
    for order, plan in enumerate(PLANS, 1):
        for kind, prefix, binding in (
            ("pro", "chatgpt/", "chatgpt_auth_file"),
            ("api", "openai/responses/", "litellm_credential_name"),
        ):
            suffix: Final = f"{kind}-{plan}"
            row: Final = params.get(f"{ANCHOR}-{suffix}", {})
            value: Final = row.get(binding)
            if row.get("model") != prefix + ANCHOR or not isinstance(value, str) or not value.strip():
                raise Conflict("Invalid source binding")
            if kind == "pro" and value != str(private.absolute() / auth_file(plan)):
                raise Conflict("Unexpected subscription file")
            lines.append(Line(suffix, binding, value, prefix, order))
    return tuple(lines)


def api_keys(db: psycopg.Connection, lines: tuple[Line, ...]) -> dict[str, str]:
    names: Final = [line.value for line in lines if line.binding == "litellm_credential_name"]
    rows: Final = db.execute(
        """
        SELECT credential_name, credential_values->>'api_key' FROM "LiteLLM_CredentialsTable"
        WHERE credential_name = ANY(%s) AND lower(credential_info->>'custom_llm_provider')='openai'
        FOR SHARE""",
        (names,),
    )
    result: Final[dict[str, str]] = {}
    for name, ciphertext in rows:
        key: Final = decrypt_if_encrypted_with(ciphertext, os.environ["LITELLM_SALT_KEY"]) if ciphertext else None
        if not key or not key.startswith("sk-"):
            raise Conflict("Invalid API credential")
        result[name] = key
    if len(set(result.values())) != 2:
        raise Conflict("Two distinct API credentials required")
    return result


async def subscription(client: httpx.AsyncClient, auth: ManagedAuthenticator) -> dict[str, str]:
    token: Final = await asyncio.to_thread(auth.get_access_token)
    headers: Final = get_chatgpt_default_headers(token, auth.account, None)
    response: Final = await client.get(SUBSCRIPTION_URL, headers=headers, params={"client_version": VERSION})
    rows: Final = response.raise_for_status().json()["models"]
    if not isinstance(rows, list):
        raise Conflict("Incomplete subscription catalog")
    result: Final[dict[str, str]] = {}
    for row in rows:
        slug: Final = row.get("slug")
        if row.get("visibility") == "list" and isinstance(slug, str) and SLUG.fullmatch(slug):
            title: Final = row.get("display_name")
            result[slug] = title.strip() if isinstance(title, str) and title.strip() else slug
    return result


async def api_catalog(client: httpx.AsyncClient, key: str) -> set[str]:
    headers: Final = {"Authorization": f"Bearer {key}"}
    models: Final[set[str]] = set()
    cursors: Final[list[str]] = []
    while True:
        response: Final = await client.get(API_URL, headers=headers, params={"after": cursors[-1]} if cursors else {})
        body: Final = response.raise_for_status().json()
        rows: Final = body["data"]
        if not isinstance(rows, list) or not isinstance(body.get("has_more", False), bool):
            raise Conflict("Incomplete API catalog")
        for row in rows:
            if not isinstance(row.get("id"), str):
                raise Conflict("Incomplete API catalog")
            models.add(row["id"])
        if not body.get("has_more"):
            return models
        cursor: Final = body.get("last_id")
        if not rows or not isinstance(cursor, str) or not cursor or cursor in cursors:
            raise Conflict("Invalid API pagination")
        cursors.append(cursor)


async def subscription_models(private: Path, client: httpx.AsyncClient, auth: ManagedAuthenticator) -> dict[str, str]:
    sample = await query(
        private, "subscription-models", auth.account, Observation[dict[str, str]], lambda: subscription(client, auth)
    )
    return sample.current()


async def api_models(private: Path, client: httpx.AsyncClient, key: str) -> set[str]:
    sample = await query(private, "api-models", key, Observation[set[str]], lambda: api_catalog(client, key))
    return sample.current()


async def discover(lines: tuple[Line, ...], keys: dict[str, str], private: Path) -> dict[str, str]:
    accounts: Final = [get_cached_authenticator(line.value) for line in lines if line.binding == "chatgpt_auth_file"]
    first, second = accounts
    if (
        not isinstance(first, ManagedAuthenticator)
        or not isinstance(second, ManagedAuthenticator)
        or first.account == second.account
    ):
        raise Conflict("Distinct managed subscriptions required")
    async with httpx.AsyncClient(timeout=12, trust_env=False, follow_redirects=False) as client:
        primary, other, *apis = await asyncio.gather(
            subscription_models(private, client, first),
            subscription_models(private, client, second),
            *(api_models(private, client, key) for key in keys.values()),
            return_exceptions=True,
        )
    if (
        not isinstance(primary, dict)
        or not isinstance(other, dict)
        or not all(isinstance(api, set) and api for api in apis)
    ):
        raise Conflict("Source catalog unavailable")
    common: Final = set(primary).intersection(other, *(api for api in apis if isinstance(api, set))) - EXCLUDED
    if not MESSAGES.issubset(common):
        raise Conflict("Required default model missing")
    if common & SPECIAL_GRANTS or any(name.endswith("-api") or name.startswith(PREFIX) for name in common):
        raise Conflict("Reserved alias")
    return {slug: title for slug, title in primary.items() if slug in common}


@dataclass(frozen=True)
class Deployment:
    alias: str
    label: str
    params: dict[str, str | int]
    blocked: bool = False


def deployments(lines: tuple[Line, ...], models: dict[str, str], *, reserves: bool = False) -> dict[str, Deployment]:
    result: Final[dict[str, Deployment]] = {}
    for slug, title in models.items():
        for line in lines:
            manual: Final = line.binding == "litellm_credential_name"
            result[f"{PREFIX}{slug}-{line.suffix}"] = Deployment(
                slug + "-api" if manual else slug,
                title + " (API)" if manual else title,
                {"model": line.prefix + slug, line.binding: line.value, "order": line.order},
            )
            if manual:
                result[f"{PREFIX}{slug}-reserve-{line.suffix}"] = Deployment(
                    slug,
                    title,
                    {
                        "model": line.prefix + slug,
                        line.binding: line.value,
                        "order": line.order + 2,
                        "api_base": DISABLED_BASE,
                    },
                    blocked=not reserves,
                )
    return result


@dataclass(frozen=True)
class Grants:
    desktop: list[str]
    messages: list[str]
    revision: object


def grants(db: psycopg.Connection, tokens: tuple[str, str]) -> Grants:
    rows: Final = {
        token: (models, revision)
        for token, models, revision in db.execute(
            """
        SELECT token,models,settings_updated_at FROM "LiteLLM_VerificationToken"
        WHERE token=ANY(%s) AND blocked IS NOT TRUE AND (expires IS NULL OR expires>now())
        AND aliases='{}' AND coalesce(cardinality(access_group_ids),0)=0
        ORDER BY token FOR UPDATE""",
            (list(tokens),),
        )
    }
    if len(rows) != 2:
        raise Conflict("Expected two active restricted keys")
    desktop, revision = rows[tokens[0]]
    messages, _ = rows[tokens[1]]
    if not desktop or any("*" in name or name in SPECIAL_GRANTS or name.startswith(PREFIX) for name in desktop):
        raise Conflict("Explicit desktop grants required")
    if len(messages) != len(MESSAGES) or set(messages) != MESSAGES:
        raise Conflict("Unexpected Messages grants")
    return Grants(desktop, messages, revision)


@dataclass(frozen=True)
class Changes:
    created: list[str]
    previous_labels: dict[str, str]
    before: Grants
    desired: list[str]
    versions: dict[str, str] = field(default_factory=dict)
    published_revision: object = None


def inventory(
    db: psycopg.Connection, routes: dict[str, Deployment], lines: tuple[Line, ...]
) -> tuple[set[str], list[str], dict[str, str]]:
    aliases: Final = dict.fromkeys(route.alias for route in routes.values())
    owned: Final = {f"{ANCHOR}-{line.suffix}" for line in lines}
    existing: Final[set[str]] = set()
    labels: Final[dict[str, str]] = {}
    rows: Final = db.execute(
        """
        SELECT model_id,model_name,litellm_params,model_info,blocked FROM "LiteLLM_ProxyModelTable"
        WHERE model_id LIKE 'local-codex-%%' OR model_name=ANY(%s)""",
        (list(aliases),),
    )
    for identifier, name, params, info, blocked in rows:
        if (
            identifier.startswith(PREFIX)
            or identifier == "local-codex-" + name
            or (identifier.startswith("local-codex-auto-") and name.endswith(("-sub-auto", "-api-auto")))
        ):
            owned.add(name)
        route: Final = routes.get(identifier)
        if route is None and name not in aliases:
            continue
        if (
            not route
            or route.alias != name
            or bool(blocked) != route.blocked
            or not info
            or info.get("mode") != "responses"
        ):
            raise Conflict("Deployment conflict or blocked route")
        decoded: Final = {
            k: decrypt_if_encrypted_with(v, os.environ["LITELLM_SALT_KEY"]) if isinstance(v, str) else v
            for k, v in params.items()
            if v is not None
        }
        # Native /model/new persists optional defaults, older rows may omit them.
        expected: Final = LiteLLM_Params.model_validate(route.params).model_dump(exclude_none=True)
        if (
            not route.params.keys() <= decoded.keys()
            or any(k not in expected or expected[k] != v for k, v in decoded.items())
            or ("order" in route.params and type(decoded.get("order")) is not int)
            or info.get("id", identifier) != identifier
            or not isinstance(info.get("display_name"), str)
        ):
            raise Conflict("Deployment binding or order changed")
        existing.add(identifier)
        if identifier.startswith("local-subscription-") and (
            info.get("local_subscription_id") != identifier.removeprefix("local-subscription-")
            or info.get("local_subscription_provider") != "chatgpt"
            or info.get("display_name") != route.label
            or info.get("subscription_label") != route.label.removesuffix("（ChatGPT 订阅）")
        ):
            raise Conflict("Subscription metadata mismatch")
        if info["display_name"] != route.label:
            labels[identifier] = info["display_name"]
    return owned, sorted(routes.keys() - existing), labels


def plan(
    db: psycopg.Connection, routes: dict[str, Deployment], lines: tuple[Line, ...], before: Grants, default: str
) -> Changes:
    owned, created, labels = inventory(db, routes, lines)
    aliases: Final = dict.fromkeys(route.alias for route in routes.values())
    removed: Final = owned - aliases.keys()
    desired: Final = list(dict.fromkeys([*(alias for alias in before.desktop if alias not in removed), *aliases]))
    if default not in desired:
        raise Conflict("Desktop default would be lost")
    return Changes(created, labels, before, desired)


def set_models(db: psycopg.Connection, token: str, models: list[str]) -> None:
    db.execute(
        """UPDATE "LiteLLM_VerificationToken" SET models=%s, updated_at=now(),
        settings_updated_at=now(),updated_by='local-catalog' WHERE token=%s""",
        (models, token),
    )


def set_label(db: psycopg.Connection, identifier: str, label: str) -> None:
    db.execute(
        """UPDATE "LiteLLM_ProxyModelTable"
        SET model_info=jsonb_set(model_info,'{display_name}',to_jsonb(%s::text)), updated_at=now(),
        updated_by='local-catalog' WHERE model_id=%s""",
        (label, identifier),
    )


def versions(db: psycopg.Connection, changes: Changes) -> dict[str, str]:
    return dict(
        db.execute(
            """SELECT model_id,xmin::text FROM "LiteLLM_ProxyModelTable"
        WHERE model_id=ANY(%s)""",
            ([*changes.created, *changes.previous_labels],),
        )
    )


def connect(dsn: str) -> psycopg.Connection:
    return psycopg.connect(dsn, connect_timeout=3, options="-c lock_timeout=3000")


def snapshot(dsn: str, lines: tuple[Line, ...], tokens: tuple[str, str]) -> tuple[Grants, dict[str, str]]:
    with connect(dsn) as db:
        return grants(db, tokens), api_keys(db, lines)


def apply_plan(
    dsn: str,
    lines: tuple[Line, ...],
    keys: dict[str, str],
    tokens: tuple[str, str],
    before: Grants,
    routes: dict[str, Deployment],
    default: str,
    apply: bool,
) -> Changes:
    with connect(dsn) as db:
        # Exclude alias inserts as well as updates, only during the short local write phase.
        db.execute('LOCK TABLE "LiteLLM_ProxyModelTable" IN SHARE ROW EXCLUSIVE MODE')
        if grants(db, tokens) != before or api_keys(db, lines) != keys:
            raise Conflict("Grants or credentials changed during discovery")
        changes: Final = plan(db, routes, lines, before, default)
        if not apply:
            return changes
        for identifier in changes.created:
            route: Final = routes[identifier]
            params: Final = {k: encrypt_value_helper(v) if isinstance(v, str) else v for k, v in route.params.items()}
            info: Final = {"id": identifier, "mode": "responses", "display_name": route.label}
            db.execute(
                """INSERT INTO "LiteLLM_ProxyModelTable"
                (model_id,model_name,litellm_params,model_info,blocked,created_by,updated_by)
                VALUES (%s,%s,%s,%s,%s,'local-catalog','local-catalog')""",
                (identifier, route.alias, Jsonb(params), Jsonb(info), route.blocked),
            )
        for identifier in changes.previous_labels:
            set_label(db, identifier, routes[identifier].label)
        if before.desktop != changes.desired:
            set_models(db, tokens[0], changes.desired)
        stored: Final = grants(db, tokens)
        remaining: Final = plan(db, routes, lines, stored, default)
        if remaining.created or remaining.previous_labels or stored.desktop != changes.desired:
            raise Conflict("Catalog readback failed")
        return replace(changes, versions=versions(db, changes), published_revision=stored.revision)


def restore(dsn: str, tokens: tuple[str, str], changes: Changes) -> None:
    with connect(dsn) as db:
        db.execute('LOCK TABLE "LiteLLM_ProxyModelTable" IN SHARE ROW EXCLUSIVE MODE')
        current: Final = grants(db, tokens)
        if (
            current.desktop != changes.desired
            or current.revision != changes.published_revision
            or versions(db, changes) != changes.versions
        ):
            raise Conflict("Concurrent edit during recovery")
        if changes.before.desktop != changes.desired:
            set_models(db, tokens[0], changes.before.desktop)
        for identifier, label in changes.previous_labels.items():
            set_label(db, identifier, label)
        db.execute('DELETE FROM "LiteLLM_ProxyModelTable" WHERE model_id=ANY(%s)', (changes.created,))


async def reload_catalog(tokens: tuple[str, str]) -> frozenset[str]:
    from litellm.proxy.auth.auth_checks import delete_cache_key_object
    from litellm.proxy.management_endpoints.model_management_endpoints import clear_cache
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    for token in tokens:
        await delete_cache_key_object(
            hashed_token=token, user_api_key_cache=user_api_key_cache, proxy_logging_obj=proxy_logging_obj
        )
    outcome: Final = await clear_cache()
    if outcome.live_after is None:
        raise Conflict("Router reload failed")
    return outcome.live_after


async def verify(port: int, keys: tuple[str, str], routes: dict[str, Deployment], changes: Changes) -> None:
    labels: Final = {row.alias: row.label for row in routes.values()}
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=12) as client:
        for key, allowed in zip(keys, (changes.desired, changes.before.messages)):
            response: Final = await client.get(
                "/v1/models", headers={"Authorization": f"Bearer {key}"}, params={"client_version": VERSION}
            )
            rows: Final = response.raise_for_status().json()["models"]
            visible: Final = {row["slug"]: row["display_name"] for row in rows if row["visibility"] == "list"}
            if visible.keys() - set(allowed) or any(
                visible.get(name) != labels[name] for name in allowed if name in labels
            ):
                raise Conflict("Gateway catalog mismatch")


async def synchronize(
    dsn: str, path: Path, private: Path, default: str, port: int, apply: bool, guard: SubscriptionFallback | None = None
) -> dict[str, object]:
    lines: Final = sources(path, private)
    if guard and guard.lines != lines:
        raise Conflict("Restart required after changing subscription bindings")
    desktop: Final = read_private(private / "desktop-key").strip()
    messages: Final = read_private(private / "messages-key").strip()
    tokens: Final = (hash_token(desktop), hash_token(messages))
    before, keys = await asyncio.to_thread(snapshot, dsn, lines, tokens)
    models: Final = await discover(lines, keys, private)
    routes: Final = deployments(lines, models, reserves=guard is not None)
    changes: Final = await asyncio.to_thread(apply_plan, dsn, lines, keys, tokens, before, routes, default, apply)
    if apply:
        previous: Final = guard.routes if guard else {}
        try:
            if guard:
                guard.publish(routes)
            live: Final = await reload_catalog(tokens)
            if routes.keys() - live:
                raise Conflict("Missing live deployments")
            await verify(port, (desktop, messages), routes, changes)
        except (Exception, asyncio.CancelledError):
            if guard:
                guard.publish(previous)
            try:
                await asyncio.to_thread(restore, dsn, tokens, changes)
                restored: Final = await reload_catalog(tokens)
                if restored.intersection(changes.created):
                    raise Conflict("Orphaned deployment")
            except Exception:
                raise HTTPException(500, "Recovery needs operator verification") from None
            raise Conflict("Publication failed and was rolled back") from None
    return {
        "applied": apply,
        "models": models,
        "created": changes.created,
        "previous_labels": changes.previous_labels,
        "desktop_before": before.desktop,
        "desktop_after": changes.desired,
        "messages": before.messages,
    }


def validate_local_catalog(
    db: psycopg.Connection,
    lines: tuple[Line, ...],
    private: Path,
    default: str,
    *,
    legacy: bool = False,
    allow_blocked_reserves: bool = False,
    bound_private: Path | None = None,
) -> dict[str, Deployment]:
    from litellm.proxy.common_utils.local_subscriptions import registered_deployments

    rows: Final = db.execute(
        """SELECT model_id,model_name,blocked FROM "LiteLLM_ProxyModelTable" FOR SHARE"""
    ).fetchall()
    active: Final = {key: name for key, name, blocked in rows if not blocked}
    models: Final = {
        name: name for identifier, name in active.items() if identifier == f"{PREFIX}{name}-pro-{PLANS[0]}"
    }
    blocked_ids: Final = {
        key for key, name, blocked in rows if blocked and any(key == reserve_id(name, plan) for plan in PLANS)
    }
    if blocked_ids and not allow_blocked_reserves:
        raise Conflict("Unexpected blocked reserve")
    if not MESSAGES.issubset(models) or any(not SLUG.fullmatch(slug) or slug.endswith("-api") for slug in models):
        raise Conflict("Unexpected local catalog")
    routes: Final = deployments(lines, models, reserves=not blocked_ids)
    if blocked_ids != {key for key, route in routes.items() if route.blocked}:
        raise Conflict("Partial reserve block")
    independent: Final = registered_deployments(private, bound_private or private.absolute(), active)
    aliases: Final = {route.alias for route in independent.values()}
    if len(aliases) != len(independent) or aliases.intersection(route.alias for route in routes.values()):
        raise Conflict("Subscription alias collision")
    routes.update(independent)
    if active != {identifier: route.alias for identifier, route in routes.items() if not route.blocked}:
        raise Conflict("Incomplete local deployment set")
    if legacy:
        for identifier, route in routes.items():
            if route.params.get("api_base") == DISABLED_BASE:
                routes[identifier] = replace(route, params={k: v for k, v in route.params.items() if k != "api_base"})
    inventory(db, routes, lines)
    api_keys(db, lines)
    tokens: Final = (
        hash_token(read_private(private / "desktop-key").strip()),
        hash_token(read_private(private / "messages-key").strip()),
    )
    desktop: Final = grants(db, tokens).desktop
    # Retired models retain deployment rows for history, but lose both grants.
    visible: Final = set(models).intersection(desktop)
    expected: Final = aliases | visible | {f"{name}-api" for name in visible}
    if default not in desktop or not MESSAGES.issubset(visible) or sorted(desktop) != sorted(expected):
        raise Conflict("Unexpected desktop grants")
    return routes


def restore_guard(
    dsn: str, lines: tuple[Line, ...], port: int | Literal["openai"], *, private: Path, default: str
) -> SubscriptionFallback:
    guard: Final = SubscriptionFallback(lines, port)
    with connect(dsn) as db:
        if port == "openai":
            verified: Final = validate_local_catalog(db, lines, private, default)
            guard.publish(
                {identifier: route for identifier, route in verified.items() if identifier.startswith(PREFIX)}
            )
            return guard
        if db.execute("""SELECT to_regclass('"LiteLLM_ProxyModelTable"')""").fetchone()[0]:
            models: Final = dict(
                db.execute("""SELECT model_name,model_info->>'display_name' FROM "LiteLLM_ProxyModelTable"
                WHERE model_id LIKE 'local-codex-auto-native-%-reserve-api-%' AND blocked IS NOT TRUE""")
            )
            if models:
                routes: Final = deployments(lines, models, reserves=True)
                _, missing, _ = inventory(db, routes, lines)
                if missing:
                    raise Conflict("Incomplete reserve configuration")
                guard.publish(routes)
    return guard


def register_catalog(
    app: FastAPI,
    path: Path,
    private: Path,
    default: str,
    port: int,
    mock_reserve_port: int | None = None,
    *,
    enable_reserve_api: bool = False,
) -> None:
    lock: Final = asyncio.Lock()
    # Capture the validated libpq URL before proxy_cli appends Prisma-only parameters.
    dsn: Final = os.environ["DATABASE_URL"]
    if enable_reserve_api and mock_reserve_port is not None:
        raise Conflict("Ambiguous reserve destination")
    destination: Final[int | Literal["openai"] | None] = "openai" if enable_reserve_api else mock_reserve_port
    lines: Final = sources(path, private)
    guard: Final = (
        restore_guard(dsn, lines, destination, private=private, default=default) if destination is not None else None
    )

    @app.post("/local/catalog/sync", include_in_schema=False)
    async def sync(request: Request, apply: bool = False) -> dict[str, object]:
        expected: Final = "Bearer " + os.environ["LITELLM_MASTER_KEY"]
        if "origin" in request.headers or not secrets.compare_digest(
            request.headers.get("authorization", "").encode(), expected.encode()
        ):
            raise HTTPException(403, "Administrator required")
        return await run_sync(apply)

    from litellm.proxy.common_utils import local_subscriptions

    onboarding: Final = local_subscriptions.Onboarding(dsn, private.absolute(), port, lock)
    names: Final = {line.suffix: line.value for line in lines if line.binding == "litellm_credential_name"}
    onboarding.usage.api = ApiCredits(onboarding.usage, names, dsn)

    async def run_sync(apply: bool) -> dict[str, object]:
        if lock.locked():
            raise HTTPException(409, "Catalog sync already running")
        async with lock:
            # A disconnected caller must not abandon a committing database thread before publication.
            async def publish() -> dict[str, object]:
                result: Final = await synchronize(dsn, path, private, default, port, apply, guard)
                if apply and onboarding.usage.pricing:
                    from litellm.proxy import proxy_server

                    onboarding.usage.pricing.catalog(proxy_server.llm_router.registry().deployments())
                if apply and result["desktop_before"] != result["desktop_after"]:
                    async with onboarding.status_lock:
                        onboarding.checked_at = float("-inf")
                return result

            task: Final = asyncio.create_task(publish())
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise
            except HTTPException:
                raise
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from None
            except Exception:
                raise HTTPException(503, "Cannot synchronize local catalog") from None

    from litellm.proxy.common_utils.desktop_sessions import DesktopSessions

    app.add_middleware(DesktopSessions, private=private)
    policy: Final = guard or SubscriptionFallback((), None)
    local_subscriptions.mount(app, onboarding, run_sync, guard is not None)
    policy.usage = onboarding.usage
    mount(app, policy)

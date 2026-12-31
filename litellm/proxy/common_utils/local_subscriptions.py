"""Dashboard-only device authorization for the single-worker loopback gateway."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import httpx
import jwt
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from litellm.llms.chatgpt import authenticator as oauth
from litellm.llms.chatgpt.managed_auth import ManagedAuthenticator, _expiry, _replace, read_private
from litellm.proxy.common_utils import local_catalog as catalog
from litellm.proxy.common_utils.local_pricing import LocalPricing
from litellm.proxy.common_utils.subscription_routes import JOB_ID, PLANS, auth_file, subscription_account
from litellm.proxy.common_utils.subscription_usage import LimitsChanged, SubscriptionUsage

AUTHORIZATION_SECONDS = 15 * 60
DEVICE_RETRY_SECONDS = oauth.DEVICE_CODE_COOLDOWN_SECONDS
MODEL_PREFERENCE = ("gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-luna")
BUSY = {"starting", "waiting", "publishing"}


class OnboardingError(Exception):
    pass


class InvalidSubscription(OnboardingError):
    pass


class Registration(BaseModel, frozen=True, strict=True):
    owner: str = Field(min_length=1)
    provider: Literal["chatgpt"]
    name: str = Field(min_length=1, max_length=48)
    model: str | None
    complete: bool = False
    alias: str | None = None


def subscription_alias(model: str, job_id: str) -> str:
    return f"{model}-sub-{job_id[:12]}"


def check_directory(folder: Path) -> None:
    info: Final = folder.lstat()
    if folder.is_symlink() or not folder.is_dir() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Unsafe subscription directory")


def registrations(private: Path) -> dict[str, Registration]:
    directory: Final = private / "subscriptions"
    result: Final[dict[str, Registration]] = {}
    if not directory.exists() and not directory.is_symlink():
        return result
    check_directory(directory)
    for folder in directory.iterdir():
        check_directory(folder)
        if not JOB_ID.fullmatch(folder.name):
            raise catalog.Conflict("Invalid subscription directory")
        files: Final = {path.name for path in folder.iterdir()}
        if not files - {"auth.lock"}:
            continue
        if not {"registration.json", "auth.json"} <= files or files - {
            "auth.json",
            "registration.json",
            "auth.lock",
            "auth.refresh.json",
        }:
            raise catalog.Conflict("Incomplete subscription files")
        saved: Final = Registration.model_validate_json(read_private(folder / "registration.json"))
        if saved.model is not None and saved.model not in MODEL_PREFERENCE:
            raise catalog.Conflict("Unexpected subscription model")
        if saved.complete:
            if not saved.model or saved.alias != subscription_alias(saved.model, folder.name):
                raise catalog.Conflict("Subscription alias mismatch")
        elif saved.alias is not None:
            raise catalog.Conflict("Unexpected pending alias")
        result[folder.name] = saved
    return result


def registered_deployments(private: Path, bound_private: Path, active: dict[str, str]) -> dict[str, catalog.Deployment]:
    saved: Final = registrations(private)
    routes: Final[dict[str, catalog.Deployment]] = {}
    if not saved:
        return routes
    accounts: Final = {ManagedAuthenticator(private / auth_file(plan)).account for plan in PLANS}
    for job_id, record in saved.items():
        identifier: Final = f"local-subscription-{job_id}"
        relative: Final = Path("subscriptions") / job_id / "auth.json"
        account: Final = ManagedAuthenticator(private / relative).account
        # A failed publication can leave the registration pending on either side of the DB commit.
        if not record.complete and identifier not in active:
            continue
        if not record.model or account in accounts:
            raise catalog.Conflict("Invalid or duplicate subscription account")
        accounts.add(account)
        routes[identifier] = catalog.Deployment(
            subscription_alias(record.model, job_id),
            f"{record.name}（ChatGPT 订阅）",
            {"model": "chatgpt/" + record.model, "chatgpt_auth_file": str(bound_private / relative)},
        )
    return routes


def pending_routes(directory: Path):
    for path in directory.glob("*/registration.json"):
        if not JOB_ID.fullmatch(path.parent.name) or path.parent.is_symlink():
            continue
        try:
            saved = json.loads(read_private(path))
        except (OSError, ValueError):
            continue
        if isinstance(saved, dict) and saved.get("provider") == "chatgpt" and isinstance(saved.get("name"), str):
            yield path.parent.name, saved


@dataclass(frozen=True)
class Route:
    path: Path
    name: str
    models: list[str]
    used: float | None


def routes(dsn: str, private: Path) -> list[Route]:
    desktop: Final = catalog.hash_token(read_private(private / "desktop-key").strip())
    with catalog.connect(dsn) as db:
        rows = db.execute(
            """
            SELECT m.model_id, m.model_name, m.model_info->>'local_subscription_id',
                   m.model_info->>'subscription_label', extract(epoch FROM max(s."startTime")),
                   EXISTS (SELECT 1 FROM "LiteLLM_VerificationToken" k
                           WHERE k.token=%s AND k.blocked IS NOT TRUE
                           AND (k.expires IS NULL OR k.expires>now()) AND m.model_name=ANY(k.models))
            FROM "LiteLLM_ProxyModelTable" m
            LEFT JOIN "LiteLLM_SpendLogs" s ON s.model_id=m.model_id AND s.status='success'
            WHERE m.blocked IS NOT TRUE AND (m.model_id LIKE 'local-codex-auto-%%-pro-%%'
                OR m.model_info->>'local_subscription_provider'='chatgpt')
            GROUP BY m.model_id ORDER BY m.model_name
        """,
            (desktop,),
        ).fetchall()
    result = []
    for plan in PLANS:
        path = private / auth_file(plan)
        matches = [r for r in rows if subscription_account(r[0]) == path.parent.name]
        used = max((float(r[4]) for r in matches if r[4]), default=None)
        result.append(Route(path, f"ChatGPT Pro {plan}", [r[1] for r in matches if r[5]], used))
    for _, alias, identifier, label, stamp, granted in rows:
        if identifier and JOB_ID.fullmatch(identifier):
            result.append(
                Route(
                    private / "subscriptions" / identifier / "auth.json",
                    label or alias,
                    [alias] if granted else [],
                    float(stamp) if stamp else None,
                )
            )
    return result


@dataclass
class Authorization:
    id: str
    owner: str = field(repr=False)
    provider: str
    name: str
    started: float = field(default_factory=time.time)
    state: str = "starting"
    detail: str = "正在获取设备码…"
    code: str | None = field(default=None, repr=False)
    alias: str | None = None
    task: asyncio.Task | None = field(default=None, repr=False)

    def public(self):
        return {
            "id": self.id,
            "provider": self.provider,
            "name": self.name,
            "state": self.state,
            "detail": self.detail,
            "code": self.code,
            "alias": self.alias,
            "verify_url": "https://auth.openai.com/codex/device" if self.code else None,
        }


class Onboarding:
    def __init__(self, dsn: str, private: Path, port: int, lock: asyncio.Lock):
        self.port = port
        self.dsn = dsn
        self.private = private
        self.directory = private / "subscriptions"
        self.directory.mkdir(mode=0o700, exist_ok=True)
        if self.directory.is_symlink() or self.directory.stat().st_mode & 0o077:
            raise PermissionError("Unsafe subscription directory")
        self.route_lock = lock
        self.job: Authorization | None = None
        self.last_login: dict[str, float] = {}
        self.rows = routes(dsn, private)
        self.checked_at = time.monotonic()
        self.status_lock = asyncio.Lock()
        self.usage = SubscriptionUsage(private)
        for route in self.rows:
            if route.path.parent.parent == self.directory:
                oauth.register_file_authenticator(ManagedAuthenticator(route.path))
            self.usage.register(route.path)

    async def statuses(self):
        async with self.status_lock:
            if not self.route_lock.locked() and time.monotonic() - self.checked_at >= 300:
                self.rows = await asyncio.to_thread(routes, self.dsn, self.private)
                self.checked_at = time.monotonic()
            return [self.status(row) for row in self.rows]

    def status(self, route: Route):
        expires = None
        try:
            auth = ManagedAuthenticator(route.path)
            record = auth._read_auth_file()
            expires = _expiry(record)
            identifier = route.path.parent.name
            if expires <= time.time() + 60:
                detail = (
                    "下次使用时刷新"
                    if record.get("refresh_token") and auth._last_check().state != "reauthorize"
                    else "需要重新授权"
                )
            elif identifier in self.usage.failed or identifier not in self.usage.updated:
                detail = "暂时无法验证"
            else:
                detail = "授权有效"
                if not record.get("refresh_token"):
                    detail += "，到期后需重新授权"
        except Exception:
            detail = "暂时无法验证"
        return dict(
            name=route.name,
            models=route.models,
            expires=expires,
            last_used=route.used,
            detail=detail,
            **self.usage.status(route.path.parent.name),
        )

    def current(self, owner):
        if self.job and self.job.owner == owner:
            return self.job
        if self.job and self.job.state in BUSY:
            return None
        for identifier, saved in pending_routes(self.directory):
            if saved.get("owner") == owner and not saved.get("complete"):
                self.job = Authorization(
                    identifier,
                    owner,
                    saved["provider"],
                    saved["name"],
                    state="retry",
                    detail="授权已保存。可以继续建立路由。",
                )
                return self.job
        return None

    def start(self, owner, provider, name):
        if provider != "chatgpt":
            raise OnboardingError("这个提供商暂未开放自助授权。")
        previous = self.current(owner)
        if (self.job and self.job.state in BUSY) or (previous and previous.state == "retry"):
            raise OnboardingError("请先完成或取消当前的订阅接入。")
        remaining = DEVICE_RETRY_SECONDS - (time.monotonic() - self.last_login.get(owner, -DEVICE_RETRY_SECONDS))
        if remaining > 0:
            raise OnboardingError(f"请在 {int(remaining) + 1} 秒后再申请设备码。")
        name = name.strip()
        if (
            not name
            or len(name) > 48
            or any(ord(char) < 32 for char in name)
            or re.search(r"\b(?:sk-|eyJ)[A-Za-z0-9_.-]{10,}", name)
        ):
            raise OnboardingError("请输入订阅名称。")
        self.job = job = Authorization(secrets.token_hex(12), owner, provider, name)
        self.last_login[owner] = time.monotonic()
        job.task = asyncio.create_task(self.run(job))
        return job

    def cancel(self, job):
        if job.state in {"starting", "waiting"} and job.task:
            job.state, job.detail, job.code = "cancelled", "已取消本次授权。", None
            job.task.cancel()
        elif job.state not in {"failed", "cancelled", "complete"}:
            raise OnboardingError("授权已保存，请继续建立路由。")

    def retry(self, job):
        if job.state != "retry" or (job.task and not job.task.done()):
            raise OnboardingError("当前没有需要重试的路由。")
        job.state, job.detail = "publishing", "正在恢复路由配置…"
        job.task = asyncio.create_task(self.finish(job))

    def registration(self, job):
        return self.directory / job.id / "registration.json"

    async def authorize(self, job: Authorization, auth_file: Path):
        auth = oauth.Authenticator(str(auth_file))
        async with asyncio.timeout(AUTHORIZATION_SECONDS):
            device = await asyncio.to_thread(auth._request_device_code)
            code = device["user_code"]
            if not re.fullmatch(r"[A-Za-z0-9-]{5,24}", code):
                raise OnboardingError("设备码格式错误，请重试。")
            job.state, job.code, job.detail = "waiting", code, "正在等待网页确认。"
            # Poll asynchronously so cancellation stops the exchange immediately.
            async with httpx.AsyncClient(trust_env=False, timeout=15) as client:
                while True:
                    response = await client.post(
                        oauth.CHATGPT_DEVICE_TOKEN_URL,
                        json={"device_auth_id": device["device_auth_id"], "user_code": code},
                    )
                    if response.status_code not in (403, 404):
                        data = response.raise_for_status().json()
                        if all(data.get(k) for k in ("authorization_code", "code_challenge", "code_verifier")):
                            break
                    await asyncio.sleep(max(int(device["interval"]), oauth.DEVICE_CODE_POLL_SLEEP_SECONDS))
            tokens = await asyncio.to_thread(auth._exchange_code_for_tokens, data)
            _replace(auth_file, auth._build_auth_record(tokens))

    async def run(self, job):
        folder = self.directory / job.id
        auth_file = folder / "auth.json"
        created = False
        try:
            folder.mkdir(mode=0o700)
            created = True
            await self.authorize(job, auth_file)
            job.code, job.state, job.detail = None, "publishing", "授权完成，正在检查账号权限…"
            _replace(
                self.registration(job), {"owner": job.owner, "provider": job.provider, "name": job.name, "model": None}
            )
            await self.finish(job)
        except asyncio.CancelledError:
            job.state, job.detail = "cancelled", "已取消本次授权。"
        except (OnboardingError, TimeoutError) as exc:
            job.state = "failed"
            job.detail = str(exc) if isinstance(exc, OnboardingError) else "设备码已过期。请重新发起授权。"
        except Exception:
            job.state, job.detail = "failed", "授权验证未完成。请重试。"
        finally:
            job.code = None
            if created and not folder.is_symlink() and not self.registration(job).is_file():
                auth_file.unlink(missing_ok=True)

    def snapshot(self, tokens):
        with catalog.connect(self.dsn) as db:
            return catalog.grants(db, tokens)

    def insert(self, job, model, alias, identifier, tokens, before):
        params = {"model": "chatgpt/" + model, "chatgpt_auth_file": str(self.directory / job.id / "auth.json")}
        info = {
            "id": identifier,
            "mode": "responses",
            "display_name": f"{job.name}（ChatGPT 订阅）",
            "subscription_label": job.name,
            "local_subscription_provider": "chatgpt",
            "local_subscription_id": job.id,
        }
        with catalog.connect(self.dsn) as db:
            db.execute('LOCK TABLE "LiteLLM_ProxyModelTable" IN SHARE ROW EXCLUSIVE MODE')
            if catalog.grants(db, tokens) != before:
                raise OnboardingError("权限已变更，请复核后重试。")
            rows = db.execute(
                """SELECT model_id, model_name, model_info, litellm_params, blocked
                FROM "LiteLLM_ProxyModelTable" WHERE model_id=%s OR model_name=%s""",
                (identifier, alias),
            ).fetchall()
            if rows:
                # A previous commit may have survived a failed cache reload. Never re-grant a revoked alias.
                if (
                    len(rows) != 1
                    or rows[0][:3] != (identifier, alias, info)
                    or rows[0][4]
                    or alias not in before.desktop
                ):
                    raise OnboardingError("已有路由或授权冲突。")
                if {
                    k: catalog.decrypt_if_encrypted_with(v, os.environ["LITELLM_SALT_KEY"])
                    for k, v in rows[0][3].items()
                } != params:
                    raise OnboardingError("路由绑定已变更。")
                return
            if alias in before.desktop:
                raise OnboardingError("别名已存在。")
            encrypted = {k: catalog.encrypt_value_helper(v) for k, v in params.items()}
            db.execute(
                """INSERT INTO "LiteLLM_ProxyModelTable"
                (model_id,model_name,litellm_params,model_info,created_by,updated_by)
                VALUES (%s,%s,%s,%s,'local-subscription','local-subscription')""",
                (identifier, alias, Jsonb(encrypted), Jsonb(info)),
            )
            catalog.set_models(db, tokens[0], [*before.desktop, alias])

    async def finish(self, job: Authorization):
        async with self.route_lock:
            try:
                source = self.registration(job)
                saved = json.loads(read_private(source))
                auth = ManagedAuthenticator(source.parent / "auth.json")
                desktop = read_private(self.private / "desktop-key").strip()
                messages = read_private(self.private / "messages-key").strip()
                tokens = (catalog.hash_token(desktop), catalog.hash_token(messages))
                before = await asyncio.to_thread(self.snapshot, tokens)
                model = saved.get("model")
                if model is None:
                    for route in await asyncio.to_thread(routes, self.dsn, self.private):
                        if ManagedAuthenticator(route.path).account == auth.account:
                            raise InvalidSubscription("该账号已接入，请选择其他账号。")
                    async with httpx.AsyncClient(trust_env=False, timeout=12) as client:
                        try:
                            models = await catalog.subscription_models(self.private, client, auth)
                        except httpx.HTTPStatusError as exc:
                            if exc.response.status_code == 401:
                                raise InvalidSubscription("授权被拒绝，请重新登录。") from None
                            raise
                    model = next((name for name in MODEL_PREFERENCE if name in models), None)
                    if not model:
                        raise InvalidSubscription("该账号没有可接入的模型。")
                    saved["model"] = model
                    _replace(source, saved)
                if model not in MODEL_PREFERENCE:
                    raise OnboardingError("无法识别的模型。")
                alias = subscription_alias(model, job.id)
                identifier = f"local-subscription-{job.id}"
                await asyncio.to_thread(self.insert, job, model, alias, identifier, tokens, before)
                oauth.register_file_authenticator(auth)
                self.usage.register(source.parent / "auth.json")
                async with httpx.AsyncClient(trust_env=False, timeout=8) as usage_client:
                    await self.usage.poll(usage_client, job.id)
                if identifier not in await catalog.reload_catalog(tokens):
                    raise OnboardingError("等待网关加载路由。")
                async with httpx.AsyncClient(trust_env=False, timeout=12) as client:
                    response = await client.get(
                        f"http://127.0.0.1:{self.port}/v1/models",
                        params={"client_version": catalog.VERSION},
                        headers={"Authorization": "Bearer " + desktop},
                    )
                    if alias not in {row["slug"] for row in response.raise_for_status().json()["models"]}:
                        raise OnboardingError("等待桌面目录更新。")
                _replace(source, {**saved, "complete": True, "alias": alias})
                self.checked_at = float("-inf")
                job.state, job.alias, job.detail = "complete", alias, "已添加独立路由。"
            except InvalidSubscription as exc:
                self.registration(job).unlink(missing_ok=True)
                (self.directory / job.id / "auth.json").unlink(missing_ok=True)
                job.state, job.detail = "failed", str(exc)
            except Exception as exc:
                job.state = "retry"
                job.detail = str(exc) if isinstance(exc, OnboardingError) else "授权已保存，请重试注册。"


def mount(
    app: FastAPI,
    onboarding: Onboarding,
    sync: Callable[[bool], Awaitable[dict[str, object]]],
    reserve_available: bool,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    usage = onboarding.usage
    pricing = LocalPricing(onboarding.private)
    usage.pricing = pricing
    app.state.local_pricing = pricing
    origin = f"http://127.0.0.1:{onboarding.port}"

    async def owner(request: Request):
        if not request.client or request.client.host != "127.0.0.1" or request.headers.get("host") != origin[7:]:
            raise HTTPException(403, "Loopback only")
        if any(k in request.headers for k in ("authorization", "x-litellm-api-key", "x-api-key", "api-key")):
            raise HTTPException(403, "Dashboard session required")
        if request.headers.get("origin", origin if request.method == "GET" else "") != origin:
            raise HTTPException(403, "Invalid request origin")
        if (
            request.headers.get("x-gateway-view") != "dashboard"
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
        ):
            raise HTTPException(403, "Dashboard access only")
        try:
            session = jwt.decode(
                request.cookies.get("token", ""),
                proxy_server.master_key,
                algorithms=["HS256"],
                options={"require": ["exp", "key", "user_id"]},
            )
        except jwt.InvalidTokenError:
            raise HTTPException(401, "Sign in to AI Gateway") from None
        if session.get("user_role") != "proxy_admin":
            raise HTTPException(403, "Administrator access required")
        try:
            auth = await user_api_key_auth(
                request=request,
                api_key="Bearer " + session["key"],
                azure_api_key_header=None,
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                custom_litellm_key_header=None,
            )
        except Exception:
            raise HTTPException(401, "Invalid dashboard session") from None
        if auth.user_role != "proxy_admin" or not auth.user_id or auth.user_id != session["user_id"]:
            raise HTTPException(403, "Administrator access required")
        return auth.user_id

    @app.get("/local/subscriptions", include_in_schema=False)
    @app.post("/local/subscriptions/{action}", include_in_schema=False)
    async def subscriptions(request: Request, action: str = ""):
        user = await owner(request)
        if request.method == "GET" and action:
            raise HTTPException(405)
        try:
            if action == "sync":
                await sync(True)
                pricing.catalog(proxy_server.llm_router.registry().names())
            elif action == "refresh":
                await usage.refresh()
            elif action in ("start", "cancel", "retry", "limits", "reserve", "credit", "pricing"):
                try:
                    body = await request.json()
                except ValueError:
                    raise HTTPException(400) from None
                if not isinstance(body, dict):
                    raise HTTPException(400)
                if action == "limits":
                    usage.configure(body)
                elif action == "pricing":
                    if not pricing.edit(body):
                        raise HTTPException(409, "Model pricing changed")
                    return JSONResponse({"saved": True})
                elif action == "credit":
                    if not usage.api or not usage.api.reset(body):
                        raise HTTPException(409, "API credential or balance changed")
                elif action == "reserve":
                    if not reserve_available or set(body) != {"enabled"} or type(body["enabled"]) is not bool:
                        raise HTTPException(400)
                    usage.save(usage.settings.model_copy(update={"reserve_on_limit": body["enabled"]}))
                elif action == "start":
                    if not isinstance(body.get("name"), str):
                        raise HTTPException(400)
                    onboarding.start(user, "chatgpt", body["name"])
                else:
                    current = onboarding.current(user)
                    if not current or current.id != body.get("id"):
                        raise HTTPException(404)
                    if action == "cancel":
                        onboarding.cancel(current)
                    else:
                        onboarding.retry(current)
            elif action:
                raise HTTPException(404)
        except LimitsChanged as exc:
            raise HTTPException(409, str(exc)) from None
        except ValueError:
            raise HTTPException(400, "Invalid subscription settings") from None
        except OnboardingError as exc:
            raise HTTPException(409, str(exc)) from None
        statuses = await onboarding.statuses()
        job = onboarding.current(user)
        return JSONResponse(
            {
                "subscriptions": statuses,
                "api_credits": usage.api.status() if usage.api else [],
                "job": job.public() if job else None,
                "reserve_available": reserve_available,
                "reserve_on_limit": usage.settings.reserve_on_limit,
            },
            headers={"Cache-Control": "no-store"},
        )

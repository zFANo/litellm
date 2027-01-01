"""Single-worker subscription limits for the local gateway."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, ClassVar, Final, Literal

import httpx
from fastapi import HTTPException
from websockets.exceptions import ConnectionClosed

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.litellm_logging import priced_router_model_id
from litellm.proxy.common_utils.subscription_routes import DISABLED_BASE, PLANS, PREFIX, auth_file, subscription_account
from litellm.proxy.common_utils.subscription_usage import SubscriptionUsage
from litellm.types.router import RouterRateLimitError, RouterRateLimitErrorBasic
from litellm.types.utils import CallTypes

if TYPE_CHECKING:
    from fastapi import FastAPI

    from litellm.proxy.common_utils.local_catalog import Deployment, Line

WINDOW_SECONDS: Final = 60
ISOLATION_SECONDS: Final = 300
REASONING_SECONDS: Final = 600
logger: Final = logging.getLogger(__name__)


@dataclass
class SubscriptionRequest:
    active: str = ""
    failure: int | None = None
    reasoning_since: float | None = None
    warned: bool = False

    def observe(self, chunk: object, now: float) -> None:
        kind: Final = getattr(chunk, "type", "")
        if not isinstance(kind, str) or self.warned:
            return
        if kind in ("response.created", "response.in_progress", "response.queued"):
            return
        reasoning: Final = (
            getattr(getattr(chunk, "item", None), "type", "") == "reasoning"
            if kind in ("response.output_item.added", "response.output_item.done")
            else kind.startswith("response.reasoning")
        )
        if not reasoning:
            self.reasoning_since = None
        elif self.reasoning_since is None:
            self.reasoning_since = now
        elif now - self.reasoning_since >= REASONING_SECONDS:
            self.warned = True
            logger.warning(
                "Subscription reasoning only deployment=%s seconds=%.1f", self.active, now - self.reasoning_since
            )


subscription_request: Final[ContextVar[SubscriptionRequest | None]] = ContextVar("subscription_request", default=None)


def failure_status(error: Exception) -> int | None:
    cause: Final = getattr(error, "original_exception", None) or error
    status: Final = getattr(cause, "status_code", None)
    if isinstance(cause, (TimeoutError, httpx.TimeoutException, litellm.Timeout)) or status in (408, 504):
        return 504
    if isinstance(cause, (ConnectionClosed, httpx.TransportError, litellm.APIConnectionError)) or (
        isinstance(status, int) and 500 <= status < 600
    ):
        return 503
    return None


class SubscriptionError(HTTPException):
    def __init__(self, status: int) -> None:
        self.code = "request_timeout" if status == 504 else "server_error"
        self.message = "Subscription upstream read timed out" if status == 504 else "Subscription upstream unavailable"
        super().__init__(status, self.message)


def deployment_id(data: Mapping[str, object]) -> str:
    identifier: Final = (as_str_mapping(data.get("model_info")) or {}).get("id")
    return identifier if isinstance(identifier, str) else ""


class SubscriptionFallback(CustomLogger):
    runs_on_no_log_requests: ClassVar[bool] = True

    def __init__(
        self, lines: tuple[Line, ...], port: int | Literal["openai"] | None, clock: Callable[[], float] = time.monotonic
    ) -> None:
        super().__init__()
        self.usage: SubscriptionUsage | None = None
        if port is None:
            self.destination = None
        elif port == "openai":
            self.destination = "https://api.openai.com/v1"
        elif type(port) is int and 1 <= port <= 65535:
            self.destination = f"http://127.0.0.1:{port}/v1"
        else:
            raise ValueError("Invalid simulation port")
        self.lines = lines
        self.clock = clock
        self.routes: Mapping[str, Deployment] = {}
        self.aliases: frozenset[str] = frozenset()
        self.limited_until: dict[str, float] = {}
        self.failed_once: set[str] = set()  # mutable-ok: per-route streaks change on every outcome
        self.isolated_until: dict[str, float] = {}  # mutable-ok: expire individual routes on lookup

    def publish(self, routes: Mapping[str, Deployment]) -> None:
        self.routes = routes
        self.aliases = frozenset(route.alias for route in routes.values())
        self.limited_until = {key: end for key, end in self.limited_until.items() if key in routes}
        self.failed_once.intersection_update(routes)
        self.isolated_until = {key: end for key, end in self.isolated_until.items() if key in routes}

    def isolated(self, identifier: str) -> bool:
        if self.isolated_until.get(identifier, 0) > self.clock():
            return True
        self.isolated_until.pop(identifier, None)
        return False

    def record_failure(self, identifier: str, error: Exception) -> int | None:
        status: Final = failure_status(error)
        if status is None:
            self.failed_once.discard(identifier)
        elif not self.isolated(identifier):
            if identifier in self.failed_once:
                self.failed_once.discard(identifier)
                self.isolated_until[identifier] = self.clock() + ISOLATION_SECONDS
            else:
                self.failed_once.add(identifier)
        logger.warning(
            "Subscription failure deployment=%s error=%s status=%s isolated=%s",
            identifier,
            type(error).__name__,
            status or getattr(error, "status_code", None),
            identifier in self.isolated_until,
        )
        return status

    def ready(self, slug: str) -> bool:
        now: Final = self.clock()
        for plan in PLANS:
            state = self.usage.state(auth_file(plan).parent.name) if self.usage else "ok"
            if state == "limited":
                if not self.usage or not self.usage.settings.reserve_on_limit:
                    return False
            elif state == "paused" or self.limited_until.get(f"{PREFIX}{slug}-pro-{plan}", 0) <= now:
                return False
        return self.destination is not None

    def paused(self, identifier: str, params: Mapping[str, object]) -> bool:
        if not self.usage:
            return False
        account: Final = subscription_account(identifier)
        if account and self.usage.state(account) != "ok":
            return True
        path: Final = params.get("chatgpt_auth_file")
        return bool(
            path and any(str(file) == path and self.usage.state(key) != "ok" for key, file in self.usage.paths.items())
        )

    def allowed(
        self, identifier: str, group: object, params: Mapping[str, object], call_type: CallTypes | None = None
    ) -> bool:
        if not self.route_allowed(identifier, group, params, call_type):
            return False
        return not self.usage or not self.usage.api or self.usage.api.allowed(identifier, params)

    def route_allowed(
        self, identifier: str, group: object, params: Mapping[str, object], call_type: CallTypes | None
    ) -> bool:
        if self.isolated(identifier) or self.paused(identifier, params):
            return False
        if self.destination is None:
            return params.get("api_base") != DISABLED_BASE and "-reserve-api-" not in identifier
        route: Final = self.routes.get(identifier)
        if route is None:
            return (
                not identifier.startswith(PREFIX)
                and group not in self.aliases
                and params.get("api_base") != DISABLED_BASE
            )
        if group != route.alias:
            return False
        provider: Final = "chatgpt" if "chatgpt_auth_file" in route.params else "openai"
        if params.get("custom_llm_provider", provider) != provider or params.get("base_url"):
            return False
        if provider == "chatgpt":
            # Messages bridges through completion to Responses, which resolves the
            # subscription token and drops order. Retain the account and model checks.
            return (
                params.get("model") == route.params["model"]
                and params.get("chatgpt_auth_file") == route.params["chatgpt_auth_file"]
                and params.get("order", route.params["order"]) == route.params["order"]
                and not params.get("litellm_credential_name")
            )
        expected = route.params
        # The Chat bridge normalizes openai/responses/<slug> and consumes order.
        if call_type == CallTypes.aresponses and params.get("api_key") and params.get("order") is None:
            expected = {**route.params, "model": str(route.params["model"]).replace("openai/responses/", "openai/", 1)}
            del expected["order"]
        if any(params.get(k) != v for k, v in expected.items()) or params.get("chatgpt_auth_file"):
            return False
        # Both bridges can resolve the named credential before the inner call.
        if params.get("api_key"):
            name: Final = str(route.params["litellm_credential_name"])
            if params["api_key"] != CredentialAccessor.get_credential_values(name).get("api_key"):
                return False
        if route.params.get("api_base") == DISABLED_BASE:
            return self.ready(route.alias)
        return True

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list[dict[str, object]],
        messages: object = None,
        request_kwargs: dict[str, object] | None = None,
        parent_otel_span: object = None,
    ) -> list[dict[str, object]]:
        eligible: Final = [
            row
            for row in healthy_deployments
            if self.allowed(deployment_id(row), model, as_str_mapping(row.get("litellm_params")) or {})
        ]
        request: Final = subscription_request.get()
        if eligible or not request or request.failure:
            return eligible
        if any(self.isolated(deployment_id(row)) for row in healthy_deployments):
            request.failure = 503
        return eligible

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        identifier: Final = deployment_id(kwargs)
        # Classifier subcalls carry attribution in litellm_metadata and routing in metadata.
        metadata: Final = as_str_mapping(kwargs.get("litellm_metadata")) or {}
        routing: Final = as_str_mapping(kwargs.get("metadata")) or {}
        group: Final = metadata.get("model_group", routing.get("model_group"))
        if not self.route_allowed(identifier, group, kwargs, call_type):
            # A rejected attempt can itself trigger the next order. Invalidate the
            # pair before returning control to the router on an identity mismatch.
            if isinstance(group, str) and group in self.aliases:
                for plan in PLANS:
                    self.limited_until.pop(f"{PREFIX}{group}-pro-{plan}", None)
            raise PermissionError("Subscription fallback denied")
        route: Final = self.routes.get(identifier)
        if route and "chatgpt_auth_file" in route.params:
            # Retrying a previously limited subscription invalidates stale evidence even on cancellation.
            self.limited_until.pop(identifier, None)
        request: Final = subscription_request.get()
        if request and call_type == CallTypes.aresponses:
            request.active = identifier if subscription_account(identifier) else ""
            request.reasoning_since = None
        reserve: Final = route is not None and route.params.get("api_base") == DISABLED_BASE
        bridge: Final = call_type in (CallTypes.anthropic_messages, CallTypes.acompletion)
        if reserve and not bridge:
            if self not in litellm.callbacks or kwargs.get("custom_llm_provider") != "openai":
                raise PermissionError("Reserve destination unavailable")
            if call_type != CallTypes.aresponses:
                raise PermissionError("Unsupported reserve operation")
        # Only the local Responses bridge records the inner request instead of the outer chat call.
        bridged: Final = bridge and (
            identifier.startswith(PREFIX) or str(kwargs.get("model", "")).startswith("openai/responses/")
        )
        if self.usage and self.usage.api and not self.usage.api.allowed(identifier, kwargs, send=not bridged):
            raise PermissionError("API credit unavailable")
        if reserve and not bridge:
            return {**kwargs, "api_base": self.destination}
        return None

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        if self.usage and self.usage.api:
            self.usage.api.logged(kwargs)

    async_log_failure_event = async_log_success_event

    async def async_post_call_streaming_deployment_hook(
        self, request_data: Mapping[str, object], response_chunk: object, call_type: CallTypes | None
    ) -> None:
        request: Final = subscription_request.get()
        if request and request.active and call_type in (CallTypes.responses, CallTypes.aresponses):
            request.observe(response_chunk, self.clock())

    async def async_post_call_failure_hook(
        self,
        request_data: Mapping[str, object],
        original_exception: Exception,
        user_api_key_dict: object,
        traceback_str: str | None = None,
    ) -> HTTPException | None:
        request: Final = subscription_request.get()
        if request is None:
            return None
        if isinstance(original_exception, (RouterRateLimitError, RouterRateLimitErrorBasic)):
            if request.failure:
                return SubscriptionError(request.failure)
        elif request.active and failure_status(original_exception):
            status: Final = self.record_failure(request.active, original_exception)
            request.active = ""
            if status:
                return SubscriptionError(status)
        return None

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: CallTypes | None,
        fallback_depth: int | None = None,
    ) -> None:
        identifier: Final = deployment_id(request_data)
        route: Final = self.routes.get(identifier)
        if not subscription_account(identifier) or call_type != CallTypes.aresponses:
            return
        status: Final = self.record_failure(identifier, exception)
        request: Final = subscription_request.get()
        if request:
            request.active = ""
            if status:
                request.failure = status
        if route is None or "chatgpt_auth_file" not in route.params:
            return
        metadata: Final = (
            as_str_mapping(request_data.get("litellm_metadata")) or as_str_mapping(request_data.get("metadata")) or {}
        )
        if (
            not isinstance(exception, (RouterRateLimitError, RouterRateLimitErrorBasic))
            and getattr(exception, "status_code", None) == 429
            and self.allowed(identifier, metadata.get("model_group"), request_data)
        ):
            self.limited_until[identifier] = self.clock() + WINDOW_SECONDS
        else:
            self.limited_until.pop(identifier, None)

    async def async_post_call_success_deployment_hook(
        self, request_data: Mapping[str, object], response: object, call_type: CallTypes | None
    ) -> None:
        # Completed Responses streams keep the deployment id in the logging metadata.
        identifier: Final = deployment_id(request_data) or priced_router_model_id(request_data.get("litellm_params"))
        if identifier:
            self.limited_until.pop(identifier, None)
            self.failed_once.discard(identifier)


def mount(app: FastAPI, guard: SubscriptionFallback) -> None:
    original: Final = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[object]:
        async with original(application) as state:
            if guard.usage and guard.usage.pricing:
                from litellm.proxy import proxy_server

                guard.usage.pricing.catalog(proxy_server.llm_router.registry().deployments())
            if guard.usage and guard.usage.api:
                await guard.usage.api.reconcile()
            litellm.logging_callback_manager.add_litellm_callback(guard)
            if guard not in litellm.callbacks:
                raise RuntimeError("Subscription fallback guard unavailable")
            worker: Final = asyncio.create_task(guard.usage.run()) if guard.usage else None
            try:
                yield state
            finally:
                if worker:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                guard.publish({})
                litellm.logging_callback_manager.remove_callback_from_list_by_object(
                    litellm.callbacks, guard, require_self=False
                )

    app.router.lifespan_context = lifespan

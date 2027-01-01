from __future__ import annotations

import hmac
import re
from pathlib import Path
from typing import Final

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm.llms.chatgpt.managed_auth import read_private
from litellm.llms.chatgpt.responses.continuation import Sessions, current
from litellm.proxy.common_utils.subscription_fallback import SubscriptionRequest, subscription_request


class DesktopSessions:
    def __init__(self, app: ASGIApp, private: Path) -> None:
        self.app = app
        self.key = private / "desktop-key"
        self.sessions = Sessions()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":

            async def lifecycle() -> Message:
                message = await receive()
                if message["type"] == "lifespan.shutdown":
                    await self.sessions.close()
                return message

            return await self.app(scope, lifecycle, send)
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        state: Final = subscription_request.set(SubscriptionRequest())
        try:
            await self._post(scope, receive, send)
        finally:
            subscription_request.reset(state)

    async def _post(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["path"] != "/v1/responses":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        key = headers.get("x-desktop-session", "")
        if not key:
            return await self.app(scope, receive, send)
        scope["headers"] = [(k, v) for k, v in scope["headers"] if k.lower() != b"x-desktop-session"]
        credentials = headers.getlist("x-litellm-api-key")
        if not (
            scope.get("client")
            and scope["client"][0] == "127.0.0.1"
            and re.fullmatch("[0-9a-f]{32}", key)
            and len(credentials) == 1
            and credentials[0]
            and hmac.compare_digest(credentials[0].encode(), read_private(self.key).strip().encode())
        ):
            return await self.app(scope, receive, send)
        token = current.set((self.sessions, key))
        try:
            await self.app(scope, receive, send)
        finally:
            current.reset(token)

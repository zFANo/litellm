import fcntl
import json
import math
import os
import stat
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final

import httpx
from pydantic import BaseModel, JsonValue, TypeAdapter

from .authenticator import TOKEN_EXPIRY_SKEW_SECONDS, Authenticator
from .common_utils import (
    GetAccessTokenError,
    JsonObject,
    RefreshAccessTokenError,
    decode_jwt_claims,
    extract_chatgpt_account_id,
)

EARLY_SECONDS: Final = 24 * 3600
ON_DEMAND_SECONDS: Final = 10 * 60
_RECORD: Final = TypeAdapter(JsonObject)


def read_private(path: Path) -> str:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        info: Final = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("Expected an owner-only credential file")
        return source.read().decode()


def _replace(path: Path, data: JsonObject, previous: str | None = None) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as draft:
        try:
            json.dump(data, draft)
            draft.flush()
            os.fsync(draft.fileno())
            if previous is not None and read_private(path) != previous:
                raise ValueError("Authorization changed during refresh")
            os.replace(draft.name, path)
        finally:
            Path(draft.name).unlink(missing_ok=True)


def _text(value: JsonValue | None) -> str:
    return value if isinstance(value, str) else ""


def _token_identity(record: JsonObject) -> str | None:
    ids: Final = (
        extract_chatgpt_account_id(_text(record.get("id_token"))),
        extract_chatgpt_account_id(_text(record.get("access_token"))),
    )
    known: Final = frozenset(value for value in ids if value)
    if len(known) > 1:
        raise ValueError("Conflicting subscription identity")
    return next(iter(known), None)


def _identity(record: JsonObject) -> str:
    token_account: Final = _token_identity(record)
    selected: Final = _text(record.get("account_id")) or token_account
    if not selected:
        raise ValueError("Missing subscription identity")
    return selected


def _expiry(record: JsonObject) -> float:
    expiry: Final = record.get("expires_at")
    value: Final = expiry if expiry is not None else decode_jwt_claims(_text(record.get("access_token"))).get("exp")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0
    return value


def _denied(error: RefreshAccessTokenError) -> bool:
    cause: Final = error.__context__
    if not isinstance(cause, httpx.HTTPStatusError):
        return False
    if cause.response.status_code in (401, 403):
        return True
    try:
        detail: Final = _RECORD.validate_json(cause.response.content).get("error")
    except ValueError:
        return False
    code: Final = detail.get("code") or detail.get("type") if isinstance(detail, dict) else detail
    return isinstance(code, str) and (code in {"invalid_grant", "invalid_token"} or code.startswith("refresh_token_"))


class RefreshState(BaseModel, frozen=True):
    revision: int = 0
    state: str = ""
    failures: int = 0
    notified: str = ""


class ManagedAuthenticator(Authenticator):
    def __init__(self, path: Path) -> None:
        super().__init__(str(path))
        self.path = Path(self.auth_file)
        if self.path.parent.is_symlink():
            raise PermissionError("Unsafe subscription directory")
        self.account = _identity(_RECORD.validate_json(read_private(self.path)))
        self.status_path = self.path.with_suffix(".refresh.json")

    def _read_auth_file(self) -> JsonObject:
        data: Final = _RECORD.validate_json(read_private(self.path))
        if _identity(data) != self.account:
            raise ValueError("Subscription identity changed")
        return data

    def get_account_id(self, access_token: str | None = None) -> str | None:
        return self.read_account_id(access_token)

    def _rotate(self, previous: str, record: JsonObject, now: float) -> str:
        token: Final = _text(record.get("refresh_token"))
        if not token or _identity(record) != self.account:
            raise ValueError("Subscription authorization required")
        refreshed: Final = self._request_refresh(token)
        updated: Final = self._build_auth_record(refreshed)
        minimum: Final = max(_expiry(record), now + TOKEN_EXPIRY_SKEW_SECONDS)
        if _identity(updated) not in (self.account, _token_identity(record)) or _expiry(updated) <= minimum:
            raise ValueError("Invalid refreshed subscription")
        _replace(self.path, {**record, **updated, "account_id": self.account}, previous)
        return refreshed["access_token"]

    def _lock(self) -> int:
        return os.open(self.path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)

    def get_access_token(self) -> str:
        try:
            data: Final = self._read_auth_file()
            access: Final = _text(data.get("access_token"))
            if access and _expiry(data) > time.time() + TOKEN_EXPIRY_SKEW_SECONDS:
                return access
            with os.fdopen(self._lock(), "r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                raw: Final = read_private(self.path)
                current: Final = _RECORD.validate_json(raw)
                if _identity(current) != self.account:
                    raise ValueError("Subscription identity changed")
                now: Final = time.time()
                fresh: Final = _text(current.get("access_token"))
                if fresh and _expiry(current) > now + TOKEN_EXPIRY_SKEW_SECONDS:
                    return fresh
                return self._rotate(raw, current, now)
        except (OSError, ValueError, RefreshAccessTokenError):
            raise GetAccessTokenError(status_code=401, message="Subscription refresh unavailable") from None

    def _check(self, previous: RefreshState, now: float) -> str:
        raw: Final = read_private(self.path)
        record: Final = _RECORD.validate_json(raw)
        if _identity(record) != self.account:
            return "reauthorize"
        remaining: Final = _expiry(record) - now
        if remaining > EARLY_SECONDS:
            return "waiting"
        if previous.state == "reauthorize" or not _text(record.get("refresh_token")):
            return "reauthorize"
        if remaining <= ON_DEMAND_SECONDS:
            return "on_demand"
        try:
            self._rotate(raw, record, now)
        except RefreshAccessTokenError as error:
            return "reauthorize" if _denied(error) else "retry"
        return "refreshed"

    def _attempt(self, previous: RefreshState, now: float) -> str:
        try:
            return self._check(previous, now)
        except (ValueError, OSError):
            return "retry"

    def check(self, notify: Callable[[str], bool], now: float | None = None) -> str:
        with os.fdopen(self._lock(), "r+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return "busy"
            revision: Final = self.path.lstat().st_mtime_ns
            saved: Final = self._last_check()
            previous: Final = saved if saved.revision == revision else RefreshState()
            state: Final = self._attempt(previous, time.time() if now is None else now)
            failures: Final = previous.failures + 1 if state == "retry" else 0
            warn: Final = failures >= 2 or (state == "on_demand" and previous.failures > 0)
            alert: Final = "reauthorize" if state == "reauthorize" else "retry" if warn else ""
            sent: Final = alert if alert and (previous.notified == alert or notify(alert)) else ""
            _replace(
                self.status_path,
                {
                    "state": state,
                    "revision": self.path.lstat().st_mtime_ns if state == "refreshed" else revision,
                    "failures": failures,
                    "notified": sent,
                },
            )
            return state

    def _last_check(self) -> RefreshState:
        try:
            return RefreshState.model_validate_json(read_private(self.status_path))
        except (FileNotFoundError, ValueError):
            return RefreshState()

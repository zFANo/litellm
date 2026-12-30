import base64
import json
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

from litellm.llms.chatgpt.common_utils import CHATGPT_OAUTH_TOKEN_URL, OPENAI_AUTH_CLAIM_KEY

pytest.importorskip("fcntl")
from litellm.llms.chatgpt.managed_auth import ManagedAuthenticator

NOW: Final = 1_700_000_000


def token(account: str, remaining: int) -> str:
    claims: Final = {"exp": NOW + remaining, OPENAI_AUTH_CLAIM_KEY: {"chatgpt_account_id": account}}
    payload: Final = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
    return f"fixture.{payload}.fixture"


def credential(tmp_path: Path, remaining: int) -> Path:
    path: Final = tmp_path / "auth.json"
    path.write_text(
        json.dumps(
            {
                "access_token": token("default", remaining),
                "account_id": "selected",
                "refresh_token": "initial",
            }
        )
    )
    path.chmod(0o600)
    return path


@pytest.mark.parametrize(("remaining", "expected"), [(86401, "waiting"), (600, "on_demand"), (0, "on_demand")])
def test_skip_outside_background_window(tmp_path: Path, remaining: int, expected: str) -> None:
    path: Final = credential(tmp_path, remaining)
    with respx.mock as upstream:
        assert ManagedAuthenticator(path).check(lambda _: False, NOW) == expected
        assert not upstream.calls


@pytest.mark.parametrize("remaining", [601, 86400])
def test_refresh_preserves_selected_workspace(tmp_path: Path, remaining: int) -> None:
    path: Final = credential(tmp_path, remaining)
    renewed: Final = token("default", 172800)
    with respx.mock as upstream:
        upstream.post(CHATGPT_OAUTH_TOKEN_URL).respond(
            200, json={"access_token": renewed, "id_token": renewed, "refresh_token": "rotated"}
        )
        assert ManagedAuthenticator(path).check(lambda _: False, NOW) == "refreshed"
        assert ManagedAuthenticator(path).check(lambda _: False, NOW) == "waiting"
        assert len(upstream.calls) == 1
    stored: Final = json.loads(path.read_text())
    assert (stored["account_id"], stored["refresh_token"], stored["access_token"]) == ("selected", "rotated", renewed)
    assert path.stat().st_mode & 0o777 == 0o600


def test_foreign_refresh_is_not_saved(tmp_path: Path) -> None:
    path: Final = credential(tmp_path, 3600)
    previous: Final = path.read_bytes()
    other: Final = token("different", 172800)
    with respx.mock as upstream:
        upstream.post(CHATGPT_OAUTH_TOKEN_URL).respond(200, json={"access_token": other, "id_token": other})
        assert ManagedAuthenticator(path).check(lambda _: False, NOW) == "retry"
    assert path.read_bytes() == previous


def test_concurrent_login_wins(tmp_path: Path) -> None:
    path: Final = credential(tmp_path, 3600)
    renewed: Final = token("default", 172800)

    def login(request: httpx.Request) -> httpx.Response:
        credential(tmp_path, 259200)
        return httpx.Response(200, json={"access_token": renewed, "id_token": renewed})

    with respx.mock as upstream:
        upstream.post(CHATGPT_OAUTH_TOKEN_URL).mock(side_effect=login)
        assert ManagedAuthenticator(path).check(lambda _: False, NOW) == "retry"
    assert json.loads(path.read_text())["access_token"] == token("default", 259200)


@pytest.mark.parametrize(("code", "reason", "calls"), [(401, "reauthorize", 1), (503, "retry", 3)])
def test_notification_survives_restart(tmp_path: Path, code: int, reason: str, calls: int) -> None:
    path: Final = credential(tmp_path, 3600)
    notices: Final[list[str]] = []

    def notify(state: str) -> bool:
        notices.append(state)
        return True

    with respx.mock as upstream:
        upstream.post(CHATGPT_OAUTH_TOKEN_URL).respond(code)
        for _ in range(3):
            assert ManagedAuthenticator(path).check(notify, NOW) == reason
        assert len(upstream.calls) == calls
    assert notices == [reason]


def test_unsafe_authorization_is_rejected(tmp_path: Path) -> None:
    path: Final = credential(tmp_path, 3600)
    alias: Final = tmp_path / "pointer"
    alias.symlink_to(path)
    with pytest.raises(OSError):
        ManagedAuthenticator(alias)
    path.chmod(0o644)
    with pytest.raises(PermissionError):
        ManagedAuthenticator(path)

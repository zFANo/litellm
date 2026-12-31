"""One-shot local supervisor. Hooks run only in the specified maintenance batch."""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import time
from pathlib import Path
from typing import Final

import httpx
from nacl.secret import SecretBox

from litellm.llms.chatgpt.managed_auth import read_private


def healthy(gateway: int, bridge: int, key: str) -> bool:
    try:
        with httpx.Client(timeout=2, trust_env=False) as client:
            response: Final = client.get(
                f"http://127.0.0.1:{gateway}/health/readiness", headers={"Authorization": "Bearer " + key}
            )
            if response.status_code != 200:
                return False
            body: Final = response.json()
            rejected: Final = client.get(
                f"http://127.0.0.1:{bridge}/v1/models", headers={"Origin": "https://invalid.invalid"}
            )
            return body.get("status") == "healthy" and body.get("db") == "connected" and rejected.status_code == 401
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def wait_ready(args: argparse.Namespace, key: str) -> bool:
    deadline: Final = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if healthy(args.gateway, args.bridge, key):
            return True
        time.sleep(0.5)
    return False


def hook(batch: Path, name: str) -> None:
    path: Final = batch / name
    info: Final = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Expected a private maintenance hook")
    subprocess.run(
        [path],
        cwd=batch,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=180,
        check=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
    )


def same_state(batch: Path, box: SecretBox) -> bool:
    before: Final = json.loads(box.decrypt((batch / "before/state.box").read_bytes()))
    after: Final = json.loads(box.decrypt((batch / "after/state.box").read_bytes()))
    fields: Final = ("database", "owner", "admin", "port", "private", "candidate", "files", "modes", "checks")
    return bool(
        before["candidate"]
        and before["checks"]
        and before["files"]
        and after["created"] > before["created"]
        and before.get("auth_mtimes") == after.get("auth_mtimes")
        and all(before[name] == after[name] for name in fields)
    )


def main() -> None:
    os.umask(0o077)
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--gateway", type=int, required=True)
    parser.add_argument("--bridge", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--master-key-file", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    args: Final = parser.parse_args()
    batch: Final = args.batch.resolve(strict=True)
    if batch.stat().st_uid != os.getuid() or batch.stat().st_mode & 0o077 or (batch / "after").exists():
        raise SystemExit("Expected a fresh private batch")
    if args.gateway == args.bridge or not all(0 < p < 65536 for p in (args.gateway, args.bridge)) or args.timeout < 1:
        parser.error("Invalid local ports or timeout")
    key: Final = read_private(args.master_key_file).strip()
    box: Final = SecretBox(bytes.fromhex(read_private(args.key_file).strip()))
    with (batch / "journal").open("x") as journal:

        def record(stage: str) -> None:
            journal.write(f"{time.time():.3f} {stage}\n")
            journal.flush()
            os.fsync(journal.fileno())

        record("watching")
        if wait_ready(args, key):
            record("candidate-ready")
            return
        record("isolating")
        try:
            hook(batch, "isolate")
            record("isolated")
            hook(batch, "snapshot")
            if not same_state(batch, box):
                record("hold-state-changed")
                raise SystemExit(2)
            record("restoring")
            hook(batch, "resume-legacy")
            if wait_ready(args, key):
                record("legacy-ready")
                return
            record("legacy-unhealthy")
        except Exception as exc:
            record("hold-" + type(exc).__name__)
        raise SystemExit(2)


if __name__ == "__main__":
    main()

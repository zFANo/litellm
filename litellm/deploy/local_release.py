"""Assemble and verify the on-host, offline local gateway release."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Final
from zipfile import ZipFile

SCRIPTS: Final = (
    "local_gateway.py",
    "local_gateway.yaml",
    "desktop_bridge.py",
    "messages_settings.json",
    "local_handoff.py",
    "local_watch.py",
    "local_release.py",
)
MODULES: Final = ("litellm", "litellm_proxy_extras", "litellm_enterprise")
CODE: Final = (
    "litellm/proxy/utils.py",
    "litellm/proxy/spend_tracking/spend_tracking_utils.py",
    "litellm/proxy/common_utils/api_credit.py",
    "litellm/proxy/common_utils/desktop_sessions.py",
    "litellm/proxy/common_utils/codex_model_catalog.py",
    "litellm/proxy/common_utils/local_catalog.py",
    "litellm/proxy/common_utils/local_subscriptions.py",
    "litellm/proxy/common_utils/subscription_fallback.py",
    "litellm/proxy/common_utils/subscription_usage.py",
    "litellm/proxy/common_utils/subscription_routes.py",
    "litellm/proxy/common_utils/provider_cache.py",
    "litellm/proxy/common_utils/usage_cost.py",
    "litellm/llms/anthropic/messages/safeguards.py",
    "litellm/llms/chatgpt/authenticator.py",
    "litellm/llms/chatgpt/managed_auth.py",
    "litellm/llms/chatgpt/responses/continuation.py",
    "litellm/llms/custom_httpx/llm_http_handler.py",
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contents(directory: Path) -> dict[str, str]:
    return {
        str(file.relative_to(directory)): digest(file)
        for file in sorted(directory.rglob("*"))
        if file.is_file() and file != directory / "manifest.json"
    }


def runtime(tools: Path) -> dict[str, str]:
    site: Final = Path(sysconfig.get_path("purelib"))
    if not sys.flags.isolated or sys.version_info[:3] != (3, 12, 11) or sys.prefix == sys.base_prefix:
        raise ValueError("Expected isolated Python 3.12.11")
    for name in (*MODULES, "prisma"):
        spec: Final = importlib.util.find_spec(name)
        if (
            not spec
            or not spec.submodule_search_locations
            or tuple(spec.submodule_search_locations) != (str(site / name),)
        ):
            raise ValueError(f"Unexpected module origin: {name}")
    engines: Final = tools / "cache/prisma/node_modules/@prisma/engines"
    files: Final = (
        Path(sys.executable),
        tools / "tools/node/bin/node",
        site / "prisma/client.py",
        site / "litellm/rust_bridge/_rust.abi3.so",
        engines / "schema-engine-darwin-arm64",
        engines / "query-engine-darwin-arm64",
        tools / "cache/prisma/node_modules/prisma/build/index.js",
    )
    return {str(file): digest(file) for file in files}


def verify_wheels(bundle: Path) -> None:
    site: Final = Path(sysconfig.get_path("purelib"))
    wheels: Final = list((bundle / "wheels").glob("*.whl"))
    if len(wheels) != 4 or {file.name.split("-")[0] for file in wheels} != {*MODULES, "litellm_proxy"}:
        raise ValueError("Incomplete wheel set")
    for file in wheels:
        with ZipFile(file) as archive:
            for name in archive.namelist():
                if not name.endswith("/") and ".dist-info/" not in name:
                    target: Final = (
                        Path(sys.prefix) / "bin/litellm-gateway"
                        if name.endswith(".data/scripts/litellm-gateway")
                        else site / name
                    )
                    if not target.is_file() or target.read_bytes() != archive.read(name):
                        raise ValueError(f"Wheel differs from installation: {name}")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def build(args: argparse.Namespace) -> None:
    bundle: Final = args.bundle
    repo: Final = Path(git("rev-parse", "--show-toplevel"))
    if git("status", "--porcelain") or repo != Path.cwd():
        raise ValueError("Build from a clean repository root")
    commit: Final = git("rev-parse", "HEAD")
    subprocess.run(["git", "verify-commit", commit], check=True)
    bundle.mkdir(mode=0o700)
    (bundle / "wheels").mkdir()
    for name in SCRIPTS:
        shutil.copyfile(repo / "litellm/deploy" / name, bundle / name)
    for name in ("uv.lock", "pyproject.toml"):
        shutil.copyfile(repo / name, bundle / name)
    with ZipFile(args.wheel) as archive:
        if any(archive.read(name) != (repo / name).read_bytes() for name in CODE):
            raise ValueError("Gateway wheel differs from Git")
    for file in (args.wheel, *args.tools.glob("wheels/litellm_*.whl")):
        shutil.copyfile(file, bundle / "wheels" / file.name)
    verify_wheels(bundle)
    manifest: Final = {
        "commit": commit,
        "files": contents(bundle),
        "tools": str(args.tools.resolve()),
        "runtime": runtime(args.tools.resolve()),
    }
    path: Final = bundle / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(digest(path) + "\n")


def verify(args: argparse.Namespace) -> None:
    path: Final = args.bundle / "manifest.json"
    if digest(path) != args.sha256:
        raise ValueError("Manifest mismatch")
    manifest: Final = json.loads(path.read_text())
    if contents(args.bundle) != manifest["files"] or runtime(Path(manifest["tools"])) != manifest["runtime"]:
        raise ValueError("Release mismatch")
    verify_wheels(args.bundle)
    sys.stdout.write(manifest["commit"] + "\n")


def main() -> None:
    os.umask(0o077)
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    actions: Final = parser.add_subparsers(required=True)
    create: Final = actions.add_parser("build")
    create.add_argument("--wheel", type=Path, required=True)
    create.add_argument("--tools", type=Path, required=True)
    create.set_defaults(action=build)
    check: Final = actions.add_parser("verify")
    check.add_argument("--sha256", required=True)
    check.set_defaults(action=verify)
    args: Final = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()

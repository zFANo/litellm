import argparse
import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Final
from urllib.parse import quote

import psycopg
from fastapi import FastAPI

HOST: Final = "127.0.0.1"
CONFIG: Final = Path(__file__).with_suffix(".yaml")
REFRESH_INTERVAL: Final = 8 * 3600


def port(value: str) -> int:
    number: Final = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("Expected a TCP port")
    return number


def arguments() -> argparse.Namespace:
    parser: Final = argparse.ArgumentParser()
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--master-key-file", required=True, type=Path)
    parser.add_argument("--pg-bin", required=True, type=Path)
    parser.add_argument("--pg-data", required=True, type=Path)
    parser.add_argument("--pg-port", required=True, type=port)
    parser.add_argument("--database", default="litellm")
    parser.add_argument("--user", default="litellm")
    parser.add_argument("--port", required=True, type=port)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--usage-ledger", action="store_true")
    parser.add_argument("--migrate-only", action="store_true")
    parser.add_argument("--catalog-sources", type=Path)
    parser.add_argument("--desktop-default")
    reserve: Final = parser.add_mutually_exclusive_group()
    reserve.add_argument("--mock-reserve-port", type=port)
    reserve.add_argument("--enable-reserve-api", action="store_true")
    args: Final = parser.parse_args()
    if bool(args.catalog_sources) != bool(args.desktop_default):
        parser.error("--catalog-sources and --desktop-default must be specified together")
    if args.mock_reserve_port and (not args.catalog_sources or args.mock_reserve_port in (args.port, args.pg_port)):
        parser.error("Reserve simulation requires a catalog and a separate loopback port")
    if args.enable_reserve_api and (not args.catalog_sources or args.migrate_only):
        parser.error("Reserve API requires a running gateway with a validated catalog")
    return args


def secret(path: Path) -> str:
    from litellm.llms.chatgpt.managed_auth import read_private

    value: Final = read_private(path).removesuffix("\n")
    if not value.strip() or any(c in value for c in "\r\n\0"):
        raise ValueError("Malformed local credential")
    return value


def environment(private: Path, master_file: Path) -> None:
    master: Final = secret(master_file)
    password: Final = secret(private / "admin-ui-password")
    salt: Final = os.environ.get("LITELLM_SALT_KEY", master)
    if not salt.strip() or password in (master, salt):
        raise ValueError("Invalid salt or shared administrator password")
    os.environ.update(LITELLM_MASTER_KEY=master, LITELLM_SALT_KEY=salt, UI_USERNAME="admin", UI_PASSWORD=password)


def ensure_database(args: argparse.Namespace) -> None:
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_if_encrypted_with

    data: Final = args.pg_data.resolve(strict=True)
    password: Final = secret(args.private / "postgres-app-password")
    control: Final = (args.pg_bin / "pg_ctl", "-D", data)
    status: Final = subprocess.run((*control, "status"), stdout=subprocess.DEVNULL, check=False)
    if status.returncode == 3:
        options: Final = f"-h {HOST} -p {args.pg_port} -c unix_socket_directories='' -c log_statement=none"
        subprocess.run((*control, "-l", data / "server.log", "-o", options, "-w", "start"), check=True)
    else:
        status.check_returncode()
    pid: Final = (data / "postmaster.pid").read_text().splitlines()
    if Path(pid[1]).resolve() != data or int(pid[3]) != args.pg_port or pid[5] != HOST:
        raise ValueError("Unexpected PostgreSQL listener")
    user: Final = quote(args.user, safe="")
    db: Final = quote(args.database, safe="")
    url: Final = f"postgresql://{user}:{quote(password, safe='')}@{HOST}:{args.pg_port}/{db}?sslmode=disable"
    with psycopg.connect(url, connect_timeout=5) as connection:
        identity: Final = connection.execute(
            "SELECT current_database(),current_user,host(inet_server_addr()),inet_server_port(),pg_is_in_recovery()"
        ).fetchone()
        if identity != (args.database, args.user, HOST, args.pg_port, False):
            raise ValueError("Unexpected database identity or standby")
        table: Final = connection.execute("""SELECT to_regclass('"LiteLLM_CredentialsTable"')""").fetchone()
        if table and table[0]:
            rows: Final = connection.execute(
                """SELECT credential_values ->> 'api_key' FROM "LiteLLM_CredentialsTable"
                   WHERE lower(credential_info ->> 'custom_llm_provider') = 'openai'
                   AND credential_values ->> 'api_key' IS NOT NULL"""
            )
            for (ciphertext,) in rows:
                if not decrypt_if_encrypted_with(ciphertext, os.environ["LITELLM_SALT_KEY"]):
                    raise ValueError("Stored API credential cannot be decrypted")
        if (
            not args.mock_reserve_port
            and not args.enable_reserve_api
            and not args.migrate_only
            and connection.execute("""SELECT to_regclass('"LiteLLM_ProxyModelTable"')""").fetchone()[0]
        ):
            active: Final = connection.execute(
                """SELECT 1 FROM "LiteLLM_ProxyModelTable"
                   WHERE model_id LIKE 'local-codex-auto-native-%-reserve-api-%' AND blocked IS NOT TRUE LIMIT 1"""
            ).fetchone()
            if active:
                raise ValueError("Disable reserve deployments before enabling catalog sync")
    os.environ["DATABASE_URL"] = url
    sys.stderr.write("Local database ready and credentials checked\n")


def notify(plan: int, reason: str) -> bool:
    message: Final = (
        f"Pro {plan} subscription needs authorization"
        if reason == "reauthorize"
        else (f"Pro {plan} subscription refresh failed repeatedly")
    )
    try:
        result: Final = subprocess.run(
            ["/usr/bin/osascript", "-e", f'display notification "{message}" with title "LiteLLM"'],
            timeout=12,
            check=False,
            capture_output=True,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def subscriptions(private: Path, refresh: bool) -> None:
    from litellm.llms.chatgpt.authenticator import register_file_authenticator
    from litellm.llms.chatgpt.managed_auth import ManagedAuthenticator
    from litellm.proxy.common_utils.subscription_routes import PLANS, auth_file

    accounts: Final = tuple((plan, ManagedAuthenticator(private / auth_file(plan))) for plan in reversed(PLANS))
    if len({auth.account for _, auth in accounts}) != len(accounts):
        raise ValueError("Duplicate subscription account")
    for _, auth in accounts:
        register_file_authenticator(auth)
    if not refresh:
        return
    from litellm.proxy.proxy_server import app

    async def schedule(plan: int, auth: ManagedAuthenticator) -> None:
        while True:
            try:
                state: Final = await asyncio.to_thread(auth.check, partial(notify, plan))
                sys.stderr.write(f"Pro {plan} refresh check {state}\n")
            except OSError:
                sys.stderr.write(f"Pro {plan} refresh check failed\n")
            await asyncio.sleep(REFRESH_INTERVAL)

    original: Final = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[object]:
        async with original(application) as state:
            tasks: Final = tuple(asyncio.create_task(schedule(plan, auth)) for plan, auth in accounts)
            try:
                yield state
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    app.router.lifespan_context = lifespan


def main() -> None:
    os.umask(0o077)
    args: Final = arguments()
    os.environ.update(PYTHON_DOTENV_DISABLED="1", LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_TELEMETRY="False")
    for name in ("OPENAI_API_KEY", "OPENAI_API_KEY_SECOND", "DATABASE_URL", "DIRECT_URL"):
        os.environ.pop(name, None)
    if not args.migrate_only and not args.catalog_sources:
        from litellm.proxy.common_utils.subscription_usage import SETTINGS

        limits: Final = args.private / SETTINGS
        if limits.exists() or limits.is_symlink():
            raise SystemExit("Saved subscription limits require --catalog-sources and --desktop-default")
    try:
        environment(args.private, args.master_key_file)
        ensure_database(args)
        if not args.migrate_only:
            subscriptions(args.private, args.refresh)
            if args.catalog_sources:
                from litellm.proxy.common_utils.local_catalog import register_catalog
                from litellm.proxy.proxy_server import app

                os.environ["LITELLM_LOCAL_CATALOG_ORDER"] = "1"
                register_catalog(
                    app,
                    args.catalog_sources,
                    args.private,
                    args.desktop_default,
                    args.port,
                    args.mock_reserve_port,
                    enable_reserve_api=args.enable_reserve_api,
                )
            if args.usage_ledger:
                from litellm.proxy.common_utils.usage_cost import mount
                from litellm.proxy.proxy_server import app

                mount(app, os.environ["DATABASE_URL"])
    except (ValueError, OSError, psycopg.Error, subprocess.CalledProcessError):
        raise SystemExit("Local gateway preflight failed. Check database and private credentials.") from None
    from litellm.proxy.proxy_cli import run_server

    flags: Final = ["--skip_server_startup"] if args.migrate_only else []
    run_server(args=["--config", str(CONFIG), "--host", HOST, "--port", str(args.port), "--num_workers", "1", *flags])


if __name__ == "__main__":
    main()

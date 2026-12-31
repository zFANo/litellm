"""Offline, single-writer handoff for a frozen local gateway on PostgreSQL 17."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import psycopg
from nacl.secret import SecretBox
from psycopg import sql
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from litellm.llms.chatgpt.managed_auth import ManagedAuthenticator, read_private
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.common_utils.local_catalog import sources, validate_local_catalog
from litellm.proxy.common_utils.local_pricing import PRICE_FILE, PriceTable
from litellm.proxy.common_utils.local_subscriptions import registrations
from litellm.proxy.common_utils.subscription_routes import DISABLED_BASE, PLANS, auth_file
from litellm.proxy.common_utils.subscription_usage import SETTINGS, Settings

HOST: Final = "127.0.0.1"
SERVICE: Final = "pro-subscriptions-postgres"
AUTH: Final = tuple(str(auth_file(plan)) for plan in PLANS)
PASSWORDS: Final = ("postgres-admin-password", "postgres-app-password", "admin-ui-password")
CONFIGS: Final = (
    "Library/LaunchAgents/com.zfano.litellm.plist",
    "Library/LaunchAgents/com.zfano.codex-bridge.plist",
    ".codex/config.toml",
    ".claude/settings.json",
)


class Archive(BaseModel, frozen=True):
    created: str
    database: str
    owner: str
    admin: str
    port: int
    private: Path
    candidate: bool
    digest: str
    files: dict[str, str]
    modes: dict[str, int]
    auth_mtimes: dict[str, int] | None = None
    checks: dict[str, str]
    locale: str
    ctype: str


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def write(path: Path, content: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def collect(root: Path, home: Path, candidate: bool) -> tuple[dict[str, str], dict[str, int]]:
    service: Final = root / SERVICE
    private: Final = service / "private"
    paths: Final = {
        ".gateway-token": root / ".gateway-token",
        "desktop-key": private / ("desktop-key" if candidate else "codex-gateway.key"),
        "messages-key": private / "messages-key" if candidate else root / "claude-code-gpt/private/gateway.key",
        "model-sync-sources.json": service / "model-sync-sources.json",
        "gateway.yaml": service / "gateway.yaml",
        "state.json": root / "subscription-refresh/state.json",
        **{name: private / name for name in (*AUTH, *PASSWORDS)},
        **{name: home / name for name in CONFIGS},
    }
    pricing: Final = private / PRICE_FILE
    if pricing.exists() or pricing.is_symlink():
        PriceTable.model_validate_json(read_private(pricing))
        paths[PRICE_FILE] = pricing
    limits: Final = private / SETTINGS
    if limits.exists() or limits.is_symlink():
        Settings.model_validate_json(read_private(limits))
        paths[SETTINGS] = limits
    for identifier in registrations(private):
        folder: Final = Path("subscriptions") / identifier
        for filename in ("registration.json", "auth.json"):
            relative: Final = folder / filename
            paths[str(relative)] = private / relative
    for name in tuple(paths):
        if Path(name).name == "auth.json":
            status: Final = paths[name].with_suffix(".refresh.json")
            if status.exists() or status.is_symlink():
                paths[str(status.relative_to(private))] = status
    files: Final[dict[str, str]] = {}
    modes: Final[dict[str, int]] = {}
    for name, path in paths.items():
        info: Final = path.lstat()
        require(
            path.resolve() == path.absolute() and stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid(),
            "Unsafe snapshot input",
        )
        modes[name] = stat.S_IMODE(info.st_mode)
        if (
            name.startswith("subscriptions/")
            or name.endswith("/auth.refresh.json")
            or name
            in (
                *AUTH,
                *PASSWORDS,
                ".gateway-token",
                "desktop-key",
                "messages-key",
                PRICE_FILE,
                SETTINGS,
            )
        ):
            require(not modes[name] & 0o077 and bool(read_private(path).strip()), "Invalid private input")
        files[name] = base64.b64encode(path.read_bytes()).decode()
    return files, modes


def auth_mtimes(private: Path, files: dict[str, str]) -> dict[str, int]:
    # ManagedAuthenticator ties refresh state to the credential file's exact revision.
    return {name: (private / name).lstat().st_mtime_ns for name in files if name.endswith("/auth.json")}


def database_checks(db: psycopg.Connection) -> dict[str, str]:
    db.execute("SET LOCAL TIME ZONE 'UTC'")
    result: Final[dict[str, str]] = {}
    for name, query in (
        (
            "database",
            """SELECT datname,pg_get_userbyid(datdba),encoding,datcollate,datctype,datacl,
            current_setting('server_version_num') FROM pg_database WHERE datname=current_database()""",
        ),
        (
            "roles",
            """SELECT rolname,rolsuper,rolinherit,rolcreaterole,rolcreatedb,rolcanlogin,rolreplication,
             rolbypassrls,rolconnlimit,rolvaliduntil,rolconfig FROM pg_roles WHERE rolname !~ '^pg_' ORDER BY 1""",
        ),
        (
            "members",
            """SELECT member::regrole::text,roleid::regrole::text,admin_option,inherit_option,set_option
            FROM pg_auth_members ORDER BY 1,2""",
        ),
        (
            "objects",
            """SELECT nspname,relname,relkind,pg_get_userbyid(relowner),relacl,relrowsecurity
            FROM pg_class JOIN pg_namespace ON relnamespace=pg_namespace.oid
            WHERE nspname IN ('public','gateway_cost') ORDER BY 1,2""",
        ),
        (
            "schemas",
            """SELECT nspname,pg_get_userbyid(nspowner),nspacl FROM pg_namespace
            WHERE nspname IN ('public','gateway_cost') ORDER BY 1""",
        ),
        (
            "indices",
            """SELECT indexrelid::regclass::text,indisvalid,indisready,pg_get_indexdef(indexrelid)
            FROM pg_index JOIN pg_class ON indrelid=pg_class.oid
            WHERE relnamespace::regnamespace::text IN ('public','gateway_cost') ORDER BY 1""",
        ),
        (
            "constraints",
            """SELECT conrelid::regclass::text,conname,pg_get_constraintdef(oid),convalidated
            FROM pg_constraint WHERE connamespace::regnamespace::text IN ('public','gateway_cost') ORDER BY 1,2""",
        ),
        (
            "columns",
            """SELECT table_schema,table_name,column_name,udt_name,is_nullable,column_default,
            character_maximum_length,numeric_precision,numeric_scale,is_identity,identity_generation,collation_name
            FROM information_schema.columns WHERE table_schema IN ('public','gateway_cost') ORDER BY 1,2,ordinal_position""",
        ),
    ):
        values = db.execute(query).fetchall()
        if name == "constraints":
            # PG17 re-parses this literal array with per-element casts after a logical restore.
            original: Final = "CHECK (((status)::text = ANY ((ARRAY['open'::character varying, 'resolved'::character varying, 'dismissed'::character varying])::text[])))"
            restored: Final = "CHECK (((status)::text = ANY (ARRAY[('open'::character varying)::text, ('resolved'::character varying)::text, ('dismissed'::character varying)::text])))"
            values = [
                (
                    table,
                    constraint,
                    original if constraint == "LiteLLM_Alert_status_check" and definition == restored else definition,
                    valid,
                )
                for table, constraint, definition, valid in values
            ]
        result[name] = hashlib.sha256(repr(values).encode()).hexdigest()
    rows: Final = db.execute("""SELECT nspname,relname,relkind FROM pg_class JOIN pg_namespace ON relnamespace=pg_namespace.oid
        WHERE nspname IN ('public','gateway_cost') AND relkind IN ('r','S') ORDER BY 1,2""").fetchall()
    for schema, name, kind in rows:
        table: Final = sql.Identifier(schema, name)
        digest: Final = hashlib.sha256()
        query: Final = sql.SQL(
            "COPY (SELECT last_value,is_called FROM {}) TO STDOUT"
            if kind == "S"
            else 'COPY (SELECT row_to_json(t)::text COLLATE "C" AS body FROM {} t ORDER BY 1) TO STDOUT'
        ).format(table)
        with db.cursor().copy(query) as stream:
            for block in stream:
                digest.update(block)
        result[f"{kind}:{schema}.{name}"] = digest.hexdigest()
    return result


def connect(port: int, database: str, user: str, password: str) -> psycopg.Connection:
    return psycopg.connect(
        host=HOST,
        port=port,
        dbname=database,
        user=user,
        password=password,
        sslmode="disable",
        connect_timeout=5,
        options="-c lock_timeout=5000",
    )


def pg_tool(binary: Path, port: int, database: str, user: str, password: str, *args: str, data: bytes = b"") -> bytes:
    return subprocess.run(
        [binary, "-h", HOST, "-p", str(port), "-U", user, "-d", database, "-w", *args],
        input=data,
        capture_output=True,
        check=True,
        env={"PGPASSWORD": password, "LC_ALL": "C"},
    ).stdout


def snapshot(args: argparse.Namespace, box: SecretBox) -> None:
    root: Final = args.root.resolve(strict=True)
    private: Final = root / SERVICE / "private"
    files, modes = collect(root, args.config_home, args.candidate)
    revisions: Final = auth_mtimes(private, files)
    password: Final = read_private(private / "postgres-app-password").strip()
    with connect(args.port, args.database, args.owner, password) as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        row: Final = db.execute("""SELECT datcollate,datctype,pg_export_snapshot(),pg_get_userbyid(datdba),
            host(inet_server_addr()),inet_server_port(),pg_is_in_recovery(),current_setting('server_version_num')::int
            FROM pg_database WHERE datname=current_database()""").fetchone()
        require(
            bool(row and row[3:7] == (args.owner, HOST, args.port, False) and 170000 <= row[7] < 180000), "Wrong source"
        )
        checks: Final = database_checks(db)
        dump: Final = pg_tool(
            args.pg_bin / "pg_dump",
            args.port,
            args.database,
            args.owner,
            password,
            "-Fc",
            "--snapshot",
            row[2],
            "--lock-wait-timeout=5000",
        )
    subprocess.run([args.pg_bin / "pg_restore", "--list"], input=dump, capture_output=True, check=True)
    with connect(args.port, args.database, args.owner, password) as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        require(checks == database_checks(db), "Source changed during snapshot")
    require((files, modes) == collect(root, args.config_home, args.candidate), "Private files changed")
    require(revisions == auth_mtimes(private, files), "Authorization revision changed")
    archive: Final = Archive(
        created=datetime.now(timezone.utc).isoformat(),
        database=args.database,
        owner=args.owner,
        admin=args.admin,
        port=args.port,
        private=private,
        candidate=args.candidate,
        digest=hashlib.sha256(dump).hexdigest(),
        files=files,
        modes=modes,
        auth_mtimes=revisions,
        checks=checks,
        locale=row[0],
        ctype=row[1],
    )
    args.archive.mkdir(mode=0o700)
    write(args.archive / "database.box", box.encrypt(dump))
    write(args.archive / "state.box", box.encrypt(archive.model_dump_json().encode()))
    sys.stdout.write(
        json.dumps({"created": archive.created, "objects": len(checks), "files": len(files), "bytes": len(dump)}) + "\n"
    )


def rebind(
    db: psycopg.Connection, archive: Archive, service: Path, default: str, *, block_reserves: bool = True
) -> int:
    private: Final = service / "private"
    source: Final = service / "model-sync-sources.json"
    before: Final = sources(source, archive.private)
    target: Final = sources(source.with_suffix(".next"), private)
    db.execute('LOCK TABLE "LiteLLM_ProxyModelTable" IN ACCESS EXCLUSIVE MODE')
    routes: Final = validate_local_catalog(
        db,
        before,
        private,
        default,
        legacy=not archive.candidate,
        bound_private=archive.private,
        allow_blocked_reserves=True,
    )
    blocked = 0
    for identifier, route in routes.items():
        if "chatgpt_auth_file" in route.params:
            value: Final = str(private / Path(str(route.params["chatgpt_auth_file"])).relative_to(archive.private))
            db.execute(
                """UPDATE "LiteLLM_ProxyModelTable" SET litellm_params=litellm_params || %s WHERE model_id=%s""",
                (Jsonb({"chatgpt_auth_file": encrypt_value_helper(value)}), identifier),
            )
            continue
        if "litellm_credential_name" not in route.params or route.alias.endswith("-api"):
            continue
        override: Final = {} if archive.candidate else {"api_base": encrypt_value_helper(DISABLED_BASE)}
        db.execute(
            """UPDATE "LiteLLM_ProxyModelTable" SET blocked=%s,
                    litellm_params=(litellm_params - 'api_base') || %s WHERE model_id=%s""",
            (block_reserves, Jsonb(override), identifier),
        )
        if block_reserves:
            blocked += 1
    validate_local_catalog(db, target, private, default, legacy=archive.candidate, allow_blocked_reserves=bool(blocked))
    return blocked


def materialize(archive: Archive, root: Path) -> Path:
    service: Final = root / SERVICE
    private: Final = service / "private"
    for name, encoded in archive.files.items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Unsafe path")
        if name in CONFIGS:
            path = root / "saved-config" / name
        elif name == ".gateway-token":
            path = root / name
        elif name == "state.json":
            path = root / "subscription-refresh" / name
        elif name in ("gateway.yaml", "model-sync-sources.json"):
            path = service / name
        else:
            path = private / name
        write(path, base64.b64decode(encoded, validate=True))
        if archive.auth_mtimes and name in archive.auth_mtimes:
            revision: Final = archive.auth_mtimes[name]
            os.utime(path, ns=(revision, revision))
            require(path.stat().st_mtime_ns == revision, "Authorization revision mismatch")
    if archive.candidate:
        write(private / "codex-gateway.key", (private / "desktop-key").read_bytes())
        write(root / "claude-code-gpt/private/gateway.key", (private / "messages-key").read_bytes())
    master: Final = read_private(root / ".gateway-token").strip()
    os.environ.update(LITELLM_MASTER_KEY=master, LITELLM_SALT_KEY=os.environ.get("LITELLM_SALT_KEY", master))
    require(len({ManagedAuthenticator(private / name).account for name in AUTH}) == 2, "Duplicate subscriptions")
    source: Final = service / "model-sync-sources.json"
    rows: Final = json.loads(source.read_text())
    sources(source, archive.private)
    for item in rows:
        params: Final = item["litellm_params"]
        if "chatgpt_auth_file" in params:
            params["chatgpt_auth_file"] = str(private / Path(params["chatgpt_auth_file"]).relative_to(archive.private))
    write(source.with_suffix(".next"), json.dumps(rows, ensure_ascii=False, indent=2).encode())
    return service


def restore(args: argparse.Namespace, box: SecretBox) -> None:
    archive: Final = Archive.model_validate_json(box.decrypt((args.archive / "state.box").read_bytes()))
    dump: Final = box.decrypt((args.archive / "database.box").read_bytes())
    require(hashlib.sha256(dump).hexdigest() == archive.digest, "Archive mismatch")
    require(args.port not in (archive.port, 4000, 44071, 55432) and 1024 <= args.port <= 65535, "Unsafe target port")
    root: Final = args.target.resolve()
    root.mkdir(mode=0o700)
    service: Final = materialize(archive, root)
    data: Final = service / "postgres-data"
    admin: Final = read_private(service / "private/postgres-admin-password").strip()
    password: Final = read_private(service / "private/postgres-app-password").strip()
    subprocess.run(
        [
            args.pg_bin / "initdb",
            "-D",
            data,
            "-U",
            archive.admin,
            "-A",
            "scram-sha-256",
            "--pwfile=/dev/stdin",
            "--locale",
            archive.locale,
            "--lc-ctype",
            archive.ctype,
            "-E",
            "UTF8",
        ],
        input=(admin + "\n").encode(),
        capture_output=True,
        check=True,
    )
    ctl: Final = (args.pg_bin / "pg_ctl", "-D", data, "-w")
    options: Final = f"-h {HOST} -p {args.port} -c unix_socket_directories='' -c log_min_error_statement=panic"
    subprocess.run([*ctl, "-l", data / "server.log", "-o", options, "start"], capture_output=True, check=True)
    try:
        with connect(args.port, "postgres", archive.admin, admin) as db:
            db.autocommit = True
            identity: Final = db.execute("""SELECT current_setting('data_directory'),host(inet_server_addr()),
                  inet_server_port(),pg_is_in_recovery()""").fetchone()
            require(identity == (str(data), HOST, args.port, False), "Wrong target cluster")
            owner: Final = sql.Identifier(archive.owner)
            db.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(owner, sql.Literal(password)))
            db.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} TEMPLATE template0").format(
                    sql.Identifier(archive.database), owner
                )
            )
        pg_tool(
            args.pg_bin / "pg_restore",
            args.port,
            archive.database,
            archive.admin,
            admin,
            "--exit-on-error",
            "--single-transaction",
            data=dump,
        )
        with connect(args.port, archive.database, archive.owner, password) as db:
            restored: Final = database_checks(db)
            if restored != archive.checks:
                differences: Final = {
                    name.split(":")[0]
                    for name in restored.keys() | archive.checks.keys()
                    if restored.get(name) != archive.checks.get(name)
                }
                raise ValueError("Mismatch in " + ",".join(sorted(differences)))
            blocked = rebind(db, archive, service, args.desktop_default, block_reserves=not args.enable_reserve_api)
        source: Final = service / "model-sync-sources.json"
        source.rename(service / "model-sync-sources.original.json")
        source.with_suffix(".next").rename(source)
    finally:
        subprocess.run([*ctl, "-m", "fast", "stop"], check=True, capture_output=True)
    record: Final = {
        "source": archive.created,
        "verified": len(restored),
        "port": args.port,
        "target": "legacy" if archive.candidate else "candidate",
        "blocked_reserves": blocked,
    }
    write(root / "verified.json", json.dumps(record).encode())
    sys.stdout.write(json.dumps(record) + "\n")


def main() -> None:
    os.umask(0o077)
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pg-bin", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    actions: Final = parser.add_subparsers(required=True)
    backup: Final = actions.add_parser("snapshot")
    backup.add_argument("--root", type=Path, required=True)
    backup.add_argument("--config-home", type=Path, required=True)
    backup.add_argument("--owner", default="litellm")
    backup.add_argument("--admin", required=True)
    backup.add_argument("--database", default="litellm")
    backup.add_argument("--candidate", action="store_true")
    backup.set_defaults(action=snapshot)
    recover: Final = actions.add_parser("restore")
    recover.add_argument("--target", type=Path, required=True)
    recover.add_argument("--desktop-default", required=True)
    recover.add_argument(
        "--enable-reserve-api", action="store_true", help="Restore unblocked reserve routes in the target layout"
    )
    recover.set_defaults(action=restore)
    args: Final = parser.parse_args()
    try:
        require(not args.key_file.resolve().is_relative_to(args.archive.resolve()), "External recovery key required")
        box: Final = SecretBox(bytes.fromhex(read_private(args.key_file).strip()))
        args.action(args, box)
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("Mismatch in "):
            raise SystemExit(str(exc)) from None
        raise SystemExit(f"Offline handoff stopped ({type(exc).__name__}). Keep the target isolated.") from None


if __name__ == "__main__":
    main()

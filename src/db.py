"""
PostgreSQL Database Connection & Operations Module.
Manages:
1. Environment-driven PostgreSQL credentials via DATABASE_URL (Neon/Supabase/Render)
   or individual POSTGRES_* variables (local/Docker/GitHub Actions)
2. psycopg 3 and SQLAlchemy connection pools with sslmode=require support
3. Schema initialization from sql/01_schema_and_load.sql
4. Idempotent DataFrame loading and safe SQL feature query execution
"""

import os
from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import pandas as pd
import yaml
from dotenv import load_dotenv

load_dotenv()

try:
    import psycopg
    PSYCOPG_AVAILABLE = True
except ImportError:
    PSYCOPG_AVAILABLE = False

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import Engine
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration if present."""
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


def _is_local_host(host: str) -> bool:
    return host.lower() in {"localhost", "127.0.0.1", "::1", "db", "postgres"}


def get_db_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Resolve PostgreSQL credentials from DATABASE_URL first, then POSTGRES_* env vars,
    then non-sensitive config.yaml defaults.
    """
    cfg = load_config(config_path)
    db_cfg = cfg.get("database", {})
    timeout = int(db_cfg.get("connection_timeout_seconds", 5))

    database_url = os.getenv(db_cfg.get("url_env", "DATABASE_URL"), "").strip()
    if database_url:
        normalized_url = database_url.replace("postgres://", "postgresql://", 1)
        normalized_url = normalized_url.replace("postgresql+psycopg://", "postgresql://", 1)
        parsed = urlparse(normalized_url)
        query_params = parse_qs(parsed.query)

        host = parsed.hostname or db_cfg.get("default_host", "localhost")
        port = parsed.port or int(db_cfg.get("default_port", 5432))
        database = parsed.path.lstrip("/") or db_cfg.get("default_db", "churn_db")
        user = unquote(parsed.username) if parsed.username else db_cfg.get("default_user", "postgres")
        password = unquote(parsed.password) if parsed.password else ""
        default_ssl = "prefer" if _is_local_host(host) else "require"
        sslmode = query_params.get("sslmode", [os.getenv("POSTGRES_SSLMODE", default_ssl)])[0]

        return {
            "host": host,
            "port": int(port),
            "database": database,
            "user": user,
            "password": password,
            "sslmode": sslmode,
            "timeout": timeout,
            "raw_url": normalized_url,
        }

    host = os.getenv(db_cfg.get("host_env", "POSTGRES_HOST"), db_cfg.get("default_host", "localhost"))
    port = int(os.getenv(db_cfg.get("port_env", "POSTGRES_PORT"), db_cfg.get("default_port", 5432)))
    database = os.getenv(db_cfg.get("db_env", "POSTGRES_DB"), db_cfg.get("default_db", "churn_db"))
    user = os.getenv(db_cfg.get("user_env", "POSTGRES_USER"), db_cfg.get("default_user", "postgres"))
    password = os.getenv(db_cfg.get("password_env", "POSTGRES_PASSWORD"), "")
    default_ssl = db_cfg.get("default_sslmode", "prefer") if _is_local_host(host) else "require"
    sslmode = os.getenv(db_cfg.get("sslmode_env", "POSTGRES_SSLMODE"), default_ssl)

    return {
        "host": host,
        "port": port,
        "database": database,
        "user": user,
        "password": password,
        "sslmode": sslmode,
        "timeout": timeout,
        "raw_url": None,
    }


def get_connection_url(for_sqlalchemy: bool = True, config_path: str = "config.yaml") -> str:
    """Construct PostgreSQL connection URL supporting sslmode=require for cloud hosts."""
    c = get_db_config(config_path)
    prefix = "postgresql+psycopg://" if for_sqlalchemy else "postgresql://"
    user_enc = quote_plus(c["user"])
    pwd_enc = quote_plus(c["password"]) if c["password"] else ""
    auth = f"{user_enc}:{pwd_enc}" if pwd_enc else user_enc
    return f"{prefix}{auth}@{c['host']}:{c['port']}/{c['database']}?sslmode={c['sslmode']}"


def print_connection_instructions(error_message: str) -> None:
    """Output actionable setup guidance when PostgreSQL is offline or unreachable."""
    c = get_db_config()
    print("\n" + "=" * 70)
    print("POSTGRESQL CONNECTION NOTICE")
    print("=" * 70)
    print(f"Target: postgresql://{c['user']}@{c['host']}:{c['port']}/{c['database']} (sslmode={c['sslmode']})")
    print("Status: Unreachable / Connection Failed")
    print(f"Detail: {error_message}")
    print("\nTo connect PostgreSQL:")
    print("  Option 1 (Cloud PostgreSQL - Neon / Supabase):")
    print("    Set DATABASE_URL=postgresql://<user>:<password>@<host>/<db>?sslmode=require in .env")
    print("\n  Option 2 (Docker Compose - Local):")
    print("    docker compose up db -d")
    print("\n  Option 3 (Local PostgreSQL Service):")
    print("    Ensure PostgreSQL is running and create the database:")
    print(f"    psql -U {c['user']} -c 'CREATE DATABASE {c['database']};'")
    print("=" * 70 + "\n")


def test_connection(config_path: str = "config.yaml") -> Tuple[bool, Optional[str]]:
    """Test whether the configured PostgreSQL server is reachable."""
    c = get_db_config(config_path)
    if not PSYCOPG_AVAILABLE:
        return False, "psycopg library is not installed."

    try:
        conn = psycopg.connect(
            host=c["host"],
            port=c["port"],
            dbname=c["database"],
            user=c["user"],
            password=c["password"],
            sslmode=c["sslmode"],
            connect_timeout=c["timeout"],
        )
        conn.close()
        return True, None
    except Exception as e:
        return False, str(e)


@contextmanager
def get_psycopg_connection(config_path: str = "config.yaml"):
    """Context manager yielding an active psycopg 3 connection with commit/rollback."""
    c = get_db_config(config_path)
    conn = psycopg.connect(
        host=c["host"],
        port=c["port"],
        dbname=c["database"],
        user=c["user"],
        password=c["password"],
        sslmode=c["sslmode"],
        connect_timeout=c["timeout"],
    )
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_engine(config_path: str = "config.yaml") -> Engine:
    """Return a pooled SQLAlchemy engine for PostgreSQL."""
    if not SQLALCHEMY_AVAILABLE:
        raise ImportError("sqlalchemy is required for engine creation.")
    url = get_connection_url(for_sqlalchemy=True, config_path=config_path)
    return create_engine(url, pool_pre_ping=True)


def init_schema(schema_file: str = "sql/01_schema_and_load.sql", config_path: str = "config.yaml") -> bool:
    """Execute PostgreSQL DDL statements from the schema SQL file."""
    is_alive, err = test_connection(config_path)
    if not is_alive:
        print_connection_instructions(err or "Connection error")
        return False

    if not os.path.exists(schema_file):
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    with open(schema_file, "r") as f:
        ddl_script = f.read()

    with get_psycopg_connection(config_path) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl_script)

    print(f"[OK] Successfully initialized PostgreSQL schema from {schema_file}")
    return True


def load_dataframes_to_postgres(
    customers_df: pd.DataFrame,
    billing_df: pd.DataFrame,
    tickets_df: pd.DataFrame,
    churn_df: pd.DataFrame,
    config_path: str = "config.yaml",
) -> None:
    """Idempotently load normalized DataFrames into PostgreSQL while preserving constraints."""
    c_df = customers_df.copy()
    b_df = billing_df.copy()
    t_df = tickets_df.copy()
    ch_df = churn_df.copy()

    c_df["signup_date"] = pd.to_datetime(c_df["signup_date"]).dt.date
    if not b_df.empty:
        b_df["billing_date"] = pd.to_datetime(b_df["billing_date"]).dt.date
    if not t_df.empty:
        t_df["created_at"] = pd.to_datetime(t_df["created_at"])
    if not ch_df.empty:
        parsed_churn = pd.to_datetime(ch_df["churn_date"], errors="coerce")
        ch_df["churn_date"] = parsed_churn.dt.date.where(parsed_churn.notna(), None)

    engine = get_engine(config_path)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE churn_events, support_tickets, monthly_charges, customers CASCADE;"))
        c_df.to_sql("customers", conn, if_exists="append", index=False, method="multi", chunksize=2000)
        if not b_df.empty:
            b_df.to_sql("monthly_charges", conn, if_exists="append", index=False, method="multi", chunksize=2000)
        if not t_df.empty:
            t_df.to_sql("support_tickets", conn, if_exists="append", index=False, method="multi", chunksize=2000)
        if not ch_df.empty:
            ch_df.to_sql("churn_events", conn, if_exists="append", index=False, method="multi", chunksize=2000)


def execute_sql_query(
    query: str,
    params: Optional[Dict[str, Any]] = None,
    config_path: str = "config.yaml",
) -> pd.DataFrame:
    """Execute a SQL query against PostgreSQL and return results as a pandas DataFrame."""
    engine = get_engine(config_path)
    with engine.connect() as conn:
        if params:
            return pd.read_sql_query(text(query), conn, params=params)
        return pd.read_sql_query(text(query), conn)


def execute_feature_query(
    feature_sql_file: str = "sql/02_feature_engineering.sql",
    config_path: str = "config.yaml",
) -> pd.DataFrame:
    """Execute feature engineering SQL query against PostgreSQL."""
    if not os.path.exists(feature_sql_file):
        raise FileNotFoundError(f"Feature SQL file not found: {feature_sql_file}")

    with open(feature_sql_file, "r") as f:
        query = f.read()

    return execute_sql_query(query, config_path=config_path)


if __name__ == "__main__":
    print("Testing PostgreSQL connection...")
    alive, msg = test_connection()
    if alive:
        print("[OK] Connected to PostgreSQL warehouse successfully!")
        init_schema()
    else:
        print_connection_instructions(msg or "Unknown error")

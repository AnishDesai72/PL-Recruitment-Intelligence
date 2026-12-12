"""
Database connection factory and session management.
Ensures every connection sets search_path TO recruitment, public (PROJECT_CONTEXT.md Section 5).
"""

import os
import socket
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager

from dotenv import load_dotenv
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session, sessionmaker

load_dotenv()

DEFAULT_DB_URL = "postgresql://recruitment_user:recruitment_pass@127.0.0.1:5432/recruitment_db"


def resolve_db_host(host: str, port: str = "5432") -> str:
    """Check if host:port is reachable; fallback to WSL IP only if 127.0.0.1 fails."""
    try:
        sock = socket.create_connection((host, int(port)), timeout=1.0)
        sock.close()
        return host
    except (OSError, TimeoutError):
        pass

    if sys.platform == "win32":
        try:
            wsl_ip = (
                subprocess.check_output(["wsl", "-d", "Ubuntu", "hostname", "-I"], text=True)
                .strip()
                .split()[0]
            )
            sock = socket.create_connection((wsl_ip, int(port)), timeout=1.0)
            sock.close()
            return wsl_ip
        except Exception:
            pass

    return host


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raw_host = os.getenv("DB_HOST", "127.0.0.1")
        port = os.getenv("DB_PORT", "5432")
        host = resolve_db_host(raw_host, port)
        db = os.getenv("DB_NAME", "recruitment_db")
        user = os.getenv("DB_USER", "recruitment_user")
        pwd = os.getenv("DB_PASSWORD", "recruitment_pass")
        url = f"postgresql://{user}:{pwd}@{host}:{port}/{db}"
    else:
        # Check if URL host needs WSL resolution
        raw_host = os.getenv("DB_HOST", "127.0.0.1")
        port = os.getenv("DB_PORT", "5432")
        resolved = resolve_db_host(raw_host, port)
        if resolved != raw_host:
            url = url.replace(raw_host, resolved)
    return url


def create_db_engine(db_url: str = None) -> Engine:
    url = db_url or get_database_url()
    engine = create_engine(url, pool_pre_ping=True, pool_recycle=300)

    @event.listens_for(engine, "connect")
    def set_search_path(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("SET search_path TO recruitment, public;")
        cursor.close()

    return engine


_engine: Engine = None
_session_factory = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_db_engine()
    return _engine


def get_session_factory():
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(bind=get_engine())
    return _session_factory


@contextmanager
def get_db_connection() -> Generator[Connection, None, None]:
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("SET search_path TO recruitment, public;"))
        yield conn


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    factory = get_session_factory()
    session = factory()
    try:
        session.execute(text("SET search_path TO recruitment, public;"))
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

"""Loopback endpoints for destructive integration tests, never application settings."""

import os


def _port(name: str) -> int:
    value = os.getenv(name, "")
    if not value.isascii() or not value.isdecimal() or not 1024 <= int(value) <= 65535:
        raise RuntimeError("Run bash scripts/test_local.sh to create disposable test services")
    return int(value)


def database_url() -> str:
    port = _port("ED_TEST_PG_PORT")
    return f"postgresql+asyncpg://evidencedesk:evidencedesk-local-only@127.0.0.1:{port}/ed_test"


def redis_url() -> str:
    return f"redis://127.0.0.1:{_port('ED_TEST_REDIS_PORT')}/15"


def require_disposable_database(url: str) -> None:
    if url != database_url():
        raise RuntimeError("Only the disposable test database may be reset")

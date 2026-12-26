import pytest

from scripts.disposable_services import database_url, redis_url


def test_destructive_checks_ignore_application_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://example.org/data")
    monkeypatch.setenv("REDIS_URL", "redis://example.org/0")
    for value in ("", "5432/data", "65536", "0", "9999\n"):
        monkeypatch.setenv("ED_TEST_PG_PORT", value)
        monkeypatch.setenv("ED_TEST_REDIS_PORT", value)
        for endpoint in (database_url, redis_url):
            with pytest.raises(RuntimeError, match="test_local"):
                endpoint()
    monkeypatch.setenv("ED_TEST_PG_PORT", "51111")
    monkeypatch.setenv("ED_TEST_REDIS_PORT", "52222")
    assert database_url().endswith("@127.0.0.1:51111/ed_test")
    assert redis_url() == "redis://127.0.0.1:52222/15"


def test_reset_rejects_an_application_database(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.disposable_services import require_disposable_database

    monkeypatch.setenv("ED_TEST_PG_PORT", "51111")
    require_disposable_database(database_url())
    for url in (
        database_url().replace("ed_test", "evidencedesk"),
        database_url().replace("51111", "51112"),
        database_url().replace("127.0.0.1", "example.org"),
    ):
        with pytest.raises(RuntimeError, match="disposable"):
            require_disposable_database(url)

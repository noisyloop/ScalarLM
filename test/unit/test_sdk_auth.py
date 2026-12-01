"""SDK sends the API key on every request when one is configured."""

import asyncio

import masint
import scalarlm
from masint.util.get_session import get_api_key, get_auth_headers, get_session


def test_no_key_by_default():
    assert get_api_key() is None
    assert get_auth_headers() == {}


def test_env_key(monkeypatch):
    monkeypatch.setenv("SCALARLM_API_KEY", "env-key")
    assert get_auth_headers() == {"Authorization": "Bearer env-key"}


def test_module_attribute_beats_env(monkeypatch):
    monkeypatch.setenv("SCALARLM_API_KEY", "env-key")
    monkeypatch.setattr(scalarlm, "api_key", "attr-key", raising=False)
    assert get_api_key() == "attr-key"


def test_masint_env_fallback(monkeypatch):
    monkeypatch.setenv("MASINT_API_KEY", "m-key")
    assert get_api_key() == "m-key"


def test_session_carries_header(monkeypatch):
    monkeypatch.setattr(masint, "api_key", "sess-key", raising=False)

    async def run():
        async with get_session() as session:
            return dict(session.headers)

    headers = asyncio.run(run())
    assert headers.get("Authorization") == "Bearer sess-key"

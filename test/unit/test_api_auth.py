"""Tests for optional API-key authentication (cray_infra.api.fastapi.auth)."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cray_infra.api.fastapi.auth import (
    APIKeyAuth,
    add_auth,
    internal_auth_headers,
    is_public_path,
    parse_api_keys,
)


def _app(api_keys):
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"ok": True}

    @app.get("/v1/health")
    def health():
        return {"ok": True}

    @app.get("/v1/health/keepalive")
    def keepalive():
        return {"ok": True}

    @app.get("/v1/healthz-not-public")
    def not_public():
        return {"ok": True}

    @app.get("/v1/metrics")
    def metrics():
        return {"ok": True}

    add_auth(app, {"api_keys": api_keys})
    return TestClient(app)


def test_parse_api_keys():
    assert parse_api_keys("") == []
    assert parse_api_keys(None) == []
    assert parse_api_keys(" a, ,b ,") == ["a", "b"]


def test_disabled_by_default_allows_everything():
    client = _app("")
    assert client.get("/v1/models").status_code == 200
    assert client.get("/v1/metrics").status_code == 200


def test_enabled_rejects_missing_and_wrong_key():
    client = _app("secret-1,secret-2")
    r = client.get("/v1/models")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"]["type"] == "authentication_error"
    assert client.get("/v1/models", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Basic secret-1"}).status_code == 401
    assert client.get("/v1/metrics").status_code == 401


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Bearer secret-1"},
        {"Authorization": "bearer secret-2"},
        {"X-API-Key": "secret-2"},
    ],
)
def test_enabled_accepts_valid_key(headers):
    client = _app("secret-1,secret-2")
    assert client.get("/v1/models", headers=headers).status_code == 200


def test_health_is_public_but_lookalike_paths_are_not():
    client = _app("secret")
    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/health/keepalive").status_code == 200
    assert client.get("/v1/healthz-not-public").status_code == 401


def test_options_preflight_not_blocked():
    client = _app("secret")
    assert client.options("/v1/models").status_code != 401


def test_is_public_path_root_is_exact_only():
    assert is_public_path("/")
    assert is_public_path("/app/index.html")
    assert not is_public_path("/v1/models")
    assert not is_public_path("/application")


def test_apikeyauth_empty_key_invalid():
    auth = APIKeyAuth(["k"])
    assert auth.enabled
    assert not auth.is_valid("")
    assert not auth.is_valid(None)
    assert auth.is_valid("k")


def test_internal_auth_headers():
    assert internal_auth_headers({"api_keys": ""}) == {}
    assert internal_auth_headers({}) == {}
    assert internal_auth_headers({"api_keys": "a,b"}) == {"Authorization": "Bearer a"}


def test_internal_headers_are_accepted_by_middleware():
    client = _app("a,b")
    headers = internal_auth_headers({"api_keys": "a,b"})
    assert client.get("/v1/models", headers=headers).status_code == 200

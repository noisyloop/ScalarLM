"""Optional API-key authentication for the ScalarLM HTTP API.

Disabled by default so existing deployments keep working unchanged. It is
enabled by configuring one or more keys:

- ``SCALARLM_API_KEYS="key-a,key-b"`` (environment), or
- ``api_keys: "key-a,key-b"`` in ``cray-config.yaml``.

Clients send a key in either header:

- ``Authorization: Bearer <key>`` (what OpenAI-compatible clients send), or
- ``X-API-Key: <key>``.

Health probes, the UI shell and CORS preflight requests stay open so
Kubernetes probes and the browser UI shell keep loading. Everything else,
including ``/v1/metrics``, requires a key once auth is enabled.

Keys are compared via SHA-256 digests with ``hmac.compare_digest`` so
comparison time does not depend on how much of a key matched.
"""

import hashlib
import hmac
import logging
from typing import Iterable, List, Optional, Tuple

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

# Paths that never require a key. Prefix matches are on path segments.
PUBLIC_PATHS: Tuple[str, ...] = (
    "/v1/health",
    "/app",
    "/",
)


def parse_api_keys(raw: Optional[str]) -> List[str]:
    """Split a comma-separated key list, dropping blanks and whitespace."""
    if not raw:
        return []
    return [k.strip() for k in str(raw).split(",") if k.strip()]


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def is_public_path(path: str) -> bool:
    for public in PUBLIC_PATHS:
        if public == "/":
            if path == "/":
                return True
            continue
        if path == public or path.startswith(public + "/"):
            return True
    return False


def extract_key(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization")
    if auth:
        scheme, _, token = auth.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return token.strip()
    key = request.headers.get("x-api-key")
    if key and key.strip():
        return key.strip()
    return None


class APIKeyAuth:
    """Holds the digests of the configured keys and checks requests."""

    def __init__(self, keys: Iterable[str]):
        self._digests = [_digest(k) for k in keys]

    @property
    def enabled(self) -> bool:
        return bool(self._digests)

    def is_valid(self, key: Optional[str]) -> bool:
        if not key:
            return False
        candidate = _digest(key)
        ok = False
        # Check every configured key so timing does not reveal which matched.
        for d in self._digests:
            ok |= hmac.compare_digest(candidate, d)
        return ok


def internal_auth_headers(config: dict) -> dict:
    """Headers for in-cluster callers (e.g. the generate worker) that call
    back into this API. Uses the first configured key; empty when auth is
    disabled."""
    keys = parse_api_keys(config.get("api_keys"))
    return {"Authorization": f"Bearer {keys[0]}"} if keys else {}


def build_auth_middleware(auth: APIKeyAuth):
    async def api_key_middleware(request: Request, call_next):
        if (
            not auth.enabled
            or request.method == "OPTIONS"
            or is_public_path(request.url.path)
        ):
            return await call_next(request)

        if not auth.is_valid(extract_key(request)):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Missing or invalid API key. Send "
                        "'Authorization: Bearer <key>' or 'X-API-Key: <key>'.",
                        "type": "authentication_error",
                    }
                },
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)

    return api_key_middleware


def add_auth(app, config: dict) -> APIKeyAuth:
    """Install the middleware on ``app``. Returns the APIKeyAuth instance."""
    auth = APIKeyAuth(parse_api_keys(config.get("api_keys")))
    if auth.enabled:
        logger.info("API key authentication enabled")
    else:
        logger.warning(
            "API key authentication is DISABLED (no api_keys configured). "
            "Set SCALARLM_API_KEYS to require keys."
        )
    app.middleware("http")(build_auth_middleware(auth))
    return auth

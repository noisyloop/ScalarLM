from contextlib import asynccontextmanager
import aiohttp
import asyncio
import os


def get_api_key():
    """Resolve the API key the same way the URL is resolved:
    module attribute (scalarlm.api_key / masint.api_key) first, then the
    SCALARLM_API_KEY / MASINT_API_KEY environment variables. None if unset.
    """
    import masint
    import scalarlm

    for module in (scalarlm, masint):
        key = getattr(module, "api_key", None)
        if key:
            return key
    for var in ("SCALARLM_API_KEY", "MASINT_API_KEY"):
        if os.environ.get(var):
            return os.environ[var]
    return None


def get_auth_headers():
    key = get_api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


@asynccontextmanager
async def get_session():
    """Context manager for aiohttp sessions with proper cleanup."""
    connector = aiohttp.TCPConnector(force_close=True)
    session = aiohttp.ClientSession(connector=connector, headers=get_auth_headers())
    try:
        yield session
    finally:
        await session.close()
        await asyncio.sleep(0)  # Extra safety

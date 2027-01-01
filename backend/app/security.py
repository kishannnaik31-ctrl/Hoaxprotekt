"""Bearer tokens, rate limits and the request size limit.

The checks are route classes because FastAPI reads the whole body before it runs
dependencies. Here, a refused request is stopped before its body is read.
"""

import hashlib
import hmac
import time
from collections.abc import Callable, Collection, Coroutine
from typing import Any

from fastapi import Request, Response, Security
from fastapi.routing import APIRoute
from fastapi.security import HTTPBearer

from app.config import Settings
from app.errors import ApiError

WINDOW_SECONDS = 60

# These only document the tokens in /docs. The route classes check them.
CLIENT_TOKEN_DOCS = Security(HTTPBearer(scheme_name="Client token", auto_error=False))
OPERATOR_TOKEN_DOCS = Security(
    HTTPBearer(scheme_name="Operator token", auto_error=False)
)


class RateLimiter:
    """Counts requests per key in fixed one-minute windows, in memory.

    Only used from the event loop, so it needs no lock. Each server process has
    its own counters, and they reset when it restarts.
    """

    def __init__(self) -> None:
        self._counts: dict[tuple[str, str], int] = {}
        self._window_end = 0.0

    def check(self, kind: str, key: str, limit: int) -> None:
        """Count one request and raise a 429 error if it is over the limit."""
        now = time.monotonic()
        if now >= self._window_end:
            self._counts.clear()  # also stops the dictionary from growing forever
            self._window_end = now + WINDOW_SECONDS
        count = self._counts.get((kind, key), 0) + 1
        self._counts[kind, key] = count
        if count > limit:
            wait = max(1, round(self._window_end - now))
            raise ApiError(
                429,
                "RATE_LIMITED",
                "Too many requests. Try again later.",
                headers={"Retry-After": str(wait)},
            )


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _find_token(request: Request, accepted_hashes: Collection[str]) -> str | None:
    """Return the hash of the request's token if it is accepted, else None."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    token_hash = hashlib.sha256(token.strip().encode()).hexdigest()
    # Compare with every hash in constant time, without stopping at a match.
    matches = [hmac.compare_digest(token_hash, known) for known in accepted_hashes]
    return token_hash if any(matches) else None


async def _read_limited_body(request: Request, limit: int) -> bytes:
    """Read the body, but stop as soon as it is larger than the limit."""
    too_large = ApiError(
        413, "REQUEST_TOO_LARGE", f"The request body must not exceed {limit} bytes."
    )
    declared = request.headers.get("content-length", "")
    if declared.isdecimal() and int(declared) > limit:
        raise too_large
    # The header can be missing or wrong, so count the real bytes too.
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise too_large
    return bytes(body)


def _with_body(request: Request, body: bytes) -> Request:
    """Return the same request with a body that was already read."""
    is_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal is_sent
        if is_sent:
            return await request.receive()
        is_sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(request.scope, receive)


Handler = Callable[[Request], Coroutine[Any, Any, Response]]


class PublicRoute(APIRoute):
    """Needs no token. Limited per IP address."""

    def get_route_handler(self) -> Handler:
        handler = super().get_route_handler()

        async def limited_handler(request: Request) -> Response:
            state = request.app.state
            state.rate_limiter.check(
                "read", _client_ip(request), state.settings.read_rate_limit
            )
            return await handler(request)

        return limited_handler


class _TokenRoute(APIRoute):
    """Needs a token. Limited per token and by body size."""

    @staticmethod
    def accepted_hashes(settings: Settings) -> Collection[str]:
        raise NotImplementedError

    def get_route_handler(self) -> Handler:
        handler = super().get_route_handler()

        async def protected_handler(request: Request) -> Response:
            settings: Settings = request.app.state.settings
            limiter: RateLimiter = request.app.state.rate_limiter
            token_hash = _find_token(request, self.accepted_hashes(settings))
            if token_hash is None:
                # Wrong tokens are counted separately, so that they can never use
                # up the requests of somebody who has a valid one.
                limiter.check(
                    "refused", _client_ip(request), settings.write_rate_limit
                )
                raise ApiError(
                    401,
                    "UNAUTHORIZED",
                    "A valid bearer token is required.",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            limiter.check("write", token_hash, settings.write_rate_limit)
            request.state.token_hash = token_hash
            body = await _read_limited_body(request, settings.max_body_bytes)
            return await handler(_with_body(request, body))

        return protected_handler


class ClientRoute(_TokenRoute):
    """For testers who submit updates."""

    @staticmethod
    def accepted_hashes(settings: Settings) -> Collection[str]:
        return settings.client_tokens.values()


def require_own_client_id(request: Request, client_id: str) -> None:
    """Raise a 403 error unless the accepted token belongs to this client ID."""
    settings: Settings = request.app.state.settings
    if settings.client_tokens.get(client_id) != request.state.token_hash:
        raise ApiError(
            403, "CLIENT_ID_MISMATCH", "This token is not valid for this client_id."
        )


class OperatorRoute(_TokenRoute):
    """For the person who starts aggregations."""

    @staticmethod
    def accepted_hashes(settings: Settings) -> Collection[str]:
        return settings.operator_token_hashes

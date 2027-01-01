"""Checks that the database answers, for GET /health."""

import logging
import time

import anyio

from app.storage import FederatedStore

logger = logging.getLogger("uvicorn.error")

# Hosting providers give up after a few seconds, so answer before that.
TIMEOUT_SECONDS = 3
# /health is public and has no rate limit, so many requests share one check.
REUSE_SECONDS = 2


class HealthCheck:
    """Runs at most one database check at a time and briefly reuses its result."""

    def __init__(self) -> None:
        self._lock = anyio.Lock()
        self._is_healthy = False
        self._valid_until = 0.0

    async def is_healthy(self, store: FederatedStore) -> bool:
        async with self._lock:
            if time.monotonic() >= self._valid_until:
                self._is_healthy = await self._check(store)
                self._valid_until = time.monotonic() + REUSE_SECONDS
            return self._is_healthy

    @staticmethod
    async def _check(store: FederatedStore) -> bool:
        try:
            with anyio.fail_after(TIMEOUT_SECONDS):
                await anyio.to_thread.run_sync(store.check, abandon_on_cancel=True)
        except Exception as error:
            # Only the type: the message can contain database details.
            logger.warning("Database health check failed: %s", type(error).__name__)
            return False
        return True

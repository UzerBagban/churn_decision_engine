"""FastAPI application factory with lifespan resource management."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.cache import HybridCache
from src.api.routes import router
from src.config import AppConfig, get_config
from src.data.db import init_sqlite_schema


def _init_cache(config: AppConfig) -> HybridCache:
    """Initialize Redis-backed HybridCache or fall back to in-memory TTL cache."""
    if config.redis_url:
        try:
            import redis

            client = redis.Redis.from_url(config.redis_url, decode_responses=True)
            client.ping()
            return HybridCache(redis_client=client)
        except Exception:
            pass
    return HybridCache(redis_client=None)


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = config or get_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if cfg.db_dialect == "sqlite":
            init_sqlite_schema(cfg.db_path)
        app.state.config = cfg
        app.state.cache = _init_cache(cfg)
        yield

    app = FastAPI(title=cfg.app_name, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app

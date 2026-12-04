from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from smartllm_gateway.api.routes import chat_router, health_router
from smartllm_gateway.core.config import settings
from smartllm_gateway.database.telemetry_repository import TelemetryRepository
from smartllm_gateway.services.cost_estimator import CostEstimator
from smartllm_gateway.services.embeddings import EmbeddingService
from smartllm_gateway.services.model_executor import ModelExecutor
from smartllm_gateway.services.query_validator import QueryValidator
from smartllm_gateway.services.request_service import RequestService
from smartllm_gateway.services.routing_service import RoutingService
from smartllm_gateway.services.semantic_cache import SemanticCache


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    semantic_cache = SemanticCache(
        embedding_service=EmbeddingService(),
    )

    app.state.semantic_cache = semantic_cache
    app.state.request_service = RequestService(
        semantic_cache=semantic_cache,
        query_validator=QueryValidator(),
        routing_service=RoutingService(),
        model_executor=ModelExecutor(),
        cost_estimator=CostEstimator(),
        telemetry_repository=TelemetryRepository(),
    )

    try:
        yield
    finally:
        semantic_cache.close()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        description=settings.app_description,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )

    app.include_router(health_router)
    app.include_router(chat_router, prefix=settings.api_prefix)

    return app


app = create_app()

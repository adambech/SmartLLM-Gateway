import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from smartllm_gateway.api.dependencies import get_request_service
from smartllm_gateway.api.schemas import ChatResponse
from smartllm_gateway.core.schemas import QueryRequest
from smartllm_gateway.services.request_service import RequestService

logger = logging.getLogger(__name__)

health_router = APIRouter(tags=["health"])
chat_router = APIRouter(tags=["chat"])


@health_router.get("/health")
def health_check() -> dict[str, str]:
    return {
        "status": "healthy",
        "service": "smartllm-gateway",
    }


@chat_router.post("/chat", response_model=ChatResponse)
def chat(
    request: QueryRequest,
    request_service: Annotated[
        RequestService,
        Depends(get_request_service),
    ],
) -> ChatResponse:
    try:
        result = request_service.process(request)
    except Exception:
        logger.exception("Failed to process request.")
        raise HTTPException(
            status_code=500,
            detail="Request processing failed.",
        ) from None

    return ChatResponse.from_result(result)

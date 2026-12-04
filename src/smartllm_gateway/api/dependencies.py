from fastapi import Request

from smartllm_gateway.services.request_service import RequestService


def get_request_service(request: Request) -> RequestService:
    return request.app.state.request_service

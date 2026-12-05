from fastapi import APIRouter, Depends

from app.deps import ServiceError, get_chat_service, verify_api_key
from app.schemas import (
    CustomerChatRequest,
    CustomerChatResponse,
    ErrorResponse,
    OwnerChatRequest,
    OwnerChatResponse,
)
from app.services.llm import LLMError

router = APIRouter(prefix="/api/v1/chat", tags=["chat"], dependencies=[Depends(verify_api_key)])

_ERRORS = {s: {"model": ErrorResponse} for s in (401, 422, 429, 503, 504)}


@router.post(
    "/customer",
    response_model=CustomerChatResponse,
    responses=_ERRORS,
    summary="Chatbot pelanggan: intent -> RAG / handoff ke owner / penolakan",
    description="Kegagalan Gemini TIDAK menjadi error: response tetap 200 dengan fallback=true.",
)
def chat_customer(body: CustomerChatRequest, svc=Depends(get_chat_service)):
    r = svc.customer(body.message)
    return CustomerChatResponse(**r.__dict__, session_id=body.session_id)


@router.post(
    "/owner",
    response_model=OwnerChatResponse,
    responses=_ERRORS,
    summary="Chatbot owner: menjelaskan ringkasan penjualan yang dikirim backend",
)
def chat_owner(body: OwnerChatRequest, svc=Depends(get_chat_service)):
    try:
        return OwnerChatResponse(answer=svc.owner(body.question, body.sales_context))
    except LLMError as exc:
        raise ServiceError(exc.http_status, exc.code, str(exc)) from exc

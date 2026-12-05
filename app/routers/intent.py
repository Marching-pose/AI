from fastapi import APIRouter, Depends

from app.deps import get_classifier, verify_api_key
from app.schemas import ErrorResponse, PredictIntentRequest, PredictIntentResponse

router = APIRouter(prefix="/api/v1", tags=["intent"], dependencies=[Depends(verify_api_key)])


@router.post(
    "/predict-intent",
    response_model=PredictIntentResponse,
    responses={401: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Mengklasifikasikan maksud (intent) pertanyaan pelanggan",
)
def predict_intent(body: PredictIntentRequest, clf=Depends(get_classifier)):
    p = clf.predict(body.text)
    return PredictIntentResponse(intent=p.intent, confidence=p.confidence, probabilities=p.probabilities)

from contextlib import asynccontextmanager
import logging
import os
from fastapi import FastAPI, Depends, HTTPException, Request
from app.schemas import RiskRequest, RiskResponse
from app.prediction_service import PredictionService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    try:
        app.state.service = PredictionService.from_file(os.getenv('MODEL_PATH', 'models/model.joblib'))
    except Exception:
        logger.exception('Model unavailable')
        app.state.service = None
    yield


app = FastAPI(title='Motor Insurance Risk API', version='1.0.0', lifespan=lifespan)


def get_service(request: Request):
    service = getattr(request.app.state, 'service', None)
    if service is None:
        raise HTTPException(503, 'Model unavailable')
    return service


@app.get('/health')
def health(service=Depends(get_service)):
    return {'status': 'ready'}


@app.post('/predict', response_model=RiskResponse)
def predict(payload: RiskRequest, service=Depends(get_service)):
    return service.predict(payload)

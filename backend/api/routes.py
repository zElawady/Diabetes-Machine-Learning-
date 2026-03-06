from fastapi import APIRouter, HTTPException
from models.schemas import DiabetesPredictionInput, DiabetesPredictionOutput
from services.ml_service import ml_service

router = APIRouter()

@router.post("/predict", response_model=DiabetesPredictionOutput)
def predict_diabetes(input_data: DiabetesPredictionInput):
    """
    Predicts the likelihood of diabetes based on input health metrics.
    """
    try:
        result = ml_service.predict(input_data)
        return DiabetesPredictionOutput(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

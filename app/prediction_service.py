import joblib
import pandas as pd
from app.schemas import RiskRequest, RiskResponse
from ml.preprocessing import FEATURES


class PredictionService:
    def __init__(self, artifact):
        self.model = artifact['model']
        self.version = artifact['version']

    @classmethod
    def from_file(cls, path):
        # Only load trusted, locally generated joblib files.
        return cls(joblib.load(path))

    def predict(self, request: RiskRequest):
        frame = pd.DataFrame([request.model_dump()], columns=FEATURES)
        probability = float(self.model.predict_proba(frame)[0, 1])
        level = 'low' if probability < 0.15 else 'medium' if probability < 0.35 else 'high'
        return RiskResponse(claim_probability=probability, risk_level=level,
                            model_version=self.version)

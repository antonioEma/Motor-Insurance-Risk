import numpy as np
from ml.generate_dataset import generate_dataset
from ml.preprocessing import FEATURES, build_pipeline
from ml.train import train
from app.prediction_service import PredictionService
from app.schemas import RiskRequest


def test_dataset_reproducible():
    assert generate_dataset(100).equals(generate_dataset(100))


def test_pipeline_handles_missing_values():
    data = generate_dataset(500)
    model = build_pipeline().fit(data[FEATURES], data.claim)
    assert np.isfinite(model.predict_proba(data[FEATURES])).all()


def test_train_and_predict(tmp_path):
    path = tmp_path / 'model.joblib'
    metrics = train(path)
    assert 0 <= metrics['roc_auc'] <= 1
    service = PredictionService.from_file(path)
    result = service.predict(RiskRequest(driving_experience_years=8, vehicle_age=5,
        annual_mileage=15000, previous_claims=1, vehicle_power_kw=90))
    assert 0 <= result.claim_probability <= 1
    assert result.model_version == '1.0.0'

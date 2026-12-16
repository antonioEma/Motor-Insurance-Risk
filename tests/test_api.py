from fastapi.testclient import TestClient
from app.main import app, get_service
from app.schemas import RiskResponse
import pytest

PAYLOAD = dict(driving_experience_years=8, vehicle_age=5, annual_mileage=15000,
               previous_claims=1, vehicle_power_kw=90)


class FakeService:
    def predict(self, payload):
        return RiskResponse(claim_probability=0.24, risk_level='medium', model_version='test')


@pytest.fixture
def client():
    app.dependency_overrides[get_service] = lambda: FakeService()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_predict(client):
    response = client.post('/predict', json=PAYLOAD)
    assert response.status_code == 200
    assert response.json()['claim_probability'] == 0.24


def test_invalid_payload(client):
    assert client.post('/predict', json={**PAYLOAD, 'vehicle_age': -1}).status_code == 422


def test_missing_field(client):
    assert client.post('/predict', json={}).status_code == 422


def test_health(client):
    assert client.get('/health').json() == {'status': 'ready'}


def test_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv('MODEL_PATH', str(tmp_path / 'missing.joblib'))
    with TestClient(app) as client:
        assert client.get('/health').status_code == 503
        assert client.post('/predict', json=PAYLOAD).status_code == 503

# Motor-Insurance-Risk

Educational Python backend estimating the probability of at least one motor insurance claim over a simulated 12-month period. All data and relationships are invented. Not affiliated with any insurer; not suitable for pricing, underwriting or real decisions.

## Quick start (Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ml.train
python -m pytest -q
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive Swagger documentation.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"driving_experience_years":8,"vehicle_age":5,"annual_mileage":15000,"previous_claims":1,"vehicle_power_kw":90}'
```

Example from a local run: probability approximately 0.199, medium risk, model version 1.0.0. GET /health returns 200 when the model is loaded, 503 otherwise. Invalid input returns 422. Risk bands (<0.15, <0.35, otherwise high) are arbitrary demo thresholds.

## Architecture

- `ml/generate_dataset.py`: deterministic synthetic dataset, with simulated missing mileage values.
- `ml/preprocessing.py`: median imputation, scaling and logistic regression in a single scikit-learn pipeline.
- `ml/train.py`: stratified 80/20 split, training, held-out evaluation and model serialization. The pipeline is fitted only on training data.
- `app/schemas.py`: request bounds and response contract.
- `app/prediction_service.py`: inference and risk band mapping.
- `app/main.py`: HTTP routing, startup loading and dependency injection.
- `tests/`: model and API tests, including a fake prediction service and missing-model handling.
- `.github/workflows/ci.yml`: runs tests and training on push and pull request.

## Evaluation

One local run (seed 42, 5,000 rows): ROC AUC 0.7304; average precision 0.3695; Brier score 0.1233; positive test rate 0.164. Average precision for a random ranking is approximately the positive rate. ROC AUC measures ranking, not accuracy; Brier score measures squared probability error (lower is better). These numbers only describe the synthetic experiment and do not establish real-world validity or calibration.

## Optional experiment tracking

```bash
python -m pip install -r requirements-mlflow.txt
python -m ml.train --track
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000. Parameters, metrics and model artifact are logged locally. MLflow integration is provided but was not executed in the development environment. The core workflow does not require MLflow.

## Limitations

No real data, authentication, deployment, monitoring, fairness validation or actuarial calibration. No claim amount prediction. Only load trusted locally generated joblib artifacts. GitHub Actions configuration has not been run on GitHub. Model version is a static demo version. Future work: compare a dummy baseline, validate calibration, add integration tests to CI and use real data only with appropriate authorization and governance.

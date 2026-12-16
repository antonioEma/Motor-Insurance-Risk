import argparse
import json
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from ml.generate_dataset import generate_dataset
from ml.preprocessing import FEATURES, build_pipeline


def train(output=Path('models/model.joblib'), track=False):
    data = generate_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data['claim'], test_size=0.2, random_state=42,
        stratify=data['claim'])
    model = build_pipeline()
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = {'roc_auc': roc_auc_score(y_test, probabilities),
               'average_precision': average_precision_score(y_test, probabilities),
               'brier_score': brier_score_loss(y_test, probabilities),
               'positive_rate': float(y_test.mean())}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': model, 'version': '1.0.0'}, output)
    if track:
        import mlflow
        mlflow.set_tracking_uri('sqlite:///mlflow.db')
        mlflow.set_experiment('synthetic-motor-risk')
        with mlflow.start_run():
            mlflow.log_params({'seed': 42, 'rows': len(data), 'model': 'logistic_regression', 'test_size': 0.2})
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(output))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', action='store_true')
    args = parser.parse_args()
    print(json.dumps(train(track=args.track), indent=2))

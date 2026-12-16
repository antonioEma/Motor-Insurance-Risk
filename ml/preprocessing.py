from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['driving_experience_years', 'vehicle_age', 'annual_mileage',
            'previous_claims', 'vehicle_power_kw']


def build_pipeline():
    # Fit preprocessing only on training data to prevent leakage.
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42)),
    ])

import numpy as np
import pandas as pd


def generate_dataset(size=5000, seed=42):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({
        'driving_experience_years': rng.integers(0, 51, size),
        'vehicle_age': rng.integers(0, 26, size),
        'annual_mileage': rng.integers(1000, 40001, size),
        'previous_claims': rng.poisson(0.5, size).clip(0, 10),
        'vehicle_power_kw': rng.integers(40, 251, size),
    })
    # Invented relationship, not an actuarial model.
    logit = (-2.8 - 0.045 * data.driving_experience_years
             + 0.025 * data.vehicle_age + 0.000045 * data.annual_mileage
             + 0.55 * data.previous_claims + 0.003 * data.vehicle_power_kw)
    data['claim'] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    # Simulate missing measurements; the target is never modified.
    data.loc[rng.random(size) < 0.03, 'annual_mileage'] = np.nan
    return data

"""
data_load.py
Generates a synthetic, de-identified healthcare-like dataset and returns train/test splits.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

def generate_synthetic_patient_data(n_samples=5000, random_state=RANDOM_STATE):
    rng = np.random.RandomState(random_state)
    # Numeric features
    age = rng.normal(65, 12, size=n_samples).clip(18, 95).round().astype(int)
    bmi = rng.normal(28, 6, size=n_samples).clip(15, 60)
    systolic_bp = rng.normal(135, 18, size=n_samples).clip(90, 220)
    glucose = rng.normal(110, 30, size=n_samples).clip(50, 400)
    cholesterol = rng.normal(200, 40, size=n_samples).clip(100, 400)
    comorbidity_count = rng.poisson(1.4, size=n_samples).clip(0, 6)

    # Categorical features
    sex = rng.choice(['M', 'F'], size=n_samples, p=[0.48, 0.52])
    smoker = rng.choice(['never', 'former', 'current'], size=n_samples, p=[0.6, 0.3, 0.1])
    recent_hospitalizations = rng.poisson(0.2, size=n_samples).clip(0, 6)

    # Construct a risk score (ground truth) with non-linear effects + interactions
    # Higher age, bmi, glucose, comorbidities, current smoker, prior hosp => higher risk
    risk = (
        0.03 * (age - 50) +
        0.04 * (bmi - 25).clip(min=0) +
        0.02 * (systolic_bp - 120) +
        0.015 * (glucose - 90).clip(min=0) +
        0.25 * comorbidity_count +
        0.6 * (smoker == 'current').astype(int) +
        0.35 * (recent_hospitalizations > 0).astype(int)
    )

    # Add interaction: older patients with high glucose have extra risk
    risk += 0.01 * ( (age - 60) * (glucose - 110) * (glucose > 110) ).clip(min=0)

    # Convert to probability via logistic transform
    logits = -3.5 + risk
    probs = 1 / (1 + np.exp(-logits))

    # Binary outcome: adverse_event (e.g., 30-day readmission)
    y = rng.binomial(1, probs)

    df = pd.DataFrame({
        'age': age,
        'bmi': bmi,
        'systolic_bp': systolic_bp,
        'glucose': glucose,
        'cholesterol': cholesterol,
        'comorbidity_count': comorbidity_count,
        'sex': sex,
        'smoker': smoker,
        'recent_hospitalizations': recent_hospitalizations,
        'adverse_event': y
    })

    return df

def load_and_split(test_size=0.2, random_state=RANDOM_STATE):
    df = generate_synthetic_patient_data()
    X = df.drop(columns=['adverse_event'])
    y = df['adverse_event']
    # Stratified split to preserve class ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train.reset_index(drop=True), X_test.reset_index(drop=True), y_train.reset_index(drop=True), y_test.reset_index(drop=True)

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
    print("Outcome rate (train):", y_train.mean())
    print("Outcome rate (test):", y_test.mean())

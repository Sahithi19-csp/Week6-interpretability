"""
model_train.py
Builds a scikit-learn Pipeline with a ColumnTransformer and trains HistGradientBoostingClassifier.
Saves the trained model to disk (models/estimator.joblib).
"""

import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from joblib import dump
from sklearn.utils import compute_sample_weight

NUMERIC_FEATURES = ['age', 'bmi', 'systolic_bp', 'glucose', 'cholesterol', 'comorbidity_count', 'recent_hospitalizations']
CATEGORICAL_FEATURES = ['sex', 'smoker']

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, 'estimator.joblib')

def build_pipeline(random_state=42):
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preproc = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )

    clf = HistGradientBoostingClassifier(
        max_iter=300,
        random_state=random_state,
        early_stopping=True,
        learning_rate=0.05
    )

    pipeline = Pipeline([
        ('preproc', preproc),
        ('clf', clf)
    ])

    return pipeline

def train_and_save(X_train, y_train, random_state=42):
    pipeline = build_pipeline(random_state=random_state)
    # Optional: compute sample weights to mitigate imbalance if needed
    # sample_weight = compute_sample_weight('balanced', y_train)
    pipeline.fit(X_train, y_train)
    dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    return pipeline

if __name__ == "__main__":
    from data_load import load_and_split
    X_train, X_test, y_train, y_test = load_and_split()
    train_and_save(X_train, y_train)

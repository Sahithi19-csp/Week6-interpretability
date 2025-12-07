"""
main.py
Orchestration: generate data, train model, run evaluation, interpretability.
"""

import os
from data_load import load_and_split
from model_train import train_and_save
from interpret import permutation_importance_plot, pdp_and_ice, pdp_bmi_ice_overlay, load_model
from evaluate import evaluate_and_save

def main():
    X_train, X_test, y_train, y_test = load_and_split()
    print("Training model...")
    pipeline = train_and_save(X_train, y_train)
    print("Evaluating model...")
    metrics = evaluate_and_save(pipeline, X_test, y_test)
    print("Running interpretability analyses...")
    perm = permutation_importance_plot(pipeline, X_test, y_test)
    pdp_and_ice(pipeline, X_train, features=['age', 'glucose'])
    pdp_bmi_ice_overlay(pipeline, X_train, feature='bmi')
    print("Done. Figures saved to figures/ and model saved to models/")

if __name__ == "__main__":
    main()

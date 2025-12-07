"""
interpret.py
Performs permutation importance on held-out test set and generates PDP/ICE plots (saved to figures/).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from joblib import load
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import roc_auc_score

ROOT_DIR = os.path.join(os.path.dirname(__file__), '..')
FIG_DIR = os.path.join(ROOT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

MODEL_PATH = os.path.join(ROOT_DIR, 'models', 'estimator.joblib')

def load_model():
    return load(MODEL_PATH)

def permutation_importance_plot(pipeline, X_test, y_test, save_path="figures/permutation_importance.png"):
    print("\nRunning permutation importance...")

    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    importances_mean = result.importances_mean
    sorted_idx = importances_mean.argsort()

    # IMPORTANT — get full column names AFTER preprocessing
    try:
        feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    except:
        # fallback
        feature_names = np.array([f"feature_{i}" for i in range(len(importances_mean))])

    # Sort labels the same way as importances
    sorted_names = feature_names[sorted_idx]

    # FIX: y_pos must match the FULL feature count
    y_pos = np.arange(len(importances_mean))

    plt.figure(figsize=(10, 6))
    plt.barh(y_pos, importances_mean[sorted_idx])
    plt.yticks(y_pos, sorted_names)
    plt.xlabel("Mean Permutation Importance")
    plt.title("Permutation Importance")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Permutation importance plot saved → {save_path}")
    return result


def pdp_and_ice(pipeline, X_train, features):
    # features: list of feature names or tuples for 2d pdp
    # Use PartialDependenceDisplay.from_estimator
    for feat in features:
        display = PartialDependenceDisplay.from_estimator(
            pipeline, X_train, features=[feat], kind='both', subsample=500, random_state=0
        )
        # Save figure
        fname = f"pdp_{feat if isinstance(feat, str) else '_'.join(feat)}.png"
        out_path = os.path.join(FIG_DIR, fname)
        display.figure_.set_size_inches(7,5)
        display.figure_.tight_layout()
        display.figure_.savefig(out_path, dpi=150)
        plt.close(display.figure_)
        print(f"Wrote {out_path}")

def pdp_bmi_ice_overlay(pipeline, X_train, feature='bmi'):
    # Make a PDP + ICE overlay for one feature with denser lines to show heterogeneity
    display = PartialDependenceDisplay.from_estimator(
        pipeline, X_train, features=[feature], kind='both', subsample=1000, random_state=0
    )
    out_path = os.path.join(FIG_DIR, f"pdp_{feature}_ice.png")
    display.figure_.set_size_inches(7,5)
    display.figure_.tight_layout()
    display.figure_.savefig(out_path, dpi=150)
    plt.close(display.figure_)
    print(f"Wrote {out_path}")

if __name__ == "__main__":
    from data_load import load_and_split
    X_train, X_test, y_train, y_test = load_and_split()
    pipeline = load_model()
    print("Computing permutation importance...")
    perm_summary = permutation_importance_plot(pipeline, X_test, y_test)
    print("Permutation summary (top 5):", perm_summary[:5])
    print("Making PDPs and ICE...")
    pdp_and_ice(pipeline, X_train, features=['age', 'bmi', 'glucose'])
    pdp_bmi_ice_overlay(pipeline, X_train, feature='bmi')

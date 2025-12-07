"""
evaluate.py
Compute classification metrics and save an ROC curve. Also prints calibration note.
"""

import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_fscore_support, accuracy_score
from joblib import load

ROOT_DIR = os.path.join(os.path.dirname(__file__), '..')
FIG_DIR = os.path.join(ROOT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
MODEL_PATH = os.path.join(ROOT_DIR, 'models', 'estimator.joblib')

def evaluate_and_save(pipeline, X_test, y_test):
    proba = pipeline.predict_proba(X_test)[:,1]
    preds = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)
    acc = accuracy_score(y_test, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average='binary', zero_division=0)

    print(f"ROC-AUC: {auc:.3f}")
    print(f"Accuracy: {acc:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0,1],[0,1],'--', linewidth=0.7)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (test set)")
    plt.legend(loc='lower right')
    out_path = os.path.join(FIG_DIR, 'roc_curve.png')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Wrote {out_path}")

    # Simple calibration note (no spline): check mean predicted vs observed by deciles
    import pandas as pd
    df = pd.DataFrame({'proba': proba, 'y': y_test})
    df['decile'] = pd.qcut(df['proba'], 10, duplicates='drop')
    calib = df.groupby('decile').agg(mean_pred=('proba','mean'), observed=('y','mean')).reset_index()
    print("\nCalibration by predicted-probability decile (mean_pred, observed):")
    print(calib[['mean_pred','observed']].round(3))

    return {'auc': auc, 'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1}

if __name__ == "__main__":
    from data_load import load_and_split
    from joblib import load
    X_train, X_test, y_train, y_test = load_and_split()
    pipeline = load(MODEL_PATH)
    evaluate_and_save(pipeline, X_test, y_test)

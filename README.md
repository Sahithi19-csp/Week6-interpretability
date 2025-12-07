# Interpreting Complex Machine Learning Models in Healthcare

## Project Overview

This repository contains Python scripts for analyzing and interpreting a Gradient Boosting Machine (GBM) model applied to a healthcare dataset for breast cancer risk prediction. The focus is on making model predictions transparent to clinicians using **Partial Dependence Plots (PDP)**, **Individual Conditional Expectation (ICE)** curves, **Permutation Feature Importance**, and **ROC analysis**.

The goal is to provide **actionable, stakeholder-ready insights** without requiring clinicians to understand the underlying ML algorithms.

---

## Dataset

- **Source**: [UCI Breast Cancer Wisconsin (Diagnostic) Dataset](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29) or [Kaggle version](https://www.kaggle.com/uciml/breast-cancer-wisconsin-data)
- **Description**: Tabular dataset with clinical features for predicting breast cancer diagnosis.
- **De-identification**: All patient identifiers are removed.
- **Preprocessing**: Missing values imputed, categorical features one-hot encoded, numerical features standardized.

---

## Repository Structure

```
cst600-week06-interpretability/
│
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── main.py               # Main script to run pipeline, training, and interpretability
│   ├── data_load.py          # Load and split the dataset
│   ├── model_train.py        # Build and train the Gradient Boosting model
│   ├── interpret.py          # Generate PDP, ICE, permutation importance, and ROC curves
│   └── evaluate.py           # Compute model metrics and save results
├── figures/                  # Saved visualizations for slides
├── data/
│   └── raw/                  # Original dataset files (if allowed)
└── ppt/                      # PowerPoint slides and notes
```

---

## Environment Setup

1. Clone this repository:

```bash
git clone https://github.com/yourusername/cst600-week06-interpretability.git
cd cst600-week06-interpretability
```

2. Create a virtual environment and activate it:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

3. Install required libraries:

```bash
pip install -r requirements.txt
```

4. Optional (for advanced interpretability):

```bash
pip install xgboost shap
```

---

## Usage

1. Run the main pipeline:

```bash
python src/main.py
```

This script performs:

- Data loading and preprocessing
- Model training with Gradient Boosting Machine
- Generation of interpretability analyses:

  - PDP (global trends)
  - ICE (individual patient effects)
  - Permutation feature importance
  - ROC curve evaluation

2. Output:

- Figures saved in `figures/` folder
- Model evaluation metrics printed to console
- Visualizations can be directly used in stakeholder presentations (`ppt/`)

---

## Methodology

1. **Data Preprocessing**

   - Split into training and test sets (stratified)
   - Standardize numerical features
   - Encode categorical features using one-hot encoding
   - Avoid data leakage by fitting transforms on training data only

2. **Model Training**

   - Gradient Boosting Machine (GBM) via scikit-learn
   - Hyperparameters: `n_estimators=100`, `max_depth=3`, `learning_rate=0.1`
   - Pipeline ensures reproducibility and prevents leakage

3. **Interpretability Techniques**

   - **Partial Dependence Plot (PDP)**: Shows average effect of a feature on prediction
   - **Individual Conditional Expectation (ICE)**: Reveals patient-specific variation
   - **Permutation Importance**: Quantifies feature contribution
   - **ROC Curve**: Measures classifier discrimination and reliability

4. **Stakeholder Evaluation**

   - Each figure accompanied by actionable insight for clinicians
   - Highlights thresholds, risk escalation points, and subgroup heterogeneity

---

## Key Results

- Age and glucose are the most influential features (permutation importance)
- PDP shows risk increases with age and high glucose
- ICE reveals patient-level variability in risk
- ROC AUC demonstrates strong model discrimination (0.93+)
- Clinicians can use thresholds from PDP/ICE for intervention planning

**Figures generated**:

- `pdp_age.png`
- `pdp_ice.png`
- `pdp_glucose.png`
- `permutation_importance.png`
- `roc_curve.png`

---

## Future Work

- Explore SHAP values or ALE plots for deeper feature interaction understanding
- Evaluate model fairness and potential biases
- Deploy interpretability dashboards for clinical use

---

## References

1. Breiman, L. (2001). _Random forests_. Machine Learning, 45(1), 5–32. [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
2. Friedman, J. H. (2001). _Greedy function approximation: A gradient boosting machine_. Annals of Statistics, 29(5), 1189–1232. [https://doi.org/10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
3. Molnar, C. (2020). _Interpretable Machine Learning: A Guide for Making Black Box Models Explainable_ (2nd ed.). [https://christophm.github.io/interpretable-ml-book/](https://christophm.github.io/interpretable-ml-book/)
4. Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). _Peeking inside the black box: Visualizing statistical learning with plots of individual conditional expectation_. Journal of Computational and Graphical Statistics, 24(1), 44–65. [https://doi.org/10.1080/10618600.2014.907095](https://doi.org/10.1080/10618600.2014.907095)
5. Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). _Bias in random forest variable importance measures: Illustrations, sources and a solution_. BMC Bioinformatics, 8, 25. [https://doi.org/10.1186/1471-2105-8-25](https://doi.org/10.1186/1471-2105-8-25)
6. Fawcett, T. (2006). _An introduction to ROC analysis_. Pattern Recognition Letters, 27(8), 861–874. [https://doi.org/10.1016/j.patrec.2005.10.010](https://doi.org/10.1016/j.patrec.2005.10.010)
7. UCI Machine Learning Repository. (n.d.). _Breast cancer datasets_. Retrieved December 7, 2025, from [https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29)
8. Kaggle. (n.d.). _Breast Cancer Wisconsin (Diagnostic) Data Set_. Retrieved December 7, 2025, from [https://www.kaggle.com/uciml/breast-cancer-wisconsin-data](https://www.kaggle.com/uciml/breast-cancer-wisconsin-data)

---

## License

This project is for **educational purposes** as part of CST 600. All data used is de-identified and publicly available.

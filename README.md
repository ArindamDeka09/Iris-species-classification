# Iris Species Classification — Supervised ML Benchmark

A supervised machine learning assignment and interactive Streamlit UI for automating botanical Iris species identification (**K-Nearest Neighbours**, **Logistic Regression**, and **Gaussian Naive Bayes**) on `Iris.csv`.

## 1. Problem Formulation & Dataset Architecture

Botanists traditionally classify Iris specimens by measuring sepal and petal dimensions manually—a workflow that is slow, error-prone, and difficult to scale. This project compares three classification paradigms on `Iris.csv`:

- **Dataset scope:** 150 rows, 6 columns (`Id`, `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`, `Species`), 0 missing values, 0 duplicates, and exact class balance (50 each of `Iris-setosa`, `Iris-versicolor`, and `Iris-virginica`).
- **Feature hygiene:** `Id` is dropped before modeling so row ordering cannot act as an unintended label shortcut.
- **Assignment evaluation constraint:** Follows the assignment's degraded-data stress test—training on a stratified 50% split (75 samples, `random_state=42`) and evaluating across all 150 rows—paired with a 5-fold stratified cross-validation check for leak-free generalization context.

## 2. Core Machine Learning Concepts Applied

- **Leak-free preprocessing:** For scale-sensitive classifiers (**KNN** with $k=5$ and **Logistic Regression**), `StandardScaler` is enclosed inside a scikit-learn `Pipeline` so normalization statistics are computed strictly on training folds.
- **Model families contrasted:**
  - **K-Nearest Neighbours (KNN):** Non-parametric distance-based classifier sensitive to feature scaling and local neighborhood density.
  - **Logistic Regression:** Discriminative linear classifier estimating class probabilities via softmax/log-odds boundaries.
  - **Gaussian Naive Bayes:** Generative probabilistic classifier assuming conditional feature normality within each class.
- **Train/test overlap awareness:** Because the 50% train / 100% evaluation protocol re-scores training samples, 5-fold stratified cross-validation (`f1_macro`) is reported alongside the assignment metric to separate memorization from out-of-fold generalization.

## 3. Model Evaluation & Error Analysis

| Model | Full-150 Accuracy | Macro F1 | 5-Fold CV Macro F1 |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Scaled) | 0.9600 | 0.9600 | $0.9532 \pm 0.0453$ |
| Gaussian Naive Bayes | 0.9600 | 0.9600 | $0.9465 \pm 0.0401$ |
| KNN (k=5, Scaled) | 0.9600 | 0.9599 | $0.9733 \pm 0.0250$ |

- **Error pattern:** `Iris-setosa` is completely separable across all three models. Remaining misclassifications (6 of 150 rows per model) occur strictly on the boundary between `Iris-versicolor` and `Iris-virginica`.
- **Future improvements:** Add a strictly held-out test split outside the assignment stress test, tune $k$ and regularization strength $C$ via nested CV, and benchmark tree/margin baselines on noisier, imbalanced botanical datasets.

## 4. Repository Structure & Quickstart

```text
Iris-species-classification/
├── app.py                              # Interactive Streamlit UI (presets, consensus, petal scatter)
├── Iris.csv                            # Source 150-row dataset
├── iris_predictions_comparison.csv     # Exported predictions across all three classifiers
├── iris_species_classification.ipynb   # EDA, 50/100 benchmark, 5-fold CV, and conclusions
└── requirements.txt                    # Pinned runtime dependencies
```

```bash
git clone [https://github.com/ArindamDeka09/Iris-species-classification.git](https://github.com/ArindamDeka09/Iris-species-classification.git)
cd Iris-species-classification
pip install -r requirements.txt
streamlit run app.py
```

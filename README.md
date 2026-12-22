# Iris Species Classification — Supervised ML Benchmark

## 1. Problem Formulation & Dataset Architecture
Automated botanical classification of `Iris.csv` (150 rows, 6 columns: `Id`, `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`, `Species`; 0 missing values, 0 duplicates, 50 samples per species)[cite: 14, 15]. The `Id` column is excluded from features so row order cannot leak class labels.

## 2. Core Machine Learning Concepts Applied
- **50/100 Assignment Stress Test:** Trains on a stratified 50% split (`random_state=42`) and evaluates across all 150 rows to match the assignment's degraded-data check[cite: 15].
- **Leak-Free Scaling:** `StandardScaler` is fitted inside `Pipeline` objects for **KNN** (`n_neighbors=5`) and **Logistic Regression**, alongside **Gaussian Naive Bayes**.
- **Generalization Check:** Pairs the 50/100 evaluation with 5-fold stratified cross-validation (`f1_macro`).

## 3. Model Evaluation & Error Analysis
| Model | Full-150 Accuracy | Macro F1 | 5-Fold CV Macro F1 |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Scaled) | 0.9600 | 0.9600 | 0.9532 +/- 0.0453 |
| Gaussian Naive Bayes | 0.9600 | 0.9600 | 0.9465 +/- 0.0401 |
| KNN (k=5, Scaled) | 0.9600 | 0.9599 | 0.9733 +/- 0.0250 |

`Iris-setosa` separates cleanly, while minor boundary overlap between `Iris-versicolor` and `Iris-virginica` accounts for the remaining errors.

## 4. Repository Structure & Quickstart
- `iris_species_classification.ipynb` — EDA, 50/100 benchmark, 5-fold CV check, and conclusion
- `app.py` — Streamlit UI for interactive species prediction and comparison
- `Iris.csv` — Source dataset
- `iris_predictions_comparison.csv` — Exported predictions across all three models
- `requirements.txt` — Runtime dependencies

```bash
git clone [https://github.com/ArindamDeka09/iris-species-classification.git](https://github.com/ArindamDeka09/iris-species-classification.git)
cd iris-species-classification
pip install -r requirements.txt
streamlit run app.py
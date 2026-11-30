# Insurance Smoker Prediction

Predict whether an insurance customer is a smoker with logistic regression. The model reaches 96.6% test accuracy and a ROC-AUC of 0.992.

<p align="center">
  <img src="images/roc-curve.png" alt="ROC curve of the logistic regression model" width="600">
</p>
## Overview

The data is a medical insurance dataset with 1,338 customers and 7 columns: age, sex, BMI, number of children, smoker, region and insurance charges. There are no missing values. The target is `smoker` (274 smokers, 1,064 non-smokers). The project builds a scikit-learn pipeline with scaling, one-hot encoding and logistic regression, then studies how the decision threshold changes precision and recall.

## Results

Test set: 268 customers (20% stratified split, `random_state=42`), default threshold 0.5.

| Metric | Value |
|---|---|
| Accuracy | 0.966 |
| Precision (smoker) | 0.911 |
| Recall (smoker) | 0.927 |
| ROC-AUC | 0.992 |

Confusion matrix: 208 true negatives, 5 false positives, 4 false negatives, 51 true positives.

Threshold tuning:

| Threshold | Precision | Recall |
|---|---|---|
| 0.3 | 0.887 | 1.000 |
| 0.4 | 0.917 | 1.000 |
| 0.5 | 0.911 | 0.927 |
| 0.6 | 0.915 | 0.782 |
| 0.7 | 0.923 | 0.655 |

A threshold of 0.4 finds all 55 smokers in the test set and keeps precision at 0.917. A higher threshold makes the model stricter, so recall drops.

Limitation: the `charges` column is an input feature, and smokers pay much higher charges. Most of the predictive power comes from this one column, so the model is useful only when the charges are already known.

## Approach

- Convert `smoker` to a binary target (yes = 1, no = 0) and use the other six columns as features.
- Standardize numerical features (`age`, `bmi`, `children`, `charges`) with `StandardScaler`.
- One-hot encode categorical features (`sex`, `region`) with `OneHotEncoder(drop="first")`.
- Train `LogisticRegression` inside a scikit-learn `Pipeline`.
- Evaluate with accuracy, precision, recall, ROC-AUC, a classification report and a confusion matrix.
- Compare decision thresholds from 0.3 to 0.7 and plot the ROC curve.

<p align="center">
  <img src="images/confusion-matrix.png" alt="Confusion matrix" width="600">
</p>
## Project structure

```
.
├── data/
│   └── insurance.csv
├── images/
│   ├── confusion-matrix.png
│   └── roc-curve.png
├── notebooks/
│   └── insurance-smoker-prediction.ipynb
├── LICENSE
├── README.md
└── requirements.txt
```

## Run locally

```bash
git clone https://github.com/anuragduttaind/smoker-prediction.git
cd smoker-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/insurance-smoker-prediction.ipynb
```

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter

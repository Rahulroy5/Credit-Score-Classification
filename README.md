# Credit Score Classification

End-to-end ML pipeline classifying individuals into credit score categories
(Poor / Standard / Good) using 100K+ records. Covers the full workflow: EDA,
data cleaning, preprocessing, model training, hyperparameter tuning, and
feature importance analysis.

**Best model: Random Forest — 91.94% accuracy**

---

## Problem

Banks and lenders make credit decisions at scale. A reliable automated classifier
reduces manual review time and catches patterns human reviewers miss across large
datasets. This project builds and evaluates that classifier from raw data to
optimized model.

---

## Pipeline

```
Raw data (100K+ records)
    │
    ▼
EDA (32K subset)         →  distributions, correlations, class balance
    │
    ▼
Data Cleaning            →  missing values, outliers, type correction
    │
    ▼
Preprocessing            →  encoding, scaling, train/test split
    │
    ▼
Model Training           →  Random Forest, KNN
    │
    ▼
Hyperparameter Tuning    →  GridSearchCV
    │
    ▼
Evaluation               →  accuracy, feature importance, confusion matrix
```

---

## Results

| Model         | Accuracy    | Notes                              |
|---------------|-------------|------------------------------------|
| Random Forest | **91.94%**  | Best performer after tuning        |
| KNN           | Baseline    | Lower accuracy, higher sensitivity |

**Top predictive features:** Outstanding Debt, Credit Utilization Ratio,
Payment History, Credit Mix

---

## Tech Stack

| Tool                  | Purpose                                          |
|-----------------------|--------------------------------------------------|
| Python, Pandas, NumPy | Data manipulation and cleaning                   |
| Scikit-learn          | Random Forest, KNN, GridSearchCV, metrics        |
| Matplotlib, Seaborn   | EDA plots, confusion matrix, feature importance  |
| Jupyter Notebook      | Full reproducible pipeline                       |

---

## Project Structure

```
Credit-Score-Classification/
├── Credit Risk EDA/
│   └── eda.ipynb                          # EDA on 32K-row dataset
├── Credit Score Preprocessing and Prediction/
│   └── preprocessing_and_prediction.ipynb # Full pipeline on 100K rows
└── README.md
```

---

## What I Learned

Feature importance from Random Forest revealed that payment behaviour variables
outweigh raw debt amounts — a person with high debt but consistent payments scores
better than one with low debt and missed payments. This matches real credit risk
intuition and validated that the model learned economically meaningful patterns,
not just surface correlations.

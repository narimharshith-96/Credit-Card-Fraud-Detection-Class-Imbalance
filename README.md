# Credit Card Fraud Detection with Plausibility-Filtered Oversampling

## About the project

This is a group project on credit card fraud detection with highly imbalanced data. We compared standard oversampling methods with a simple neighbourhood-based filter intended to remove synthetic fraud samples that appear in majority-class regions.

The work is organized into two phases:

- **Phase 1:** Compare the original imbalanced training data, SMOTE, and ADASYN with Logistic Regression, Random Forest, and XGBoost.
- **Phase 2:** Implement NF-SMOTE and NF-ADASYN by filtering generated synthetic samples according to the class composition of their nearest neighbours in the original training data.

The goal was not just to increase recall, but to study the effect of synthetic samples on precision, F1-score, and precision-recall performance.

## Methods

### Phase 1 — Baseline comparison

We trained Logistic Regression, Random Forest, and XGBoost using:
- Original training data (no resampling)
- SMOTE
- ADASYN

All approaches were evaluated on the same held-out test split.

### Phase 2 — Neighbourhood-filtered oversampling

We added a `PlausibilityFilteredSampler` wrapper around the standard SMOTE and ADASYN samplers.

After synthetic samples are generated, the filter checks each synthetic sample against its `k=5` nearest neighbours in the original, pre-resampling training data. A synthetic sample is retained when at least 60% of those neighbours belong to the minority class. Original training samples are retained.

The filtered methods are named **NF-SMOTE** and **NF-ADASYN** in the notebooks and report.

## Dataset

We used the ULB Credit Card Fraud Detection dataset:
- 284,807 transactions
- 492 fraud transactions
- 28 PCA-transformed input features (`V1`–`V28`), plus `Time` and `Amount`
- Fraud prevalence of approximately 0.172%

The dataset itself is not included in this repository. Download it from its original source and follow its terms. The notebooks currently use a Kaggle-style path in the data-loading cell; update `DATA_PATH` to match your own environment.

## Experimental setup

- Stratified 80/20 train/test split
- `random_state=42`
- `Time` and `Amount` are standardized using training-set statistics
- Classifiers: Logistic Regression, Random Forest, and XGBoost
- Metrics: Precision, Recall, F1-score, ROC-AUC, and AUPRC (Average Precision)

Accuracy is not used as the main comparison metric because the class distribution is extremely imbalanced.

## Selected results from our experiments

The following values are reproduced from the project report's held-out test-set tables. They are experimental results for this specific split and configuration, not a claim of production or state-of-the-art performance.

| Method | Classifier | Precision | Recall | F1-score | AUPRC |
|---|---|---:|---:|---:|---:|
| Original | Logistic Regression | 0.829 | 0.643 | 0.724 | 0.743 |
| SMOTE | Logistic Regression | 0.058 | 0.918 | 0.109 | 0.725 |
| ADASYN | Logistic Regression | 0.018 | 0.918 | 0.035 | 0.730 |
| NF-SMOTE | Logistic Regression | 0.403 | 0.867 | 0.550 | 0.706 |
| NF-ADASYN | Logistic Regression | 0.354 | 0.867 | 0.503 | 0.693 |
| NF-SMOTE | Random Forest | 0.943 | 0.847 | 0.892 | 0.876 |
| NF-ADASYN | Random Forest | 0.931 | 0.827 | 0.876 | 0.882 |

The results show that standard oversampling increased Logistic Regression recall but sharply reduced precision in our run. The neighbourhood filter recovered some of that precision. Its effect differed by classifier, which is why we compare multiple metrics rather than accuracy alone.

## Repository contents

```text
.
├── notebooks/
│   ├── Phase1_SMOTE_ADASYN_Comparison.ipynb
│   └── Phase2_NF_SMOTE_NF_ADASYN.ipynb
├── report/
│   ├── CreditCardFraudDetection_Report.pdf
│   ├── report.tex
│   └── IEEEtran.cls
├── results/
│   └── figures/
│       ├── methodology_diagram.png
│       ├── phase1_f1_auprc_real.png
│       ├── phase1_precision_collapse.png
│       ├── phase1_vs_phase2_barplot_real.png
│       ├── xgb_training_curves_phase1_real.png
│       ├── xgb_training_curves_phase2_real.png
│       └── janio_baseline_scores_real.png
├── requirements.txt
└── .gitignore
```

## How to run

The notebooks were prepared for a Kaggle environment.

1. Clone or download this repository.
2. Install the packages listed in `requirements.txt`.
3. Download the ULB Credit Card Fraud Detection dataset from its original source.
4. Attach the CSV to Kaggle, or update the `DATA_PATH` variable in each notebook for your local environment.
5. Run `Phase1_SMOTE_ADASYN_Comparison.ipynb`.
6. Run `Phase2_NF_SMOTE_NF_ADASYN.ipynb`.

Run Phase 1 before Phase 2 so you can compare the baseline methods with the filtered methods. The Phase 2 notebook also contains the Phase 1 result values used in its comparison table.

## Team

This project was completed as a group project at the Indian Institute of Information Technology Allahabad.

- Banoth Goutham
- Narim Harshith
- Gangireddy Surendra Reddy

## Report

The `report/` directory contains the compiled report and its LaTeX source. The report figures are stored in `results/figures/`.

To rebuild the report, use a LaTeX installation with the packages required by `IEEEtran`, then run `pdflatex report.tex` twice from the `report/` directory.

## References

The full references are included in the report. They include the original SMOTE and ADASYN papers, the ULB dataset paper, scikit-learn, imbalanced-learn, XGBoost, and the related plausibility-filtering work.

## Notes

- The dataset is not redistributed in this repository.
- The original Bachmann Kaggle notebook was used as a reference during the project and is not included as our own implementation.
- This is an academic experimental project. Results depend on the split, preprocessing, sampler settings, classifier configuration, and evaluation setup.

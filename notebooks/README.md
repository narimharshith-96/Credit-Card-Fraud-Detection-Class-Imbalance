# Notebooks

Run the notebooks in this order:

1. `Phase1_SMOTE_ADASYN_Comparison.ipynb` — original data vs. SMOTE vs. ADASYN.
2. `Phase2_NF_SMOTE_NF_ADASYN.ipynb` — neighbourhood-filtered variants.

Both notebooks load the credit-card dataset through a `DATA_PATH` variable near the start. Update that path for your Kaggle or local environment before running. Phase 2 uses Phase 1 result values in its comparison section.

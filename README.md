# Adaptive & Explainable Credit Card Fraud Detection: Comparative ML & Hybrid Study

MSc Artificial Intelligence and Data Analytics dissertation prototype and manuscript evaluating supervised, unsupervised, generative augmentation (`WGAN-GP`), and reinforcement learning (`DQN` / `PPO`) approaches on highly imbalanced credit card transaction data.

## Repository Contents

- `docs/final_dissertation_draft.docx` — MSc dissertation draft.
- `notebooks/fraud_detection_experiments.ipynb` — Data preprocessing, model training, evaluation, and `SHAP` explainability notebook.

## Dataset & Methodology Summary

- **Dataset:** Public Kaggle Credit Card Fraud Detection dataset (`dataset_creditcard.csv`: 284,807 initial transactions; 283,726 legitimate and 473 fraudulent after deduplicating 1,081 rows, ~0.17% fraud rate).
- **Features & Preprocessing:** PCA components (`V1`–`V28`), `Time`, and `Amount`, with engineered features (`Amount_Log` and cyclical hour-of-day encodings) and leakage-safe scaling/resampling fit on training splits.
- **Models Compared:**
  - **XGBoost + BorderlineSMOTE:** Tuned gradient boosting baseline (`RandomizedSearchCV` on AUPRC), achieving top performance (AUPRC ~0.82 / 0.8174, F1 ~0.84, MCC ~0.81–0.84).
  - **Isolation Forest:** Unsupervised baseline (AUPRC ~0.2552, F1 ~0.32).
  - **WGAN-GP + DQN:** Generative synthetic minority augmentation paired with a reinforcement learning agent using an asymmetric reward structure (`TP: +10`, `FN: -100`, `FP: -1`, `TN: +0.1`).
  - **Extensions:** `WGAN-GP` + `MLP` neural network and exploratory `PPO`.
- **Explainability:** `SHAP` global feature importance and local prediction explanations.

## Usage Notes

- Designed to run in **Google Colab** or a local Python environment with standard data science, gradient boosting, deep learning, and `SHAP` libraries.
- Provide `dataset_creditcard.csv` separately (not committed to the repo) and update the dataset path if running outside Colab.

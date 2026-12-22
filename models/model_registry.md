# Model registry

| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | Untuned Random Forest | `{'n_estimators': 80, 'min_samples_leaf': 2, 'class_weight': 'balanced', 'random_state': 42}` | 0.7644 | 0.2991 | 2026-12-22 |
| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | Logistic Regression | `{'C': 1.0, 'effective_penalty': 'L2 (default)', 'solver': 'lbfgs', 'class_weight': 'balanced', 'max_iter': 2000}` | 0.7956 | 0.3620 | 2026-12-22 |

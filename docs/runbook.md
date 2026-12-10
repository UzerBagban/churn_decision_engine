# Operations Runbook

## Drift Thresholds
- **PSI < 0.10:** Healthy.
- **0.10 <= PSI <= 0.25:** Warning; inspect top drifting features via `src/monitoring/drift.py`.
- **PSI > 0.25 or KS p-value < 0.01:** Alert; trigger retraining pipeline and validate against latest temporal holdout.

## Retraining & Rollback
1. Run `python -m src.main --train` to produce a candidate artifact and `docs/models/model_evaluation_report.json`.
2. Promote only if ROC-AUC > 0.85, F1 > 0.80, and calibration Brier score does not regress.
3. To roll back, point `MODEL_DIR` / registry pointer to the previous `models/*.joblib` version and restart the API pods.

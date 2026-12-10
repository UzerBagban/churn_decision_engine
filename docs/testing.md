# Testing Strategy

1. **Smoke Tests (`tests/test_smoke.py`):** Config loading, DB initialization, module imports.
2. **Temporal Leakage (`tests/test_temporal_leakage.py`):** Verify strict `observation <= anchor_date < buffer < horizon` boundaries and fold-only preprocessing/resampling.
3. **Feature & Model Gates (`tests/test_features.py`, `tests/test_models.py`):** Verify RFM/velocity formulas, calibration bounds, ROC-AUC > 0.85, F1 > 0.80.
4. **Explainability (`tests/test_explainability.py`):** Verify `xgboost` + `shap.TreeExplainer` compatibility, sub-second latency, and immutable feature locks in counterfactuals.
5. **API & Strategy (`tests/test_api.py`, `tests/test_strategy.py`):** FastAPI `TestClient` with `_FakeRedisClient` for `HybridCache` and ROI prioritization math.

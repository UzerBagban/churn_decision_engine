# System Architecture

## 1. Canonical Stack Defaults
- **Language & Runtime:** Python 3.11+
- **API Serving:** FastAPI + Uvicorn (`create_app()` factory with `lifespan` singleton initialization)
- **Primary ML Model:** `XGBClassifier` (`scale_pos_weight` for imbalance) wrapped in `CalibratedClassifierCV`
- **Baseline Model:** `LogisticRegression` (calibrated probability baseline)
- **Real-Time Explainability:** `shap.TreeExplainer(..., feature_perturbation="tree_path_dependent")` initialized once in `lifespan`
- **Batch Counterfactuals:** `dice-ml` with immutable firmographic locks (`industry`, `tenure_days`, `plan_tier`)
- **Cache:** `HybridCache` — Redis when `REDIS_URL` is configured, thread-safe in-memory TTL fallback otherwise

## 2. Storage Separation (Local-First vs. Staging/Prod)
| Concern | Local Dev / CI (`DB_DIALECT=sqlite`) | Staging / Production |
| --- | --- | --- |
| **OLTP State** (accounts, contracts/ARR, predictions, save plays, audit) | SQLite (`./data/churn_engine.db`) | PostgreSQL (`sqlalchemy[asyncio]` + `asyncpg` + `alembic`) |
| **Telemetry & Rollups** (events, RFM, 7d/30d/90d velocity) | SQLite / Pandas | ClickHouse (`MergeTree` raw events + `AggregatingMergeTree` MVs) |

## 3. Temporal Leakage Guardrail
Every training and evaluation sample is anchored on a discrete `anchor_date`:
```text
[Observation Window: 90d] ---> [Buffer / Lead-time Gap: 14d] ---> [Prediction Horizon: 60d]
```
- Features are computed strictly from events `<= anchor_date`.
- Churn label is `1` if cancellation/non-renewal occurs within `(anchor_date + buffer_days, anchor_date + buffer_days + horizon_days]`.
- Cross-validation uses expanding/rolling walk-forward temporal splits; any resampling/imputation happens strictly inside each training fold.

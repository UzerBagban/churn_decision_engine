# Implementation Plan

## Phase 1: Foundation & Local-First Data Infrastructure
- [x] Lock canonical defaults (Python 3.11+, FastAPI, SQLite dev / Postgres+ClickHouse prod, `HybridCache`)
- [x] Author `docs/architecture.md`, `docs/db_skeleton.md`, `docs/feature_catalog.md`
- [ ] Implement synthetic B2B SaaS data generator (`src/data/generator.py`) and seed `./data/churn_engine.db`
- [ ] Complete ClickHouse `MergeTree` + `AggregatingMergeTree` migrations & Postgres Alembic revisions

## Phase 2: Feature Engineering, Modeling & Explainability
- [ ] Implement RFM + 7d/30d/90d velocity & adoption curve calculations (`src/features/rfm_velocity.py`)
- [ ] Enforce anchor-date temporal splitting (`src/features/temporal_split.py`)
- [ ] Train calibrated `LogisticRegression` baseline and `XGBoost` (`scale_pos_weight` + Optuna + `CalibratedClassifierCV`)
- [ ] Integrate `TreeExplainer(tree_path_dependent)` for real-time API and `dice-ml` for batch counterfactuals
- [ ] Gate completion on ROC-AUC > 0.85, F1 > 0.80, and zero temporal leakage

## Phase 3: Save Strategy Engine & API
- [ ] Implement Expected Save Value prioritization & playbook mapping (`src/strategy/save_engine.py`)
- [ ] Wire FastAPI endpoints (`/api/health`, `/api/customers`, `/api/predict`, `/api/explain`, `/api/strategies`, `/api/model-evaluation`)
- [ ] Add `HybridCache` (Redis + in-memory TTL fallback)

## Phase 4: Monitoring, Reporting & Deployment
- [ ] Add `evidently` / PSI+KS drift checks (`src/monitoring/drift.py`)
- [ ] Finalize Dockerfiles, `docker-compose.yml`, and Kubernetes manifests

# Customer Retention & Churn Decision Engine with Explainable AI

B2B SaaS churn prediction, TreeSHAP explainability, actionable counterfactual recourse, and ROI-driven save strategy engine.

## Quick Start (Local-First)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment:**
   ```bash
   cp .env.example .env
   ```
   Defaults to `DB_DIALECT=sqlite` (`./data/churn_engine.db`) and an in-memory TTL cache fallback when `REDIS_URL` is empty.
3. **Run CLI pipeline:**
   ```bash
   python -m src.main --help
   ```
4. **Run API server:**
   ```bash
   uvicorn src.api.app:create_app --factory --reload
   ```
5. **Run tests:**
   ```bash
   pytest
   ```

## Documentation
- [Technical Specification](churn_decision_engine_spec.md)
- [Architecture](docs/architecture.md)
- [Database Skeleton & DDL](docs/db_skeleton.md)
- [Feature Catalog](docs/feature_catalog.md)
- [Implementation Plan](docs/plan.md)
- [Testing Strategy](docs/testing.md)
- [Security & Governance](docs/security.md)
- [Operations Runbook](docs/runbook.md)

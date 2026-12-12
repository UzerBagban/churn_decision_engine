"""FastAPI route definitions under /api."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Any, Mapping

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from src.api.schemas import (
    CacheInvalidateRequest,
    CacheInvalidateResponse,
    CounterfactualOption,
    CustomersResponse,
    CustomerSummary,
    ExplainRequest,
    ExplainResponse,
    OutreachDispatchRequest,
    OutreachDispatchResponse,
    PredictRequest,
    PredictResponse,
    PrioritizeStrategiesRequest,
    ShapDriver,
    StrategiesResponse,
    StrategyItem,
)
from src.data.db import query_sqlite
from src.explainability.counterfactuals import (
    IMMUTABLE_FEATURES,
    build_actionable_features_list,
    generate_counterfactual_stub,
)
from src.features.rfm_velocity import CANONICAL_FEATURES
from src.models.predictor import classify_risk_tier
from src.models.registry import list_model_artifacts, load_model_metadata
from src.strategy.outreach import dispatch_batch_outreach, dispatch_outreach, list_save_plays
from src.strategy.save_engine import (
    compute_expected_save_value,
    persist_save_plays,
    prioritize_save_plays,
    select_playbook_with_rationale,
)

router = APIRouter(prefix="/api")


def _require_api_auth(request: Request) -> None:
    """Enforce X-API-Key or Bearer token on mutating routes when API_AUTH_KEY is configured or in production."""
    cfg = request.app.state.config
    expected = str(getattr(cfg, "api_auth_key", "") or "")
    if not expected:
        if str(getattr(cfg, "app_env", "")).lower() == "production":
            raise HTTPException(status_code=503, detail="Server misconfigured: API_AUTH_KEY required in production")
        return
    api_key = request.headers.get("x-api-key", "")
    auth_header = request.headers.get("authorization", "")
    bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
    provided = api_key or bearer
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing API key")


def _payload_to_feature_dict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Convert API request fields into canonical model feature dictionary."""
    raw_arr = payload.get("arr_usd")
    if raw_arr is None:
        raw_arr = payload.get("monetary_arr_usd", 0.0)
    arr_val = float(raw_arr if raw_arr is not None else 0.0)
    return {
        "recency_days": float(payload.get("recency_days", 15.0)),
        "frequency_30d": int(payload.get("frequency_30d", 10)),
        "monetary_arr_usd": arr_val,
        "seat_utilization_pct": float(payload.get("seat_utilization_pct", 0.5)),
        "feature_velocity_7d_vs_30d": float(payload.get("feature_velocity_7d_vs_30d", 1.0)),
        "adoption_breadth_pct": float(payload.get("adoption_breadth_pct", 0.5)),
        "support_tickets_30d": int(payload.get("support_tickets_30d", 1)),
        "avg_ticket_sla_hours": float(payload.get("avg_ticket_sla_hours", 8.0)),
        "onboarding_completion_pct": float(payload.get("onboarding_completion_pct", 0.8)),
        "tenure_days": int(payload.get("tenure_days", 180)),
        "plan_tier": str(payload.get("plan_tier", "growth")),
        "industry": str(payload.get("industry", "devtools")),
    }


def _heuristic_score_and_drivers(features: Mapping[str, Any]) -> tuple[float, float, str, list[dict[str, Any]]]:
    """Deterministic fallback scoring and feature contributions when no trained model exists."""
    seat_term = 0.30 * (1.0 - min(float(features["seat_utilization_pct"]), 1.0))
    recency_term = 0.25 * min(float(features["recency_days"]) / 60.0, 1.0)
    onboarding_term = 0.20 * (1.0 - float(features["onboarding_completion_pct"]))
    sla_term = 0.15 * min(float(features["avg_ticket_sla_hours"]) / 48.0, 1.0)
    velocity_term = 0.10 * max(0.0, 1.0 - float(features["feature_velocity_7d_vs_30d"]))

    raw_signal = seat_term + recency_term + onboarding_term + sla_term + velocity_term
    prob = round(min(max(raw_signal, 0.01), 0.99), 4)
    confidence = round(abs(prob - 0.5) * 2.0, 4)
    tier = classify_risk_tier(prob)

    contributions = [
        {
            "feature": "seat_utilization_pct",
            "shap_value": round(seat_term - 0.10, 4),
            "value": round(float(features["seat_utilization_pct"]), 4),
        },
        {
            "feature": "recency_days",
            "shap_value": round(recency_term - 0.08, 4),
            "value": round(float(features["recency_days"]), 4),
        },
        {
            "feature": "onboarding_completion_pct",
            "shap_value": round(onboarding_term - 0.05, 4),
            "value": round(float(features["onboarding_completion_pct"]), 4),
        },
        {
            "feature": "avg_ticket_sla_hours",
            "shap_value": round(sla_term - 0.04, 4),
            "value": round(float(features["avg_ticket_sla_hours"]), 4),
        },
        {
            "feature": "feature_velocity_7d_vs_30d",
            "shap_value": round(velocity_term - 0.03, 4),
            "value": round(float(features["feature_velocity_7d_vs_30d"]), 4),
        },
    ]
    contributions.sort(key=lambda item: abs(float(item["shap_value"])), reverse=True)
    return prob, confidence, tier, contributions


def _score_features(
    request: Request,
    features: Mapping[str, Any],
    top_k: int = 5,
) -> tuple[float, float, str, list[dict[str, Any]], str]:
    """Score one feature dictionary using trained predictor+TreeSHAP or heuristic fallback."""
    predictor = getattr(request.app.state, "predictor", None)
    explainer = getattr(request.app.state, "explainer", None)
    model_version = str(getattr(request.app.state, "model_version", "heuristic_fallback"))

    if predictor is not None:
        pred = predictor.predict_one(dict(features))
        prob = float(pred["churn_probability"])
        confidence = float(pred["confidence_score"])
        tier = str(pred["risk_tier"])
        if explainer is not None:
            drivers = explainer.explain_instance(dict(features), top_k=top_k)
        else:
            _, _, _, drivers = _heuristic_score_and_drivers(features)
            drivers = drivers[:top_k]
        return prob, confidence, tier, drivers, model_version

    prob, confidence, tier, drivers = _heuristic_score_and_drivers(features)
    return prob, confidence, tier, drivers[:top_k], "heuristic_fallback"


def _resolve_account_features_from_db(request: Request, account_id: str) -> dict[str, Any]:
    """Load latest feature vector for account_id from SQLite, raising 404 if missing."""
    from src.api.app import load_latest_features_from_db

    db_path: Path = request.app.state.db_path
    cfg = request.app.state.config
    df = load_latest_features_from_db(
        db_path,
        account_id=account_id,
        observation_days=cfg.observation_window_days,
    )
    if df.empty:
        raise HTTPException(status_code=404, detail=f"Account not found: {account_id}")
    row = df.iloc[0].to_dict()
    row["arr_usd"] = float(row.get("arr_usd", row.get("monetary_arr_usd", 0.0)))
    return _payload_to_feature_dict(row)


def _merge_explain_features(request: Request, payload: ExplainRequest) -> dict[str, Any]:
    """Resolve account features from payload or DB lookup when optional fields are omitted."""
    required_numeric = (
        payload.arr_usd,
        payload.recency_days,
        payload.frequency_30d,
        payload.seat_utilization_pct,
        payload.feature_velocity_7d_vs_30d,
        payload.adoption_breadth_pct,
        payload.support_tickets_30d,
        payload.avg_ticket_sla_hours,
        payload.onboarding_completion_pct,
    )
    if all(val is not None for val in required_numeric):
        return _payload_to_feature_dict(payload.model_dump(exclude_none=True))

    base = _resolve_account_features_from_db(request, payload.account_id)
    overrides = payload.model_dump(exclude_none=True)
    merged = dict(base)
    if "arr_usd" in overrides:
        merged["monetary_arr_usd"] = float(overrides["arr_usd"])
    for key in CANONICAL_FEATURES:
        if key in overrides:
            merged[key] = overrides[key]
    return merged


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Liveness/readiness health endpoint."""
    cfg = request.app.state.config
    cache = request.app.state.cache
    return {
        "status": "ok",
        "app": cfg.app_name,
        "env": cfg.app_env,
        "db_dialect": cfg.db_dialect,
        "model_loaded": getattr(request.app.state, "predictor", None) is not None,
        "model_mode": getattr(request.app.state, "model_mode", "heuristic_fallback"),
        "model_name": getattr(request.app.state, "model_name", None),
        "explainer_ready": getattr(request.app.state, "explainer", None) is not None,
        "cache_backend": getattr(cache, "backend", "memory"),
    }


@router.get("/customers", response_model=CustomersResponse)
def list_customers(
    request: Request,
    status: str | None = None,
    plan_tier: str | None = None,
    industry: str | None = None,
    risk_tier: str | None = None,
    min_arr: float | None = Query(default=None, ge=0.0),
    search: str | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> CustomersResponse:
    """List and filter customer accounts from SQLite enriched with latest risk & save play metadata."""
    db_path: Path = request.app.state.db_path
    if not db_path.exists():
        return CustomersResponse(total=0, limit=limit, offset=offset, customers=[])

    clauses: list[str] = []
    params: list[Any] = []
    if status is not None:
        clauses.append("a.status = ?")
        params.append(status)
    if plan_tier is not None:
        clauses.append("a.plan_tier = ?")
        params.append(plan_tier)
    if industry is not None:
        clauses.append("a.industry = ?")
        params.append(industry)
    if min_arr is not None:
        clauses.append("a.arr_usd >= ?")
        params.append(min_arr)
    if risk_tier is not None:
        clauses.append("lp.risk_tier = ?")
        params.append(risk_tier)
    if search is not None and search.strip():
        clauses.append("(a.account_id LIKE ? OR a.company_name LIKE ?)")
        like_term = f"%{search.strip()}%"
        params.extend([like_term, like_term])

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    base_from = """
        FROM accounts a
        LEFT JOIN (
            SELECT account_id, churn_probability, confidence_score, risk_tier, anchor_date
            FROM (
                SELECT account_id, churn_probability, confidence_score, risk_tier, anchor_date,
                       ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY created_at DESC, prediction_id DESC) AS rn
                FROM churn_predictions
            ) ranked_cp
            WHERE rn = 1
        ) lp ON a.account_id = lp.account_id
        LEFT JOIN (
            SELECT account_id, playbook_name, expected_save_value
            FROM (
                SELECT account_id, playbook_name, expected_save_value,
                       ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY updated_at DESC, play_id DESC) AS rn
                FROM save_plays
            ) ranked_sp
            WHERE rn = 1
        ) ls ON a.account_id = ls.account_id
    """

    count_rows = query_sqlite(
        db_path,
        f"SELECT COUNT(*) AS cnt {base_from}{where_sql};",
        params,
        read_only=True,
    )
    total = int(count_rows[0]["cnt"]) if count_rows else 0

    rows = query_sqlite(
        db_path,
        f"""
        SELECT
            a.account_id,
            a.company_name,
            a.industry,
            a.plan_tier,
            a.arr_usd,
            a.seats_purchased,
            a.tenure_days,
            a.status,
            lp.churn_probability AS latest_churn_probability,
            lp.confidence_score AS latest_confidence_score,
            lp.risk_tier AS risk_tier,
            ls.playbook_name AS recommended_playbook,
            ls.expected_save_value AS expected_save_value_usd,
            lp.anchor_date AS prediction_anchor_date
        {base_from}{where_sql}
        ORDER BY COALESCE(lp.churn_probability, -1.0) DESC, a.arr_usd DESC, a.account_id ASC
        LIMIT ? OFFSET ?;
        """,
        [*params, limit, offset],
        read_only=True,
    )
    customers = [CustomerSummary(**row) for row in rows]
    return CustomersResponse(total=total, limit=limit, offset=offset, customers=customers)


@router.get("/customers/{account_id}", response_model=CustomerSummary)
def get_customer(account_id: str, request: Request) -> CustomerSummary:
    """Retrieve a single customer account with latest prediction metadata."""
    db_path: Path = request.app.state.db_path
    if not db_path.exists():
        raise HTTPException(status_code=404, detail=f"Account not found: {account_id}")
    rows = query_sqlite(
        db_path,
        """
        SELECT
            a.account_id,
            a.company_name,
            a.industry,
            a.plan_tier,
            a.arr_usd,
            a.seats_purchased,
            a.tenure_days,
            a.status,
            (
                SELECT cp.churn_probability FROM churn_predictions cp
                WHERE cp.account_id = a.account_id
                ORDER BY cp.created_at DESC LIMIT 1
            ) AS latest_churn_probability,
            (
                SELECT cp.confidence_score FROM churn_predictions cp
                WHERE cp.account_id = a.account_id
                ORDER BY cp.created_at DESC LIMIT 1
            ) AS latest_confidence_score,
            (
                SELECT cp.risk_tier FROM churn_predictions cp
                WHERE cp.account_id = a.account_id
                ORDER BY cp.created_at DESC LIMIT 1
            ) AS risk_tier,
            (
                SELECT sp.playbook_name FROM save_plays sp
                WHERE sp.account_id = a.account_id
                ORDER BY sp.updated_at DESC LIMIT 1
            ) AS recommended_playbook,
            (
                SELECT sp.expected_save_value FROM save_plays sp
                WHERE sp.account_id = a.account_id
                ORDER BY sp.updated_at DESC LIMIT 1
            ) AS expected_save_value_usd,
            (
                SELECT cp.anchor_date FROM churn_predictions cp
                WHERE cp.account_id = a.account_id
                ORDER BY cp.created_at DESC LIMIT 1
            ) AS prediction_anchor_date
        FROM accounts a
        WHERE a.account_id = ?;
        """,
        (account_id,),
        read_only=True,
    )
    if not rows:
        raise HTTPException(status_code=404, detail=f"Account not found: {account_id}")
    return CustomerSummary(**rows[0])


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Score an account using calibrated model + TreeSHAP or deterministic heuristic fallback."""
    cache = request.app.state.cache
    active_version = str(getattr(request.app.state, "model_version", "heuristic_fallback"))
    payload_json = json.dumps(payload.model_dump(), sort_keys=True)
    digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()[:12]
    cache_key = f"predict:{payload.account_id}:{active_version}:{digest}"
    cached = cache.get(cache_key)
    if cached is not None:
        cached["cached"] = True
        return PredictResponse(**cached)

    features = _payload_to_feature_dict(payload.model_dump())
    prob, confidence, tier, drivers, model_version = _score_features(request, features, top_k=5)
    playbook, channel, _, _ = select_playbook_with_rationale(
        shap_drivers=drivers,
        risk_tier=tier,
        features=features,
    )
    cfg = request.app.state.config
    esv = compute_expected_save_value(
        prob,
        payload.arr_usd,
        save_lift=cfg.expected_save_lift,
        intervention_cost_usd=cfg.intervention_cost_usd,
    )
    result = PredictResponse(
        account_id=payload.account_id,
        churn_probability=prob,
        confidence_score=confidence,
        risk_tier=tier,
        top_shap_drivers=[ShapDriver(**d) for d in drivers],
        recommended_playbook=playbook,
        channel=channel,
        expected_save_value_usd=esv,
        model_version=model_version,
        cached=False,
    )
    cache.set(cache_key, result.model_dump(), ttl_seconds=60)
    return result


@router.post("/explain", response_model=ExplainResponse)
def explain(payload: ExplainRequest, request: Request) -> ExplainResponse:
    """Compute local TreeSHAP attributions and immutable-locked counterfactual recourse."""
    from src.api.app import get_or_create_counterfactual_generator

    features = _merge_explain_features(request, payload)
    prob, _, tier, drivers, model_version = _score_features(request, features, top_k=payload.top_k)

    cf_generator = get_or_create_counterfactual_generator(request.app)
    if cf_generator is not None:
        cf_out = cf_generator.generate_counterfactuals(
            instance=features,
            total_cfs=payload.total_cfs,
            desired_class=0,
            method=payload.method,
        )
        counterfactuals = [
            CounterfactualOption(
                churn_probability=float(cf["churn_probability"]),
                changes=dict(cf["changes"]),
                values=dict(cf["values"]),
            )
            for cf in cf_out["counterfactuals"]
        ]
        target_prob = float(cf_out["target_probability"])
        immutable_features = [str(f) for f in cf_out["immutable_features"]]
        features_to_vary = [str(f) for f in cf_out["features_to_vary"]]
        backend = str(cf_out["backend"])
    else:
        stub_targets = generate_counterfactual_stub(features)
        cf_values = dict(features)
        changes: dict[str, dict[str, float]] = {}
        for feat, new_val in stub_targets.items():
            old_val = float(features.get(feat, 0.0))
            cf_values[feat] = new_val
            changes[feat] = {
                "from": round(old_val, 4),
                "to": round(float(new_val), 4),
                "delta": round(float(new_val) - old_val, 4),
            }
        cf_prob, _, _, _ = _heuristic_score_and_drivers(cf_values)
        counterfactuals = [
            CounterfactualOption(
                churn_probability=cf_prob,
                changes=changes,
                values=cf_values,
            )
        ]
        target_prob = cf_prob
        immutable_features = [f for f in IMMUTABLE_FEATURES if f in features]
        features_to_vary = build_actionable_features_list(list(CANONICAL_FEATURES))
        backend = "heuristic_fallback"

    first_changes = counterfactuals[0].changes if counterfactuals else {}
    playbook, channel, _, rationale = select_playbook_with_rationale(
        shap_drivers=drivers,
        risk_tier=tier,
        counterfactual_changes=first_changes,
        features=features,
    )

    return ExplainResponse(
        account_id=payload.account_id,
        churn_probability=prob,
        risk_tier=tier,
        model_version=model_version,
        shap_attributions=[ShapDriver(**d) for d in drivers],
        counterfactuals=counterfactuals,
        target_probability=target_prob,
        immutable_features=immutable_features,
        features_to_vary=features_to_vary,
        backend=backend,
        recommended_playbook=playbook,
        channel=channel,
        rationale=rationale,
    )


def _build_strategy_items_from_recommendations(
    recs: list[Any],
    status: str = "recommended",
) -> list[StrategyItem]:
    """Convert SavePlayRecommendation dataclasses to StrategyItem schemas."""
    return [
        StrategyItem(
            account_id=rec.account_id,
            priority_rank=rec.priority_rank,
            playbook_name=rec.playbook_name,
            channel=rec.channel,
            expected_save_value_usd=rec.expected_save_value,
            churn_probability=rec.churn_probability,
            arr_usd=rec.arr_usd,
            risk_tier=rec.risk_tier,
            top_driver=rec.top_driver,
            rationale=rec.rationale,
            intervention_cost_usd=rec.intervention_cost_usd,
            save_lift=rec.save_lift,
            roi_multiple=rec.roi_multiple,
            status=status,
            counterfactual_actions=rec.counterfactual_actions,
        )
        for rec in recs
    ]


@router.get("/strategies", response_model=StrategiesResponse)
def get_strategies(
    request: Request,
    status: str | None = None,
    min_esv: float | None = None,
    budget_usd: float | None = Query(default=None, ge=0.0),
    limit: int = Query(default=50, ge=1, le=500),
) -> StrategiesResponse:
    """Return prioritized retention save plays from SQLite save_plays or scored predictions."""
    db_path: Path = request.app.state.db_path
    cfg = request.app.state.config
    if not db_path.exists():
        return StrategiesResponse(total=0, total_expected_save_value_usd=0.0, strategies=[])

    persisted = list_save_plays(db_path, status=status, limit=max(limit * 5, 500))
    if persisted:
        acct_rows = query_sqlite(
            db_path,
            """
            SELECT a.account_id, a.arr_usd, lp.churn_probability, lp.risk_tier
            FROM accounts a
            LEFT JOIN (
                SELECT account_id, churn_probability, risk_tier
                FROM (
                    SELECT account_id, churn_probability, risk_tier,
                           ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY created_at DESC, prediction_id DESC) AS rn
                    FROM churn_predictions
                ) ranked_cp
                WHERE rn = 1
            ) lp ON lp.account_id = a.account_id;
            """,
            read_only=True,
        )
        acct_map = {str(r["account_id"]): r for r in acct_rows}
        items: list[StrategyItem] = []
        seen_accounts: set[str] = set()
        spent = 0.0
        for row in persisted:
            acct_id = str(row["account_id"])
            if acct_id in seen_accounts:
                continue
            esv = float(row["expected_save_value"])
            if min_esv is not None and esv < min_esv:
                continue
            cost = float(cfg.intervention_cost_usd)
            if budget_usd is not None and (spent + cost) > budget_usd + 1e-9:
                continue
            seen_accounts.add(acct_id)
            spent += cost
            cf_meta = json.loads(row["counterfactual_json"]) if row["counterfactual_json"] else {}
            acct_info = acct_map.get(str(row["account_id"]), {})
            items.append(
                StrategyItem(
                    account_id=str(row["account_id"]),
                    priority_rank=len(items) + 1,
                    playbook_name=str(row["playbook_name"]),
                    channel=str(row["channel"]),
                    expected_save_value_usd=round(esv, 2),
                    churn_probability=float(acct_info.get("churn_probability") or 0.0),
                    arr_usd=float(acct_info.get("arr_usd") or 0.0),
                    risk_tier=str(acct_info.get("risk_tier") or "medium"),
                    top_driver=str(cf_meta.get("top_driver", "")),
                    rationale=str(cf_meta.get("rationale", "")),
                    intervention_cost_usd=cost,
                    save_lift=cfg.expected_save_lift,
                    roi_multiple=round(esv / cost, 2) if cost > 0 else 0.0,
                    status=str(row["status"]),
                    counterfactual_actions=dict(cf_meta.get("changes", {})),
                )
            )
            if len(items) >= limit:
                break
        total_esv = round(sum(item.expected_save_value_usd for item in items), 2)
        total_cost = round(sum(item.intervention_cost_usd for item in items), 2)
        return StrategiesResponse(
            total=len(items),
            total_expected_save_value_usd=total_esv,
            total_intervention_cost_usd=total_cost,
            strategies=items,
        )

    if status is not None:
        return StrategiesResponse(total=0, total_expected_save_value_usd=0.0, strategies=[])

    # Fallback: compute ranked plays on the fly from existing latest predictions in SQLite
    pred_rows = query_sqlite(
        db_path,
        """
        SELECT cp.account_id, cp.churn_probability, cp.risk_tier, cp.top_shap_drivers, a.arr_usd
        FROM churn_predictions cp
        INNER JOIN accounts a ON a.account_id = cp.account_id
        INNER JOIN (
            SELECT account_id, MAX(created_at) AS max_created
            FROM churn_predictions
            GROUP BY account_id
        ) latest ON cp.account_id = latest.account_id AND cp.created_at = latest.max_created;
        """,
        read_only=True,
    )
    if not pred_rows:
        return StrategiesResponse(total=0, total_expected_save_value_usd=0.0, strategies=[])

    candidates: list[dict[str, Any]] = []
    for r in pred_rows:
        drivers = json.loads(r["top_shap_drivers"]) if r["top_shap_drivers"] else []
        candidates.append(
            {
                "account_id": r["account_id"],
                "arr_usd": float(r["arr_usd"]),
                "churn_probability": float(r["churn_probability"]),
                "risk_tier": r["risk_tier"],
                "top_shap_drivers": drivers,
            }
        )

    recs = prioritize_save_plays(
        candidates,
        save_lift=cfg.expected_save_lift,
        intervention_cost_usd=cfg.intervention_cost_usd,
        max_plays=limit,
        budget_usd=budget_usd,
        min_expected_save_value=min_esv,
    )
    items = _build_strategy_items_from_recommendations(recs)
    return StrategiesResponse(
        total=len(items),
        total_expected_save_value_usd=round(sum(i.expected_save_value_usd for i in items), 2),
        total_intervention_cost_usd=round(sum(i.intervention_cost_usd for i in items), 2),
        strategies=items,
    )


@router.post("/strategies/prioritize", response_model=StrategiesResponse, dependencies=[Depends(_require_api_auth)])
def prioritize_strategies(
    payload: PrioritizeStrategiesRequest,
    request: Request,
) -> StrategiesResponse:
    """Rank accounts by Expected Save Value using trained model + SHAP or provided scores."""
    from src.api.app import load_latest_features_from_db

    cfg = request.app.state.config
    db_path: Path = request.app.state.db_path
    save_lift = payload.save_lift if payload.save_lift is not None else cfg.expected_save_lift
    cost = (
        payload.intervention_cost_usd
        if payload.intervention_cost_usd is not None
        else cfg.intervention_cost_usd
    )

    candidates: list[dict[str, Any]] = []
    if payload.accounts is not None:
        for item in payload.accounts:
            item_dict = item.model_dump(exclude_none=True)
            if item.churn_probability is None or item.arr_usd is None:
                # Try feature scoring if behavioral metrics supplied, else DB lookup
                has_behavior = all(
                    item_dict.get(k) is not None
                    for k in ("recency_days", "frequency_30d", "seat_utilization_pct")
                )
                if has_behavior:
                    features = _payload_to_feature_dict(item_dict)
                else:
                    features = _resolve_account_features_from_db(request, item.account_id)
                prob, _, tier, drivers, _ = _score_features(request, features, top_k=5)
                arr = float(item.arr_usd if item.arr_usd is not None else features["monetary_arr_usd"])
                item_dict["churn_probability"] = prob
                item_dict["risk_tier"] = item.risk_tier or tier
                item_dict["arr_usd"] = arr
                item_dict["top_shap_drivers"] = drivers
            elif not item.top_driver:
                has_behavior = all(
                    item_dict.get(k) is not None
                    for k in ("recency_days", "frequency_30d", "seat_utilization_pct")
                )
                if has_behavior:
                    features = _payload_to_feature_dict(item_dict)
                    _, _, _, drivers, _ = _score_features(request, features, top_k=5)
                    item_dict["top_shap_drivers"] = drivers
            candidates.append(item_dict)
    else:
        feat_df = load_latest_features_from_db(
            db_path,
            observation_days=cfg.observation_window_days,
        )
        for _, row in feat_df.iterrows():
            row_dict = row.to_dict()
            features = _payload_to_feature_dict(row_dict)
            prob, _, tier, drivers, _ = _score_features(request, features, top_k=5)
            candidates.append(
                {
                    "account_id": str(row_dict["account_id"]),
                    "arr_usd": float(row_dict.get("arr_usd", features["monetary_arr_usd"])),
                    "churn_probability": prob,
                    "risk_tier": tier,
                    "top_shap_drivers": drivers,
                    **features,
                }
            )

    recs = prioritize_save_plays(
        candidates,
        save_lift=save_lift,
        intervention_cost_usd=cost,
        max_plays=payload.max_plays,
        budget_usd=payload.budget_usd,
        min_expected_save_value=payload.min_expected_save_value,
    )

    status_label = "recommended"
    if payload.persist and recs and db_path.exists():
        play_ids = persist_save_plays(
            db_path=db_path,
            recommendations=recs,
            model_version=str(getattr(request.app.state, "model_version", "heuristic_fallback")),
        )
        if payload.dispatch:
            play_id_map = {rec.account_id: pid for rec, pid in zip(recs, play_ids)}
            dispatch_batch_outreach(db_path=db_path, recommendations=recs, play_ids=play_id_map)
            status_label = "dispatched"

    items = _build_strategy_items_from_recommendations(recs, status=status_label)
    return StrategiesResponse(
        total=len(items),
        total_expected_save_value_usd=round(sum(i.expected_save_value_usd for i in items), 2),
        total_intervention_cost_usd=round(sum(i.intervention_cost_usd for i in items), 2),
        strategies=items,
    )


@router.post("/outreach/dispatch", response_model=OutreachDispatchResponse, dependencies=[Depends(_require_api_auth)])
def outreach_dispatch(payload: OutreachDispatchRequest, request: Request) -> OutreachDispatchResponse:
    """Dispatch a retention outreach action and log it in SQLite."""
    db_path: Path = request.app.state.db_path
    acct_exists = query_sqlite(
        db_path,
        "SELECT account_id FROM accounts WHERE account_id = ?;",
        (payload.account_id,),
        read_only=True,
    ) if db_path.exists() else []
    if not acct_exists:
        raise HTTPException(status_code=404, detail=f"Account not found: {payload.account_id}")

    receipt = dispatch_outreach(
        account_id=payload.account_id,
        playbook_name=payload.playbook_name,
        channel=payload.channel,
        play_id=payload.play_id,
        db_path=db_path,
        metadata=payload.metadata,
        message=payload.message,
    )
    return OutreachDispatchResponse(**receipt)


@router.get("/model-evaluation")
def model_evaluation(request: Request) -> dict[str, Any]:
    """Return latest model evaluation metadata/metrics from models/ or evaluation report."""
    cfg = request.app.state.config
    metadata = dict(getattr(request.app.state, "model_metadata", {}) or {})

    if not metadata:
        artifacts = list_model_artifacts(cfg.model_dir)
        if artifacts:
            try:
                metadata = load_model_metadata(cfg.model_dir, artifacts[0])
            except FileNotFoundError:
                metadata = {}

    if metadata:
        return {
            "status": "evaluated",
            "source": "model_registry",
            "model_name": metadata.get("model_name"),
            "model_type": metadata.get("model_type"),
            "version": metadata.get("version"),
            "roc_auc": metadata.get("roc_auc"),
            "pr_auc": metadata.get("pr_auc"),
            "f1": metadata.get("f1"),
            "brier_score": metadata.get("brier_score"),
            "threshold": metadata.get("threshold"),
            "feature_names": metadata.get("feature_names", []),
            "created_at": metadata.get("created_at"),
            "extra": metadata.get("extra", {}),
        }

    report_candidates = [Path(cfg.model_dir) / "model_evaluation_report.json"]
    default_model_dir = Path(os.getenv("MODEL_DIR", "./models")).resolve()
    if Path(cfg.model_dir).resolve() == default_model_dir:
        report_candidates.extend(
            [
                Path("docs/models/model_evaluation_report.json"),
                Path(__file__).resolve().parents[2] / "docs" / "models" / "model_evaluation_report.json",
            ]
        )
    for report_path in report_candidates:
        if report_path.exists():
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(report_data, dict):
                return {"status": "evaluated", "source": str(report_path), **report_data}

    return {"status": "pending_training", "target_roc_auc": ">0.85", "target_f1": ">0.80"}


@router.post("/cache/invalidate", response_model=CacheInvalidateResponse, dependencies=[Depends(_require_api_auth)])
def cache_invalidate(
    request: Request,
    payload: CacheInvalidateRequest | None = None,
) -> CacheInvalidateResponse:
    """Invalidate cached prediction entries by prefix, account_id, explicit keys, or all."""
    cache = request.app.state.cache
    prefix = payload.prefix if payload is not None else None
    if payload is not None and payload.account_id and prefix is None:
        prefix = f"predict:{payload.account_id}:"
    keys = payload.keys if payload is not None else None
    count = cache.invalidate(prefix=prefix, keys=keys)
    return CacheInvalidateResponse(
        status="ok",
        invalidated_count=count,
        backend=cache.backend,
    )

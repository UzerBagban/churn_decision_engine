"""Actionable counterfactual recourse with immutable firmographic locks."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

IMMUTABLE_FEATURES: tuple[str, ...] = (
    "monetary_arr_usd",
    "tenure_days",
    "plan_tier",
    "industry",
)

_NON_FEATURE_COLUMNS: tuple[str, ...] = (
    "account_id",
    "anchor_date",
    "company_name",
    "created_at",
    "status",
    "lifecycle_stage",
    "rfm_m",
    "churned",
)

MUTABLE_FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "recency_days": (0.0, 90.0),
    "frequency_30d": (0.0, 30.0),
    "seat_utilization_pct": (0.05, 1.0),
    "feature_velocity_7d_vs_30d": (0.1, 3.0),
    "adoption_breadth_pct": (0.0, 1.0),
    "support_tickets_30d": (0.0, 50.0),
    "avg_ticket_sla_hours": (0.5, 72.0),
    "onboarding_completion_pct": (0.0, 1.0),
    "weekly_active_users": (0.0, 500.0),
    "active_seats_30d": (1.0, 500.0),
}


def build_actionable_features_list(
    all_features: list[str],
    immutable_features: tuple[str, ...] | list[str] = IMMUTABLE_FEATURES,
) -> list[str]:
    """Filter out immutable firmographics and metadata columns from counterfactual levers."""
    locked = set(immutable_features) | set(_NON_FEATURE_COLUMNS)
    return [feat for feat in all_features if feat not in locked]


def generate_counterfactual_stub(features: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministic actionable recommendation placeholder when DiCE is run offline."""
    suggestions: dict[str, Any] = {}
    if float(features.get("seat_utilization_pct", 1.0)) < 0.5:
        suggestions["seat_utilization_pct"] = 0.65
    if float(features.get("onboarding_completion_pct", 1.0)) < 0.8:
        suggestions["onboarding_completion_pct"] = 0.90
    if float(features.get("avg_ticket_sla_hours", 0.0)) > 12.0:
        suggestions["avg_ticket_sla_hours"] = 4.0
    return suggestions


class CounterfactualGenerator:
    """Generates actionable counterfactual recourse while locking immutable firmographics."""

    def __init__(
        self,
        model: Any,
        training_data: pd.DataFrame,
        target_col: str = "churned",
        immutable_features: tuple[str, ...] | list[str] = IMMUTABLE_FEATURES,
        mutable_bounds: dict[str, tuple[float, float]] | None = None,
        threshold: float = 0.50,
    ) -> None:
        self.model = model
        self.training_data = training_data.copy()
        self.target_col = target_col
        self.immutable_features = tuple(immutable_features)
        self.mutable_bounds = dict(mutable_bounds or MUTABLE_FEATURE_BOUNDS)
        self.threshold = float(threshold)
        self.feature_columns = [c for c in self.training_data.columns if c != target_col]

    def get_features_to_vary(self, extra_immutable: tuple[str, ...] | list[str] = ()) -> list[str]:
        """Return strictly actionable mutable features present in training_data."""
        locked = set(self.immutable_features) | set(_NON_FEATURE_COLUMNS) | set(extra_immutable)
        return [
            col
            for col in self.feature_columns
            if col not in locked and col in self.mutable_bounds
        ]

    def get_permitted_range(self, features_to_vary: list[str] | None = None) -> dict[str, list[float]]:
        """Return [min, max] bounds exclusively for mutable features_to_vary."""
        vary = features_to_vary if features_to_vary is not None else self.get_features_to_vary()
        return {
            feat: [float(self.mutable_bounds[feat][0]), float(self.mutable_bounds[feat][1])]
            for feat in vary
            if feat in self.mutable_bounds
        }

    def _predict_prob(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(df[self.feature_columns])[:, 1], dtype=float)

    def _try_dice(
        self,
        query_df: pd.DataFrame,
        features_to_vary: list[str],
        permitted_range: dict[str, list[float]],
        total_cfs: int,
        desired_class: int,
    ) -> list[pd.DataFrame] | None:
        try:
            import dice_ml
        except ImportError:
            return None

        dice_df = self.training_data.copy()
        if self.target_col not in dice_df.columns:
            dice_df[self.target_col] = (self._predict_prob(dice_df) >= self.threshold).astype(int)

        continuous = [
            col
            for col in self.feature_columns
            if pd.api.types.is_numeric_dtype(dice_df[col])
        ]
        # Ensure all features_to_vary bounds encompass observed training values for DiCE validation.
        adjusted_range = dict(permitted_range)
        for col in features_to_vary:
            if col in dice_df.columns and col in adjusted_range:
                col_min = float(dice_df[col].min())
                col_max = float(dice_df[col].max())
                low, high = adjusted_range[col]
                adjusted_range[col] = [min(low, col_min), max(high, col_max)]

        try:
            data_interface = dice_ml.Data(
                dataframe=dice_df,
                continuous_features=continuous,
                outcome_name=self.target_col,
            )
            model_interface = dice_ml.Model(model=self.model, backend="sklearn")
            explainer = dice_ml.Dice(data_interface, model_interface, method="random")
            cf_result = explainer.generate_counterfactuals(
                query_df[self.feature_columns],
                total_CFs=total_cfs,
                desired_class=desired_class,
                features_to_vary=features_to_vary,
                permitted_range=adjusted_range,
            )
            if not cf_result.cf_examples_list:
                return None
            final_df = cf_result.cf_examples_list[0].final_cfs_df
            if final_df is None or final_df.empty:
                return None

            # Enforce strict permitted_range clipping and immutable feature restoration.
            repaired_rows: list[pd.DataFrame] = []
            orig_row = query_df.iloc[0]
            for idx in range(len(final_df)):
                cand = final_df.iloc[[idx]][self.feature_columns].copy()
                for col in self.immutable_features:
                    if col in cand.columns:
                        cand[col] = orig_row[col]
                for col in features_to_vary:
                    low, high = permitted_range[col]
                    cand[col] = cand[col].astype(float).clip(lower=low, upper=high)
                repaired_rows.append(cand)
            return repaired_rows
        except Exception:
            return None

    def _constrained_perturbation_search(
        self,
        query_df: pd.DataFrame,
        features_to_vary: list[str],
        permitted_range: dict[str, list[float]],
        total_cfs: int,
        desired_class: int,
        n_candidates: int = 300,
        random_state: int = 42,
    ) -> list[pd.DataFrame]:
        """Search mutable levers within permitted_range while locking immutable features."""
        rng = np.random.default_rng(random_state)
        base_row = query_df.iloc[0][self.feature_columns].copy()

        candidates: list[dict[str, Any]] = []
        # Deterministic single-lever and multi-lever sweeps toward healthy targets
        for feat in features_to_vary:
            low, high = permitted_range[feat]
            for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
                row_a = base_row.to_dict()
                row_a[feat] = round(low + frac * (high - low), 4)
                candidates.append(row_a)

        # Random multi-feature perturbations strictly within permitted_range
        for _ in range(n_candidates):
            cand = base_row.to_dict()
            k = int(rng.integers(1, max(2, min(len(features_to_vary), 4) + 1)))
            chosen = rng.choice(features_to_vary, size=min(k, len(features_to_vary)), replace=False)
            for feat in chosen:
                low, high = permitted_range[str(feat)]
                cand[str(feat)] = round(float(rng.uniform(low, high)), 4)
            candidates.append(cand)

        cand_df = pd.DataFrame(candidates)[self.feature_columns]
        # Ensure integer-typed mutable features keep valid values if needed
        for col in self.feature_columns:
            if col in cand_df.columns and pd.api.types.is_integer_dtype(self.training_data[col]):
                cand_df[col] = np.round(cand_df[col].astype(float)).astype(int)

        probs = self._predict_prob(cand_df)

        # Compute normalized L1 distance over varied features
        dist = np.zeros(len(cand_df), dtype=float)
        for feat in features_to_vary:
            low, high = permitted_range[feat]
            span = max(high - low, 1e-6)
            dist += np.abs(cand_df[feat].to_numpy(dtype=float) - float(base_row[feat])) / span

        if desired_class == 0:
            valid_mask = probs < self.threshold
            order_indices = (
                np.where(valid_mask)[0]
                if np.any(valid_mask)
                else np.argsort(probs)
            )
            if np.any(valid_mask):
                order_indices = order_indices[np.argsort(dist[order_indices])]
        else:
            valid_mask = probs >= self.threshold
            order_indices = (
                np.where(valid_mask)[0]
                if np.any(valid_mask)
                else np.argsort(-probs)
            )
            if np.any(valid_mask):
                order_indices = order_indices[np.argsort(dist[order_indices])]

        selected: list[pd.DataFrame] = []
        seen_signatures: set[tuple[Any, ...]] = set()
        for idx in order_indices:
            sig = tuple(round(float(cand_df.iloc[idx][f]), 3) for f in features_to_vary)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            selected.append(cand_df.iloc[[idx]].copy())
            if len(selected) >= total_cfs:
                break

        return selected

    def generate_counterfactuals(
        self,
        instance: pd.DataFrame | pd.Series | dict[str, Any],
        total_cfs: int = 2,
        desired_class: int = 0,
        method: Literal["auto", "dice", "perturbation"] = "auto",
        extra_immutable: tuple[str, ...] | list[str] = (),
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Generate constrained counterfactual recourse recommendations for one account."""
        if isinstance(instance, dict):
            query_df = pd.DataFrame([instance])
        elif isinstance(instance, pd.Series):
            query_df = pd.DataFrame([instance.to_dict()])
        else:
            query_df = instance.iloc[[0]].copy()

        for col in self.feature_columns:
            if col not in query_df.columns:
                query_df[col] = self.training_data[col].mode().iloc[0] if not self.training_data.empty else 0.0

        features_to_vary = self.get_features_to_vary(extra_immutable=extra_immutable)
        permitted_range = self.get_permitted_range(features_to_vary)
        orig_prob = float(round(float(self._predict_prob(query_df)[0]), 6))
        orig_row = query_df.iloc[0]

        backend_used = "perturbation"
        cf_frames: list[pd.DataFrame] | None = None
        if method in ("auto", "dice") and features_to_vary:
            cf_frames = self._try_dice(
                query_df=query_df,
                features_to_vary=features_to_vary,
                permitted_range=permitted_range,
                total_cfs=total_cfs,
                desired_class=desired_class,
            )
            if cf_frames is not None:
                # Keep only candidates that actually move toward desired class or fall back
                probs_dice = [float(self._predict_prob(cf)[0]) for cf in cf_frames]
                if desired_class == 0 and any(p < orig_prob for p in probs_dice):
                    backend_used = "dice-ml"
                elif desired_class == 1 and any(p > orig_prob for p in probs_dice):
                    backend_used = "dice-ml"
                elif method == "dice":
                    backend_used = "dice-ml"
                else:
                    cf_frames = None

        if cf_frames is None:
            backend_used = "perturbation"
            cf_frames = self._constrained_perturbation_search(
                query_df=query_df,
                features_to_vary=features_to_vary,
                permitted_range=permitted_range,
                total_cfs=total_cfs,
                desired_class=desired_class,
                random_state=random_state,
            )

        results: list[dict[str, Any]] = []
        for cf_df in cf_frames:
            cf_prob = float(round(float(self._predict_prob(cf_df)[0]), 6))
            cf_row = cf_df.iloc[0]
            changes: dict[str, dict[str, float]] = {}
            for feat in features_to_vary:
                old_val = float(orig_row[feat])
                new_val = float(cf_row[feat])
                if abs(new_val - old_val) > 1e-4:
                    changes[feat] = {
                        "from": round(old_val, 4),
                        "to": round(new_val, 4),
                        "delta": round(new_val - old_val, 4),
                    }
            results.append(
                {
                    "churn_probability": cf_prob,
                    "values": {col: cf_row[col].item() if hasattr(cf_row[col], "item") else cf_row[col] for col in self.feature_columns},
                    "changes": changes,
                }
            )

        best_prob = min((r["churn_probability"] for r in results), default=orig_prob)
        return {
            "backend": backend_used,
            "original_probability": orig_prob,
            "target_probability": best_prob,
            "features_to_vary": features_to_vary,
            "immutable_features": [f for f in self.immutable_features if f in self.feature_columns],
            "permitted_range": permitted_range,
            "counterfactuals": results,
        }


def generate_actionable_counterfactuals(
    model: Any,
    training_data: pd.DataFrame,
    instance: pd.DataFrame | pd.Series | dict[str, Any],
    total_cfs: int = 2,
    threshold: float = 0.50,
    method: Literal["auto", "dice", "perturbation"] = "auto",
) -> dict[str, Any]:
    """Convenience wrapper around CounterfactualGenerator for single-account recourse."""
    generator = CounterfactualGenerator(
        model=model,
        training_data=training_data,
        threshold=threshold,
    )
    return generator.generate_counterfactuals(
        instance=instance,
        total_cfs=total_cfs,
        desired_class=0,
        method=method,
    )

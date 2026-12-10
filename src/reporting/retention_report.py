"""Executive retention report generation (Markdown, standalone HTML, PDF, and charts)."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape as xml_escape

from jinja2 import Environment, select_autoescape
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

from src.models.calibration import compute_calibration_metrics
from src.models.predictor import classify_risk_tier
from src.strategy.save_engine import compute_expected_save_value, select_playbook

RISK_TIER_ORDER: tuple[str, ...] = ("critical", "high", "medium", "low")
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


@dataclass(frozen=True)
class RetentionReportArtifacts:
    """Paths and structured summary produced by executive report generation."""

    report_slug: str
    output_dir: Path
    markdown_path: Path
    html_path: Path
    pdf_path: Path
    chart_paths: dict[str, Path]
    summary: dict[str, Any]
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Serialize artifact paths and summary metrics to JSON-safe dictionary."""
        return {
            "report_slug": self.report_slug,
            "output_dir": str(self.output_dir),
            "markdown_path": str(self.markdown_path),
            "html_path": str(self.html_path),
            "pdf_path": str(self.pdf_path),
            "chart_paths": {k: str(v) for k, v in self.chart_paths.items()},
            "summary": self.summary,
            "generated_at": self.generated_at,
        }


def validate_report_slug(slug: str) -> str:
    """Validate that a report slug contains only safe filename characters."""
    if not isinstance(slug, str) or not slug or "\x00" in slug:
        raise ValueError("Invalid report slug: must be a non-empty string without null bytes.")
    if not _SAFE_SLUG_RE.fullmatch(slug):
        raise ValueError(
            f"Unsafe report slug '{slug}': only alphanumeric characters, '-' and '_' are allowed."
        )
    return slug


def resolve_output_path(
    output_dir: Path | str,
    target: str | Path,
    *,
    allowed_extensions: tuple[str, ...] | None = None,
) -> Path:
    """Resolve an output path strictly within output_dir, rejecting path traversal."""
    base_dir = Path(output_dir).resolve()
    raw = str(target)
    if not raw or "\x00" in raw:
        raise ValueError("Output path target must be a non-empty string without null bytes.")

    win_pure = PureWindowsPath(raw)
    posix_pure = PurePosixPath(raw)
    if win_pure.is_absolute() or posix_pure.is_absolute() or win_pure.drive:
        raise ValueError(f"Absolute paths are not allowed for output target: {raw}")

    normalized = raw.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"Path traversal detected in output target: {raw}")

    candidate = (base_dir / Path(*parts)).resolve()
    if not candidate.is_relative_to(base_dir) or candidate == base_dir:
        raise ValueError(f"Resolved output path escapes output_dir: {raw}")

    if allowed_extensions is not None:
        normalized_exts = tuple(ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in allowed_extensions)
        if candidate.suffix.lower() not in normalized_exts:
            raise ValueError(
                f"Output extension '{candidate.suffix}' not in allowed extensions {normalized_exts}"
            )

    return candidate


def write_markdown_summary(output_path: Path, title: str, body: str) -> Path:
    """Write a markdown retention report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return output_path


def _normalize_predictions_frame(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize prediction DataFrame columns for aggregation and charting."""
    df = predictions_df.copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                "account_id",
                "company_name",
                "churn_probability",
                "risk_tier",
                "arr_usd",
                "top_driver",
                "playbook_name",
                "channel",
                "expected_save_value",
            ]
        )

    if "account_id" not in df.columns:
        df["account_id"] = [f"acct_{idx:04d}" for idx in range(len(df))]
    if "company_name" not in df.columns:
        df["company_name"] = df["account_id"].astype(str)

    probs = pd.to_numeric(df.get("churn_probability", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    df["churn_probability"] = probs

    if "risk_tier" not in df.columns:
        df["risk_tier"] = [classify_risk_tier(float(p)) for p in probs]
    else:
        df["risk_tier"] = df["risk_tier"].astype(str).str.lower()

    if "arr_usd" in df.columns:
        df["arr_usd"] = pd.to_numeric(df["arr_usd"], errors="coerce").fillna(0.0)
    elif "monetary_arr_usd" in df.columns:
        df["arr_usd"] = pd.to_numeric(df["monetary_arr_usd"], errors="coerce").fillna(0.0)
    else:
        df["arr_usd"] = 0.0

    if "top_driver" not in df.columns:
        df["top_driver"] = "seat_utilization_pct"

    if "playbook_name" not in df.columns or "channel" not in df.columns:
        plays = [
            select_playbook(str(drv), str(tier))
            for drv, tier in zip(df["top_driver"], df["risk_tier"])
        ]
        if "playbook_name" not in df.columns:
            df["playbook_name"] = [p[0] for p in plays]
        if "channel" not in df.columns:
            df["channel"] = [p[1] for p in plays]

    if "expected_save_value" not in df.columns:
        df["expected_save_value"] = [
            compute_expected_save_value(float(p), float(arr))
            for p, arr in zip(df["churn_probability"], df["arr_usd"])
        ]
    else:
        df["expected_save_value"] = pd.to_numeric(df["expected_save_value"], errors="coerce").fillna(0.0)

    return df


def build_retention_summary(
    predictions_df: pd.DataFrame,
    *,
    global_shap_importance: Sequence[Mapping[str, Any]] | None = None,
    model_metrics: Mapping[str, Any] | None = None,
    drift_summary: Mapping[str, Any] | None = None,
    top_n_accounts: int = 10,
) -> dict[str, Any]:
    """Compute executive KPIs, tier breakdowns, and prioritized retention accounts."""
    df = _normalize_predictions_frame(predictions_df)
    total_accounts = int(len(df))
    total_arr = round(float(df["arr_usd"].sum()), 2) if total_accounts else 0.0

    at_risk_mask = df["risk_tier"].isin(["high", "critical"])
    high_risk_accounts = int(at_risk_mask.sum()) if total_accounts else 0
    arr_at_risk = round(float(df.loc[at_risk_mask, "arr_usd"].sum()), 2) if total_accounts else 0.0
    expected_arr_at_risk = (
        round(float((df["churn_probability"] * df["arr_usd"]).sum()), 2) if total_accounts else 0.0
    )
    positive_esv = df["expected_save_value"].clip(lower=0.0) if total_accounts else pd.Series(dtype=float)
    total_esv = round(float(positive_esv.sum()), 2) if total_accounts else 0.0
    mean_prob = round(float(df["churn_probability"].mean()), 4) if total_accounts else 0.0

    tier_breakdown: list[dict[str, Any]] = []
    for tier in RISK_TIER_ORDER:
        sub = df[df["risk_tier"] == tier]
        cnt = int(len(sub))
        tier_arr = round(float(sub["arr_usd"].sum()), 2) if cnt else 0.0
        tier_breakdown.append(
            {
                "risk_tier": tier,
                "account_count": cnt,
                "pct_accounts": round((cnt / total_accounts) * 100.0, 2) if total_accounts else 0.0,
                "arr_usd": tier_arr,
                "pct_arr": round((tier_arr / total_arr) * 100.0, 2) if total_arr > 0 else 0.0,
            }
        )

    top_df = df.sort_values(
        by=["expected_save_value", "churn_probability", "arr_usd"],
        ascending=[False, False, False],
    ).head(max(top_n_accounts, 1))

    top_accounts = [
        {
            "account_id": str(row["account_id"]),
            "company_name": str(row["company_name"]),
            "risk_tier": str(row["risk_tier"]),
            "churn_probability": round(float(row["churn_probability"]), 4),
            "arr_usd": round(float(row["arr_usd"]), 2),
            "expected_save_value": round(float(row["expected_save_value"]), 2),
            "top_driver": str(row["top_driver"]),
            "playbook_name": str(row["playbook_name"]),
            "channel": str(row["channel"]),
        }
        for _, row in top_df.iterrows()
    ]

    shap_list = [
        {
            "feature": str(item.get("feature", "")),
            "mean_abs_shap": round(float(item.get("mean_abs_shap", 0.0)), 6),
        }
        for item in (global_shap_importance or [])
    ]

    return {
        "total_accounts": total_accounts,
        "high_risk_accounts": high_risk_accounts,
        "total_arr_usd": total_arr,
        "arr_at_risk_usd": arr_at_risk,
        "expected_arr_at_risk_usd": expected_arr_at_risk,
        "total_expected_save_value_usd": total_esv,
        "mean_churn_probability": mean_prob,
        "risk_tier_breakdown": tier_breakdown,
        "top_at_risk_accounts": top_accounts,
        "global_shap_importance": shap_list,
        "model_metrics": dict(model_metrics or {}),
        "drift_summary": dict(drift_summary or {}),
    }


def plot_shap_importance_chart(
    global_shap_importance: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    top_k: int = 10,
) -> Path:
    """Render a horizontal bar chart of global mean(|SHAP|) feature importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(
        list(global_shap_importance),
        key=lambda item: float(item.get("mean_abs_shap", 0.0)),
        reverse=True,
    )[:top_k]

    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=140)
    if not items:
        ax.text(0.5, 0.5, "No SHAP attributions available", ha="center", va="center", fontsize=11)
        ax.set_axis_off()
    else:
        labels = [str(item.get("feature", "")) for item in reversed(items)]
        values = [float(item.get("mean_abs_shap", 0.0)) for item in reversed(items)]
        ax.barh(labels, values, color="#2563eb", edgecolor="#1e3a8a", height=0.65)
        ax.set_xlabel("Mean |SHAP Value| (Impact on Churn Log-Odds)")
        ax.set_title("Global Churn Drivers (TreeSHAP Importance)")
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_risk_tier_arr_chart(
    predictions_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Render side-by-side Risk Tier account counts and ARR at-risk breakdown chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = _normalize_predictions_frame(predictions_df)

    tier_colors = {
        "critical": "#dc2626",
        "high": "#f97316",
        "medium": "#eab308",
        "low": "#16a34a",
    }
    counts = [int((df["risk_tier"] == tier).sum()) for tier in RISK_TIER_ORDER]
    arrs = [float(df.loc[df["risk_tier"] == tier, "arr_usd"].sum()) / 1000.0 for tier in RISK_TIER_ORDER]
    bar_colors = [tier_colors[tier] for tier in RISK_TIER_ORDER]
    labels = [tier.capitalize() for tier in RISK_TIER_ORDER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=140)
    ax1.bar(labels, counts, color=bar_colors, width=0.58)
    ax1.set_title("Accounts by Risk Tier")
    ax1.set_ylabel("Account Count")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar(labels, arrs, color=bar_colors, width=0.58)
    ax2.set_title("ARR Exposure by Risk Tier")
    ax2.set_ylabel("ARR ($ Thousands)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_calibration_roc_chart(
    y_true: Sequence[int] | np.ndarray | None,
    y_prob: Sequence[float] | np.ndarray | None,
    output_path: Path,
    *,
    model_metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Render ROC curve and calibration reliability curve summary chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=140)

    has_eval = y_true is not None and y_prob is not None and len(y_true) > 0 and len(y_prob) == len(y_true)
    if has_eval:
        y_t = np.asarray(y_true, dtype=int)
        y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
        if len(np.unique(y_t)) >= 2:
            fpr, tpr, _ = roc_curve(y_t, y_p)
            auc_val = float(roc_auc_score(y_t, y_p))
            ax1.plot(fpr, tpr, color="#2563eb", lw=2.0, label=f"ROC-AUC = {auc_val:.3f}")
            ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1.2)
            ax1.set_title("ROC Curve")
            ax1.set_xlabel("False Positive Rate")
            ax1.set_ylabel("True Positive Rate")
            ax1.legend(loc="lower right")
            ax1.grid(alpha=0.35)

            cal_metrics = compute_calibration_metrics(y_t, y_p)
            n_bins = min(8, max(3, len(y_t) // 10))
            prob_true, prob_pred = calibration_curve(y_t, y_p, n_bins=n_bins, strategy="quantile")
            ax2.plot(prob_pred, prob_true, marker="o", color="#0f766e", lw=2.0, label="Model")
            ax2.plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1.2, label="Perfect")
            ax2.set_title(
                f"Calibration (Brier={cal_metrics['brier_score']:.3f}, ECE={cal_metrics['ece']:.3f})"
            )
            ax2.set_xlabel("Mean Predicted Probability")
            ax2.set_ylabel("Observed Churn Rate")
            ax2.legend(loc="upper left")
            ax2.grid(alpha=0.35)
        else:
            has_eval = False

    if not has_eval:
        metrics_txt = "\n".join(
            f"{k}: {v}" for k, v in (model_metrics or {"status": "No holdout labels supplied"}).items()
        )
        ax1.text(0.5, 0.5, f"ROC Summary\n\n{metrics_txt}", ha="center", va="center", fontsize=10)
        ax1.set_axis_off()
        ax2.text(0.5, 0.5, "Calibration Curve Unavailable\n(Requires binary labels)", ha="center", va="center", fontsize=10)
        ax2.set_axis_off()

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _encode_png_base64(path: Path | None) -> str | None:
    """Read a PNG file and encode it as a base64 data URI."""
    if path is None or not path.exists():
        return None
    raw = path.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"


def generate_markdown_report(
    summary: Mapping[str, Any],
    output_path: Path,
    *,
    title: str = "Executive Retention & Churn Risk Report",
    notes: str = "",
    chart_paths: Mapping[str, Path] | None = None,
) -> Path:
    """Render an executive retention report in Markdown."""
    lines: list[str] = [f"# {title}", ""]
    if notes:
        lines.extend([notes, ""])

    lines.extend(
        [
            "## Portfolio KPI Summary",
            "",
            f"- **Total Accounts Scored:** {summary.get('total_accounts', 0)}",
            f"- **High & Critical Risk Accounts:** {summary.get('high_risk_accounts', 0)}",
            f"- **Total Portfolio ARR:** ${float(summary.get('total_arr_usd', 0.0)):,.2f}",
            f"- **ARR at Risk (High + Critical):** ${float(summary.get('arr_at_risk_usd', 0.0)):,.2f}",
            f"- **Probability-Weighted ARR at Risk:** ${float(summary.get('expected_arr_at_risk_usd', 0.0)):,.2f}",
            f"- **Total Positive Expected Save Value:** ${float(summary.get('total_expected_save_value_usd', 0.0)):,.2f}",
            f"- **Mean Churn Probability:** {float(summary.get('mean_churn_probability', 0.0)):.2%}",
            "",
            "## Risk Tier Breakdown",
            "",
            "| Risk Tier | Accounts | % Accounts | ARR (USD) | % ARR |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary.get("risk_tier_breakdown", []):
        lines.append(
            f"| {str(row['risk_tier']).title()} | {row['account_count']} | "
            f"{row['pct_accounts']:.2f}% | ${row['arr_usd']:,.2f} | {row['pct_arr']:.2f}% |"
        )

    lines.extend(["", "## Top Prioritized Accounts & Save Playbooks", ""])
    top_accts = summary.get("top_at_risk_accounts", [])
    if top_accts:
        lines.extend(
            [
                "| Account ID | Company | Tier | P(Churn) | ARR (USD) | ESV (USD) | Top Driver | Playbook | Channel |",
                "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |",
            ]
        )
        for acct in top_accts:
            lines.append(
                f"| {acct['account_id']} | {acct['company_name']} | {acct['risk_tier']} | "
                f"{acct['churn_probability']:.2%} | ${acct['arr_usd']:,.2f} | ${acct['expected_save_value']:,.2f} | "
                f"{acct['top_driver']} | {acct['playbook_name']} | {acct['channel']} |"
            )
    else:
        lines.append("No accounts scored.")

    shap_list = summary.get("global_shap_importance", [])
    if shap_list:
        lines.extend(["", "## Global SHAP Feature Importance", "", "| Feature | Mean |SHAP| |", "| --- | ---: |"])
        for item in shap_list:
            lines.append(f"| {item['feature']} | {float(item['mean_abs_shap']):.6f} |")

    metrics = summary.get("model_metrics", {})
    if metrics:
        lines.extend(["", "## Model Evaluation & Calibration Metrics", ""])
        for k, v in metrics.items():
            lines.append(f"- **{k}:** {v}")

    drift = summary.get("drift_summary", {})
    if drift:
        lines.extend(["", "## Drift Monitoring Status", ""])
        lines.append(f"- **Overall Status:** {drift.get('overall_status', 'unknown')}")
        lines.append(f"- **Alert Triggered:** {drift.get('alert_triggered', False)}")
        drifted = drift.get("drifted_features", [])
        lines.append(f"- **Drifted Features:** {', '.join(drifted) if drifted else 'None'}")

    if chart_paths:
        lines.extend(["", "## Visual Diagnostics", ""])
        for label, path in chart_paths.items():
            lines.append(f"- **{label}:** `{path.name}`")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{{ title }}</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 32px auto; max-width: 1080px; color: #0f172a; line-height: 1.5; padding: 0 20px; }
    h1 { color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }
    h2 { color: #1e293b; margin-top: 28px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin: 18px 0; }
    .kpi-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }
    .kpi-label { font-size: 12px; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }
    table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 14px; }
    th, td { border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }
    th { background: #f1f5f9; font-weight: 600; }
    .num { text-align: right; }
    .chart-box { margin: 18px 0; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; background: #ffffff; }
    .chart-box img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
    .notes { background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 16px; margin: 14px 0; }
  </style>
</head>
<body>
  <h1>{{ title }}</h1>
  {% if notes %}
  <div class="notes">{{ notes }}</div>
  {% endif %}

  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Accounts Scored</div><div class="kpi-value">{{ summary.total_accounts }}</div></div>
    <div class="kpi-card"><div class="kpi-label">High &amp; Critical Risk</div><div class="kpi-value">{{ summary.high_risk_accounts }}</div></div>
    <div class="kpi-card"><div class="kpi-label">ARR at Risk</div><div class="kpi-value">${{ "{:,.2f}".format(summary.arr_at_risk_usd) }}</div></div>
    <div class="kpi-card"><div class="kpi-label">Expected Save Value</div><div class="kpi-value">${{ "{:,.2f}".format(summary.total_expected_save_value_usd) }}</div></div>
  </div>

  <h2>Risk Tier Breakdown</h2>
  <table>
    <thead>
      <tr><th>Risk Tier</th><th class="num">Accounts</th><th class="num">% Accounts</th><th class="num">ARR (USD)</th><th class="num">% ARR</th></tr>
    </thead>
    <tbody>
      {% for row in summary.risk_tier_breakdown %}
      <tr>
        <td>{{ row.risk_tier | title }}</td>
        <td class="num">{{ row.account_count }}</td>
        <td class="num">{{ "%.2f"|format(row.pct_accounts) }}%</td>
        <td class="num">${{ "{:,.2f}".format(row.arr_usd) }}</td>
        <td class="num">{{ "%.2f"|format(row.pct_arr) }}%</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>Top Prioritized Accounts &amp; Save Playbooks</h2>
  <table>
    <thead>
      <tr><th>Account ID</th><th>Company</th><th>Tier</th><th class="num">P(Churn)</th><th class="num">ARR (USD)</th><th class="num">ESV (USD)</th><th>Top Driver</th><th>Playbook</th><th>Channel</th></tr>
    </thead>
    <tbody>
      {% for acct in summary.top_at_risk_accounts %}
      <tr>
        <td>{{ acct.account_id }}</td>
        <td>{{ acct.company_name }}</td>
        <td>{{ acct.risk_tier }}</td>
        <td class="num">{{ "%.2f"|format(acct.churn_probability * 100) }}%</td>
        <td class="num">${{ "{:,.2f}".format(acct.arr_usd) }}</td>
        <td class="num">${{ "{:,.2f}".format(acct.expected_save_value) }}</td>
        <td>{{ acct.top_driver }}</td>
        <td>{{ acct.playbook_name }}</td>
        <td>{{ acct.channel }}</td>
      </tr>
      {% else %}
      <tr><td colspan="9">No accounts scored.</td></tr>
      {% endfor %}
    </tbody>
  </table>

  {% if summary.global_shap_importance %}
  <h2>Global SHAP Feature Importance</h2>
  <table>
    <thead><tr><th>Feature</th><th class="num">Mean |SHAP|</th></tr></thead>
    <tbody>
      {% for item in summary.global_shap_importance %}
      <tr><td>{{ item.feature }}</td><td class="num">{{ "%.6f"|format(item.mean_abs_shap) }}</td></tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}

  {% if summary.model_metrics %}
  <h2>Model Evaluation &amp; Calibration</h2>
  <table>
    <thead><tr><th>Metric</th><th>Value</th></tr></thead>
    <tbody>
      {% for key, val in summary.model_metrics.items() %}
      <tr><td>{{ key }}</td><td>{{ val }}</td></tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}

  {% if summary.drift_summary %}
  <h2>Drift Monitoring Status</h2>
  <p><strong>Overall Status:</strong> {{ summary.drift_summary.get("overall_status", "unknown") }} |
     <strong>Alert Triggered:</strong> {{ summary.drift_summary.get("alert_triggered", False) }} |
     <strong>Drifted Features:</strong> {{ (summary.drift_summary.get("drifted_features", []) | join(", ")) or "None" }}</p>
  {% endif %}

  {% if embedded_charts %}
  <h2>Visual Diagnostics</h2>
  {% for chart in embedded_charts %}
  <div class="chart-box">
    <h3>{{ chart.label }}</h3>
    <img src="{{ chart.data_uri }}" alt="{{ chart.label }}" />
  </div>
  {% endfor %}
  {% endif %}
</body>
</html>
"""


def generate_html_report(
    summary: Mapping[str, Any],
    output_path: Path,
    *,
    title: str = "Executive Retention & Churn Risk Report",
    notes: str = "",
    chart_paths: Mapping[str, Path] | None = None,
) -> Path:
    """Render a standalone HTML retention report with Jinja2 autoescape=True and embedded charts."""
    env = Environment(
        autoescape=select_autoescape(
            enabled_extensions=("html", "htm", "xml"),
            default_for_string=True,
            default=True,
        )
    )
    template = env.from_string(_HTML_TEMPLATE)

    embedded_charts: list[dict[str, str]] = []
    if chart_paths:
        for label, path in chart_paths.items():
            uri = _encode_png_base64(path)
            if uri is not None:
                embedded_charts.append({"label": str(label), "data_uri": uri})

    html_text = template.render(
        title=title,
        notes=notes,
        summary=summary,
        embedded_charts=embedded_charts,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
    return output_path


def generate_pdf_report(
    summary: Mapping[str, Any],
    output_path: Path,
    *,
    title: str = "Executive Retention & Churn Risk Report",
    notes: str = "",
    chart_paths: Mapping[str, Path] | None = None,
) -> Path:
    """Render an executive retention PDF report using ReportLab with XML-escaped text."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(output_path), pagesize=letter, title=xml_escape(title))

    story: list[Any] = [
        Paragraph(xml_escape(title), styles["Title"]),
        Spacer(1, 0.15 * inch),
    ]
    if notes:
        story.append(Paragraph(xml_escape(notes), styles["BodyText"]))
        story.append(Spacer(1, 0.12 * inch))

    story.append(Paragraph("Portfolio KPI Summary", styles["Heading2"]))
    kpi_rows = [
        ["Metric", "Value"],
        ["Total Accounts Scored", str(summary.get("total_accounts", 0))],
        ["High & Critical Risk Accounts", str(summary.get("high_risk_accounts", 0))],
        ["Total Portfolio ARR", f"${float(summary.get('total_arr_usd', 0.0)):,.2f}"],
        ["ARR at Risk (High + Critical)", f"${float(summary.get('arr_at_risk_usd', 0.0)):,.2f}"],
        ["Total Expected Save Value", f"${float(summary.get('total_expected_save_value_usd', 0.0)):,.2f}"],
        ["Mean Churn Probability", f"{float(summary.get('mean_churn_probability', 0.0)):.2%}"],
    ]
    kpi_table = Table(kpi_rows, colWidths=[2.8 * inch, 3.4 * inch])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([kpi_table, Spacer(1, 0.18 * inch)])

    story.append(Paragraph("Risk Tier Breakdown", styles["Heading2"]))
    tier_rows = [["Risk Tier", "Accounts", "% Accounts", "ARR (USD)", "% ARR"]]
    for row in summary.get("risk_tier_breakdown", []):
        tier_rows.append(
            [
                xml_escape(str(row["risk_tier"]).title()),
                str(row["account_count"]),
                f"{row['pct_accounts']:.2f}%",
                f"${row['arr_usd']:,.2f}",
                f"{row['pct_arr']:.2f}%",
            ]
        )
    tier_table = Table(tier_rows, colWidths=[1.2 * inch, 1.0 * inch, 1.1 * inch, 1.6 * inch, 1.1 * inch])
    tier_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([tier_table, Spacer(1, 0.18 * inch)])

    top_accts = summary.get("top_at_risk_accounts", [])
    if top_accts:
        story.append(Paragraph("Top Prioritized Retention Accounts", styles["Heading2"]))
        acct_rows = [["Account", "Tier", "P(Churn)", "ARR", "ESV", "Playbook"]]
        for acct in top_accts[:10]:
            acct_rows.append(
                [
                    Paragraph(xml_escape(f"{acct['account_id']} ({acct['company_name']})"), styles["BodyText"]),
                    xml_escape(str(acct["risk_tier"])),
                    f"{acct['churn_probability']:.1%}",
                    f"${acct['arr_usd']:,.0f}",
                    f"${acct['expected_save_value']:,.0f}",
                    Paragraph(xml_escape(str(acct["playbook_name"])), styles["BodyText"]),
                ]
            )
        acct_table = Table(
            acct_rows,
            colWidths=[1.6 * inch, 0.7 * inch, 0.75 * inch, 0.85 * inch, 0.85 * inch, 1.75 * inch],
        )
        acct_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.extend([acct_table, Spacer(1, 0.18 * inch)])

    if chart_paths:
        story.append(Paragraph("Visual Diagnostics", styles["Heading2"]))
        for label, path in chart_paths.items():
            if path.exists():
                story.append(Paragraph(xml_escape(str(label)), styles["Heading3"]))
                story.append(RLImage(str(path), width=6.2 * inch, height=2.9 * inch))
                story.append(Spacer(1, 0.12 * inch))

    doc.build(story)
    return output_path


def generate_executive_retention_report(
    predictions_df: pd.DataFrame,
    output_dir: Path | str,
    *,
    report_slug: str = "executive_retention_report",
    title: str = "Executive Retention & Churn Risk Report",
    notes: str = "",
    global_shap_importance: Sequence[Mapping[str, Any]] | None = None,
    model_metrics: Mapping[str, Any] | None = None,
    drift_summary: Mapping[str, Any] | None = None,
    y_true: Sequence[int] | np.ndarray | None = None,
    y_prob: Sequence[float] | np.ndarray | None = None,
    top_n_accounts: int = 10,
) -> RetentionReportArtifacts:
    """Generate Markdown, standalone HTML, PDF, and matplotlib diagnostic charts safely."""
    safe_slug = validate_report_slug(report_slug)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = build_retention_summary(
        predictions_df,
        global_shap_importance=global_shap_importance,
        model_metrics=model_metrics,
        drift_summary=drift_summary,
        top_n_accounts=top_n_accounts,
    )

    shap_chart_path = resolve_output_path(out_dir, f"{safe_slug}_shap.png", allowed_extensions=(".png",))
    tier_chart_path = resolve_output_path(out_dir, f"{safe_slug}_risk_arr.png", allowed_extensions=(".png",))
    roc_chart_path = resolve_output_path(out_dir, f"{safe_slug}_calibration_roc.png", allowed_extensions=(".png",))

    plot_shap_importance_chart(summary["global_shap_importance"], shap_chart_path)
    plot_risk_tier_arr_chart(predictions_df, tier_chart_path)
    plot_calibration_roc_chart(y_true, y_prob, roc_chart_path, model_metrics=model_metrics)

    chart_paths = {
        "Global SHAP Importance": shap_chart_path,
        "Risk Tier & ARR Exposure": tier_chart_path,
        "Calibration & ROC Summary": roc_chart_path,
    }

    md_path = resolve_output_path(out_dir, f"{safe_slug}.md", allowed_extensions=(".md",))
    html_path = resolve_output_path(out_dir, f"{safe_slug}.html", allowed_extensions=(".html",))
    pdf_path = resolve_output_path(out_dir, f"{safe_slug}.pdf", allowed_extensions=(".pdf",))

    generate_markdown_report(summary, md_path, title=title, notes=notes, chart_paths=chart_paths)
    generate_html_report(summary, html_path, title=title, notes=notes, chart_paths=chart_paths)
    generate_pdf_report(summary, pdf_path, title=title, notes=notes, chart_paths=chart_paths)

    return RetentionReportArtifacts(
        report_slug=safe_slug,
        output_dir=out_dir,
        markdown_path=md_path,
        html_path=html_path,
        pdf_path=pdf_path,
        chart_paths=chart_paths,
        summary=summary,
    )

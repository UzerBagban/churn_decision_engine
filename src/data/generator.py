"""Synthetic B2B SaaS dataset generator for local development and testing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd


def generate_synthetic_accounts(n_accounts: int = 200, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic B2B SaaS account records with realistic ARR and tenure."""
    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc)
    tiers = rng.choice(["starter", "growth", "enterprise"], size=n_accounts, p=[0.45, 0.35, 0.20])
    industries = rng.choice(["fintech", "healthtech", "devtools", "ecommerce", "logistics"], size=n_accounts)
    arr_map = {"starter": (3000, 12000), "growth": (12000, 48000), "enterprise": (48000, 180000)}

    rows = []
    for idx in range(n_accounts):
        tier = str(tiers[idx])
        low, high = arr_map[tier]
        tenure = int(rng.integers(30, 1095))
        rows.append(
            {
                "account_id": f"acct_{idx:04d}",
                "company_name": f"Company {idx:04d}",
                "industry": str(industries[idx]),
                "plan_tier": tier,
                "arr_usd": round(float(rng.uniform(low, high)), 2),
                "seats_purchased": int(rng.integers(5, 250)),
                "tenure_days": tenure,
                "created_at": (now - timedelta(days=tenure)).isoformat(),
                "status": "active",
            }
        )
    return pd.DataFrame(rows)

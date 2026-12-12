"""Initial OLTP tables for PostgreSQL.

Revision ID: 0001_init_oltp
Revises:
Create Date: 2026-06-01 00:00:00+00:00
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union
from alembic import op

revision: str = "0001_init_oltp"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

MIGRATION_SQL = Path(__file__).resolve().parents[2] / "migrations" / "001_init_oltp.sql"


def upgrade() -> None:
    """Apply canonical OLTP DDL."""
    op.execute(MIGRATION_SQL.read_text(encoding="utf-8"))


def downgrade() -> None:
    """Drop canonical OLTP tables in reverse dependency order."""
    for table in (
        "audit_logs",
        "outreach_logs",
        "save_plays",
        "churn_predictions",
        "churn_labels",
        "churn_events",
        "support_tickets",
        "usage_events",
        "subscriptions",
        "accounts",
    ):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE;")

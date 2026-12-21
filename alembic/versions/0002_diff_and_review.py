"""add diff and review_markdown to nova_jobs

Revision ID: 0002_diff_and_review
Revises: 0001_initial
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_diff_and_review"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("nova_jobs", sa.Column("diff", sa.Text(), nullable=False, server_default=""))
    op.add_column("nova_jobs", sa.Column("review_markdown", sa.Text(), nullable=False, server_default=""))


def downgrade() -> None:
    op.drop_column("nova_jobs", "review_markdown")
    op.drop_column("nova_jobs", "diff")

"""initial nova_jobs and nova_job_events tables

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-21
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "nova_jobs",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("owner_login", sa.String(length=128), nullable=False, server_default=""),
        sa.Column("repo_root", sa.String(length=512), nullable=False),
        sa.Column("task", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="queued"),
        sa.Column("plan", sa.Text(), nullable=False, server_default=""),
        sa.Column("tests_passed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("test_retries", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_usd", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("final_answer", sa.Text(), nullable=False, server_default=""),
        sa.Column("pr_url", sa.String(length=512), nullable=False, server_default=""),
        sa.Column("error", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "nova_job_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "job_id",
            sa.Integer(),
            sa.ForeignKey("nova_jobs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("step", sa.String(length=64), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("data_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_nova_job_events_job_id", "nova_job_events", ["job_id"])


def downgrade() -> None:
    op.drop_index("ix_nova_job_events_job_id", table_name="nova_job_events")
    op.drop_table("nova_job_events")
    op.drop_table("nova_jobs")

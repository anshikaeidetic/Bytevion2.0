"""enable cost-saving optimization flags on existing orgs

Existing byte_optimization_settings rows created before these flags defaulted
on (or created via the bare-row path) are stuck with compression and the
reasoning governor disabled, and the ensure-settings path never heals an
existing row. Turn them on so live orgs get the per-request token savings.

Revision ID: 0066
Revises: 0065
Create Date: 2026-05-29
"""

from __future__ import annotations

from alembic import op

revision = "0066"
down_revision = "0065"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "UPDATE byte_optimization_settings "
        "SET compression_enabled = true, reasoning_governor_enabled = true "
        "WHERE compression_enabled = false OR reasoning_governor_enabled = false"
    )


def downgrade() -> None:
    # One-way data heal: re-disabling cost savings on downgrade is never wanted.
    pass

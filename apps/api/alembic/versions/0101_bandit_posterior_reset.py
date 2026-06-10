"""Reset router-bandit posteriors contaminated by lane-blind updates

Every single-lane precision pass used to book a dueling "efficiency won / strong lost" update
(the realized reward never consulted the served lane), so accumulated byte_router_policies
posteriors systematically overstate the efficiency arm. With the lane-aware update now live,
reset every row to the Beta(1,1) priors with zeroed counters: n_samples drops below the
min-samples floor, which disarms active Thompson perturbation for the scope until clean
evidence re-accumulates (decisions fall back to the Phase 1 point estimate — never worse).
Data-only; no schema change. The scope identity columns are preserved.

Revision ID: 0101
Revises: 0100
Create Date: 2026-06-10
"""

from __future__ import annotations

from alembic import op

revision = "0101"
down_revision = "0100"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "UPDATE byte_router_policies SET "
        "alpha_strong = 1.0, beta_strong = 1.0, alpha_eff = 1.0, beta_eff = 1.0, "
        "nudge_bias = 0.0, n_samples = 0, wins = 0, losses = 0, reward_sum = 0.0, "
        "version = version + 1"
    )


def downgrade() -> None:
    # The contaminated posteriors are not recoverable; the reset is one-way by design.
    pass

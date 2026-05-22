from __future__ import annotations

# Revision 0037 adds the method_ids_json column to byte_requests directly,
# so this revision has no schema work to perform. It is retained as an
# explicit no-op to keep the migration chain contiguous and to keep any
# database already stamped at revision 0038 valid. Earlier this file
# renamed method_ids_json on downgrade, which corrupted 0037's downgrade;
# that behaviour is removed here.

revision = "0038"
down_revision = "0037"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass

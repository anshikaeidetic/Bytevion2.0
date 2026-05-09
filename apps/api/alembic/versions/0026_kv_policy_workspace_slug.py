from alembic import context, op
import sqlalchemy as sa

revision = "0026_kv_policy_workspace_slug"
down_revision = "0025_byte_work_graph_receipts"
branch_labels = None
depends_on = None


def _indexes(conn: sa.engine.Connection) -> list[dict[str, object]]:
    inspector = sa.inspect(conn)
    try:
        return list(inspector.get_indexes("byte_kv_cache_policies"))
    except sa.exc.NoSuchTableError:
        return []


def upgrade() -> None:
    conn = op.get_bind()
    if context.is_offline_mode():
        op.drop_index("ix_byte_kv_cache_policies_slug", table_name="byte_kv_cache_policies")
        op.create_index("ix_byte_kv_cache_policies_slug", "byte_kv_cache_policies", ["slug"], unique=False)
        op.create_index("uq_byte_kv_cache_policies_org_slug_idx", "byte_kv_cache_policies", ["org_id", "slug"], unique=True)
        return

    if conn.dialect.name == "sqlite":
        rows = conn.execute(sa.text("PRAGMA index_list(byte_kv_cache_policies)")).fetchall()
        for row in rows:
            name = str(row[1])
            unique = int(row[2] or 0) == 1
            origin = str(row[3] or "") if len(row) > 3 else ""
            if name in {"ix_byte_kv_cache_policies_slug", "uq_byte_kv_cache_policies_org_slug_idx"}:
                op.drop_index(name, table_name="byte_kv_cache_policies")
                continue
            if not unique:
                continue
            if origin != "c":
                continue
            columns = [str(item[2]) for item in conn.execute(sa.text(f"PRAGMA index_info({name})")).fetchall()]
            if columns == ["slug"]:
                op.drop_index(name, table_name="byte_kv_cache_policies")
        duplicates = conn.execute(
            sa.text(
                """
                SELECT org_id, slug
                FROM byte_kv_cache_policies
                GROUP BY org_id, slug
                HAVING COUNT(*) > 1
                """
            )
        ).fetchall()
        for org_id, slug in duplicates:
            ids = [
                int(item[0])
                for item in conn.execute(
                    sa.text(
                        """
                        SELECT id
                        FROM byte_kv_cache_policies
                        WHERE org_id = :org_id AND slug = :slug
                        ORDER BY id ASC
                        """
                    ),
                    {"org_id": org_id, "slug": slug},
                ).fetchall()
            ]
            for dupe_id in ids[1:]:
                conn.execute(
                    sa.text("UPDATE byte_kv_cache_policies SET slug = :slug WHERE id = :id"),
                    {"slug": f"{slug}-{dupe_id}", "id": dupe_id},
                )
        op.create_index("ix_byte_kv_cache_policies_slug", "byte_kv_cache_policies", ["slug"], unique=False)
        op.create_index("uq_byte_kv_cache_policies_org_slug_idx", "byte_kv_cache_policies", ["org_id", "slug"], unique=True)
        return

    indexes = _indexes(conn)
    for index in indexes:
        if index.get("name") in {"ix_byte_kv_cache_policies_slug", "uq_byte_kv_cache_policies_org_slug_idx"}:
            op.drop_index(str(index["name"]), table_name="byte_kv_cache_policies")
        elif index.get("unique") and list(index.get("column_names") or []) == ["slug"]:
            op.drop_index(str(index["name"]), table_name="byte_kv_cache_policies")
    op.create_index("ix_byte_kv_cache_policies_slug", "byte_kv_cache_policies", ["slug"], unique=False)
    op.create_index("uq_byte_kv_cache_policies_org_slug_idx", "byte_kv_cache_policies", ["org_id", "slug"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_byte_kv_cache_policies_org_slug_idx", table_name="byte_kv_cache_policies")
    op.drop_index("ix_byte_kv_cache_policies_slug", table_name="byte_kv_cache_policies")
    op.create_index("ix_byte_kv_cache_policies_slug", "byte_kv_cache_policies", ["slug"], unique=True)

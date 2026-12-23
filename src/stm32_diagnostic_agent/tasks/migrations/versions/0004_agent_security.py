"""Add multi-user identities, device permissions, device scoping, and approval metadata."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004_agent_security"
down_revision = "0003_agent_events"


def upgrade():
    # Kept outside the ORM metadata used by migration 0001.
    op.create_table(
        "agent_users",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("clock_timestamp()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("clock_timestamp()")),
        sa.CheckConstraint("role IN ('viewer','engineer','approver','admin')", name="agent_user_role_valid"),
        sa.CheckConstraint("length(trim(id)) > 0", name="agent_user_id_nonempty"),
    )
    op.create_table(
        "agent_device_permissions",
        sa.Column("user_id", sa.Text(), sa.ForeignKey("agent_users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("device_id", sa.Text(), nullable=False),
        sa.Column("can_read", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("can_write", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("can_approve", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.PrimaryKeyConstraint("user_id", "device_id", name="agent_device_perm_pk"),
        sa.UniqueConstraint("user_id", "device_id", name="agent_device_perm_unique"),
        sa.CheckConstraint("device_id ~ '^SIM-[0-9]{3}$'", name="agent_device_perm_device_valid"),
    )
    op.add_column("agent_sessions", sa.Column("device_id", sa.Text(), nullable=True))
    op.add_column("agent_tasks", sa.Column("device_id", sa.Text(), nullable=True))
    op.create_index("agent_tasks_owner_status", "agent_tasks", ["owner", "status"])
    op.add_column("agent_approvals", sa.Column("approver_id", sa.Text(), nullable=True))
    op.add_column("agent_approvals", sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("agent_approvals", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("agent_approvals", sa.Column("summary", JSONB(), nullable=True))


def downgrade():
    raise RuntimeError("Restore a backup to remove security schema and multi-user permissions.")

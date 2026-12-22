"""Add the durable public task event stream."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0003_agent_events"
down_revision = "0002_checkpoint_provenance"


def upgrade():
    # Kept outside the ORM metadata used by migration 0001.
    op.create_table(
        "agent_events",
        sa.Column("event_id", sa.BigInteger(), sa.Identity(cache=1), primary_key=True),
        sa.Column("task_id", sa.Text(), sa.ForeignKey("agent_tasks.id"), nullable=False),
        sa.Column("trace_id", sa.Text()),
        sa.Column("sequence", sa.Integer()),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("data", JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("clock_timestamp()"),
                  nullable=False),
        sa.UniqueConstraint("task_id", "trace_id", "sequence", name="agent_event_progress_unique"),
        sa.CheckConstraint("jsonb_typeof(data) = 'object'", name="agent_event_object"),
        sa.CheckConstraint(
            "(kind IN ('node_completed','resumed','paused','finished','failed') "
            "AND trace_id IS NOT NULL AND sequence IS NOT NULL AND sequence > 0) OR "
            "(kind IN ('task_created','task_status_changed','cancel_requested','approval_decided') "
            "AND trace_id IS NULL AND sequence IS NULL)", name="agent_event_kind_fields",
        ),
    )
    op.create_index("agent_event_task_cursor", "agent_events", ["task_id", "event_id"])


def downgrade():
    raise RuntimeError("Restore a backup to remove durable task events.")

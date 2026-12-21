
"""Initial long-task schema and fenced PostgreSQL checkpoints."""
from alembic import op

from stm32_diagnostic_agent.tasks.checkpoints import CHECKPOINT_TABLES, FENCE_FUNCTION, open_saver
from stm32_diagnostic_agent.tasks.database import metadata

revision = "0001_tasks"
down_revision = None


def upgrade():
    metadata.create_all(op.get_bind())
    with op.get_context().autocommit_block():
        with open_saver(op.get_context().config.attributes["dsn"]) as saver:
            saver.setup()
    op.execute(FENCE_FUNCTION)
    for table in CHECKPOINT_TABLES:
        op.execute(f"""CREATE TRIGGER agent_checkpoint_fence BEFORE INSERT OR UPDATE OR DELETE
                       ON {table} FOR EACH ROW EXECUTE FUNCTION agent_check_checkpoint_owner()""")


def downgrade():
    raise RuntimeError("Restore a backup or use a new schema to remove persisted tasks.")

"""Fence writes before row locks and bind checkpoint provenance to the owner."""
from alembic import op

from stm32_diagnostic_agent.tasks.checkpoints import CHECKPOINT_TABLES

revision = "0002_checkpoint_provenance"
down_revision = "0001_tasks"


def upgrade():
    op.execute("ALTER TABLE checkpoint_writes ADD COLUMN agent_task_id text")
    # This migration runs offline. The old row trigger would reject the backfill.
    op.execute("ALTER TABLE checkpoint_writes DISABLE TRIGGER agent_checkpoint_fence")
    op.execute("""
        UPDATE checkpoint_writes AS w SET agent_task_id = c.metadata->>'business_task_id'
        FROM checkpoints AS c WHERE c.thread_id = w.thread_id
          AND c.checkpoint_ns = w.checkpoint_ns AND c.checkpoint_id = w.checkpoint_id
    """)
    op.execute("ALTER TABLE checkpoint_writes ENABLE TRIGGER agent_checkpoint_fence")
    op.execute("""
        CREATE FUNCTION agent_checkpoint_writer() RETURNS agent_tasks
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        DECLARE writer agent_tasks;
        BEGIN
            SELECT * INTO writer FROM agent_tasks
            WHERE id = current_setting('agent.id', true)
              AND worker = current_setting('agent.worker', true)
              AND token::text = current_setting('agent.token', true)
              AND trace = current_setting('agent.trace', true)
              AND status = 'RUNNING'
            FOR UPDATE;
            IF NOT FOUND OR writer.lease IS NULL OR writer.lease <= clock_timestamp() THEN
                RAISE EXCEPTION 'checkpoint ownership lost' USING ERRCODE = '55000';
            END IF;
            RETURN writer;
        END $$;
    """)
    op.execute("""
        CREATE FUNCTION agent_checkpoint_statement_guard() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        BEGIN
            IF TG_OP IN ('DELETE', 'TRUNCATE') THEN
                RAISE EXCEPTION 'checkpoint removal requires offline maintenance' USING ERRCODE = '55000';
            END IF;
            PERFORM agent_checkpoint_writer();
            RETURN NULL;
        END $$;
    """)
    op.execute("""
        CREATE OR REPLACE FUNCTION agent_check_checkpoint_owner() RETURNS trigger
        LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
        DECLARE
            writer agent_tasks;
            parent_task text;
        BEGIN
            writer := agent_checkpoint_writer();
            IF NEW.thread_id <> writer.thread_id
               OR (TG_OP = 'UPDATE' AND NEW.thread_id <> OLD.thread_id) THEN
                RAISE EXCEPTION 'checkpoint thread mismatch' USING ERRCODE = '55000';
            END IF;
            IF TG_TABLE_NAME = 'checkpoints' THEN
                IF NEW.checkpoint->>'id' IS DISTINCT FROM NEW.checkpoint_id OR EXISTS (
                    SELECT 1 FROM checkpoint_writes
                    WHERE thread_id = NEW.thread_id AND checkpoint_id = NEW.checkpoint_id
                      AND checkpoint_ns = NEW.checkpoint_ns AND agent_task_id IS DISTINCT FROM writer.id
                ) THEN
                    RAISE EXCEPTION 'checkpoint identity mismatch' USING ERRCODE = '55000';
                END IF;
                IF TG_OP = 'UPDATE' AND (
                    OLD.metadata->>'business_task_id' IS DISTINCT FROM writer.id
                    OR NEW.checkpoint_id <> OLD.checkpoint_id
                    OR NEW.checkpoint_ns <> OLD.checkpoint_ns
                    OR NEW.parent_checkpoint_id IS DISTINCT FROM OLD.parent_checkpoint_id
                ) THEN
                    RAISE EXCEPTION 'checkpoint history mismatch' USING ERRCODE = '55000';
                END IF;
                NEW.metadata := COALESCE(NEW.metadata, '{}'::jsonb) || jsonb_build_object(
                    'business_task_id', writer.id, 'execution_token', writer.token,
                    'attempt_trace_id', writer.trace
                );
            ELSIF TG_TABLE_NAME = 'checkpoint_writes' THEN
                IF TG_OP = 'UPDATE' AND (
                    NEW.checkpoint_id <> OLD.checkpoint_id OR NEW.checkpoint_ns <> OLD.checkpoint_ns
                    OR NEW.task_id <> OLD.task_id OR NEW.idx <> OLD.idx
                    OR OLD.agent_task_id IS DISTINCT FROM writer.id
                ) THEN
                    RAISE EXCEPTION 'pending write history mismatch' USING ERRCODE = '55000';
                END IF;
                SELECT metadata->>'business_task_id' INTO parent_task FROM checkpoints
                WHERE thread_id = NEW.thread_id AND checkpoint_id = NEW.checkpoint_id
                  AND checkpoint_ns = NEW.checkpoint_ns;
                IF FOUND AND parent_task IS DISTINCT FROM writer.id THEN
                    RAISE EXCEPTION 'pending write history mismatch' USING ERRCODE = '55000';
                END IF;
                NEW.agent_task_id := writer.id;
            ELSIF TG_OP = 'UPDATE' THEN
                RAISE EXCEPTION 'checkpoint blobs are immutable' USING ERRCODE = '55000';
            END IF;
            RETURN NEW;
        END $$;
    """)
    for table in CHECKPOINT_TABLES:
        op.execute(f"""CREATE TRIGGER agent_checkpoint_statement_fence
                       BEFORE INSERT OR UPDATE OR DELETE OR TRUNCATE ON {table}
                       FOR EACH STATEMENT EXECUTE FUNCTION agent_checkpoint_statement_guard()""")


def downgrade():
    raise RuntimeError("Checkpoint provenance enforcement cannot be downgraded in place.")

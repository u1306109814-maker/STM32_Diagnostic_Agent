
"""Dedicated saver connections with database-enforced write fencing."""
from contextlib import contextmanager

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from stm32_diagnostic_agent.agent.loop import ToolTrace
from stm32_diagnostic_agent.rag.context import SourceReference


def serializer():
    return JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=[
        (cls.__module__, cls.__name__) for cls in (ToolTrace, SourceReference)
    ])


@contextmanager
def open_saver(dsn, job=None):
    with psycopg.connect(dsn, autocommit=True, prepare_threshold=0, connect_timeout=5) as conn:
        if job:
            for field in ("id", "worker", "token", "trace"):
                conn.execute("SELECT set_config(%s,%s,false)", (f"agent.{field}", str(job[field])))
        yield PostgresSaver(conn, serde=serializer())


FENCE_FUNCTION = """
CREATE FUNCTION agent_check_checkpoint_owner() RETURNS trigger LANGUAGE plpgsql
SET search_path FROM CURRENT AS $$
DECLARE
    valid_until timestamptz;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'checkpoint deletion requires offline maintenance';
    END IF;
    IF TG_OP = 'UPDATE' AND NEW.thread_id <> OLD.thread_id THEN
        RAISE EXCEPTION 'cannot move checkpoint to another thread';
    END IF;
    SELECT lease INTO valid_until FROM agent_tasks
    WHERE id = current_setting('agent.id',true)
      AND worker = current_setting('agent.worker',true)
      AND token::text = current_setting('agent.token',true)
      AND trace = current_setting('agent.trace',true)
      AND thread_id = NEW.thread_id AND status = 'RUNNING'
    FOR UPDATE;
    IF NOT FOUND OR valid_until IS NULL OR valid_until <= clock_timestamp() THEN
        RAISE EXCEPTION 'checkpoint ownership lost' USING ERRCODE = '55000';
    END IF;
    RETURN NEW;
END $$;
"""

CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")

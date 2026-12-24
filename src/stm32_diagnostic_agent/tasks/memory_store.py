"""Worker-owned synchronous Store and explicitly invoked initialization."""
import os
from contextlib import contextmanager

from langgraph.store.postgres import PostgresStore


@contextmanager
def open_memory_store(dsn):
    with PostgresStore.from_conn_string(dsn) as store:
        with store.conn.cursor() as cursor:
            cursor.execute("SELECT to_regclass('store') AS store, to_regclass('store_migrations') AS migrations")
            row = cursor.fetchone()
            if not row["store"] or not row["migrations"]:
                raise RuntimeError("memory_store_not_initialized")
        yield store


def initialize_memory_store(dsn):
    """Run once under a session lock, independently from startup and Alembic."""
    with PostgresStore.from_conn_string(dsn) as store:
        store.conn.execute("SELECT pg_advisory_lock(hashtextextended(current_database() || ':' || current_schema(), 737))")
        store.setup()
        # Closing the connection releases the session lock even after a setup error.


if __name__ == "__main__":
    initialize_memory_store(os.environ["STM32_TASK_DSN"])

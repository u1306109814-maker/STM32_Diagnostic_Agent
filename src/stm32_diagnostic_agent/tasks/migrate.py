
"""Apply the service schema explicitly before starting any HTTP workers."""
import os
from pathlib import Path

from alembic import command
from alembic.config import Config

from stm32_diagnostic_agent.tasks.database import Repository


def migrate(dsn):
    repo = Repository(dsn)
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).with_name("migrations")))
    config.attributes["dsn"] = dsn
    try:
        with repo.engine.connect() as conn:
            config.attributes["connection"] = conn
            command.upgrade(config, "head")
    finally:
        repo.engine.dispose()


if __name__ == "__main__":
    migrate(os.environ["STM32_TASK_DSN"])

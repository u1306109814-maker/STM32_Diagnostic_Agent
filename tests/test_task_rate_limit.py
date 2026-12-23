"""Shared Redis fixed-window acceptance."""
from concurrent.futures import ThreadPoolExecutor
import os
import socket
import sys
from urllib.parse import urlsplit
import time
from uuid import uuid4

import pytest
from tests.test_mcp_client import ORIGINAL_CONNECT

pytest.importorskip("redis")
from stm32_diagnostic_agent.tasks.rate_limit import FixedWindowRateLimiter


@pytest.fixture
def allow_redis(monkeypatch):
    url = urlsplit(os.environ["STM32_TASK_TEST_REDIS"])
    previous = socket.socket.connect

    def connect(sock, address):
        if address == (url.hostname, url.port) or (
            sys._getframe(1).f_code is getattr(socket.socketpair, "__code__", None)
            and address[0] == "127.0.0.1"
        ):
            return ORIGINAL_CONNECT(sock, address)
        return previous(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.mark.skipif(not os.getenv("STM32_TASK_TEST_REDIS"), reason="Redis required")
def test_shared_window_has_atomic_limit_and_expires(allow_redis):
    url = os.environ["STM32_TASK_TEST_REDIS"]
    namespace = "stm32-6772-" + uuid4().hex
    first, second = [FixedWindowRateLimiter(url, namespace=namespace, window_seconds=2) for _ in range(2)]
    try:
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda n: (first, second)[n % 2].check("user"), range(30)))
        assert sum(result.allowed for result in results) == 10
        assert all(1 <= result.retry_after <= 2 for result in results)
        time.sleep(2.1)
        assert second.check("user").allowed
    finally:
        first.close()
        second.close()

def _redis_process(url, namespace, start, output):
    limiter = FixedWindowRateLimiter(url, namespace=namespace, window_seconds=20)
    try:
        start.wait(20)
        output.put(sum(limiter.check("shared-user").allowed for _ in range(10)))
    finally:
        limiter.close()


@pytest.mark.skipif(not os.getenv("STM32_TASK_TEST_REDIS"), reason="Redis required")
def test_independent_processes_share_the_rate_limit():
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    start, output = ctx.Event(), ctx.Queue()
    url = os.environ["STM32_TASK_TEST_REDIS"]
    namespace = "stm32-6772-" + uuid4().hex
    children = [ctx.Process(target=_redis_process, args=(url, namespace, start, output)) for _ in range(2)]
    for child in children:
        child.start()
    try:
        start.set()
        assert sum(output.get(timeout=25) for _ in children) == 10
    finally:
        for child in children:
            child.join(10)
            if child.is_alive():
                child.terminate()
                child.join(5)
        output.close()
    assert [child.exitcode for child in children] == [0, 0]

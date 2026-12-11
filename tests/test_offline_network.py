import socket

import httpx
import pytest


def test_real_http_transport_and_direct_socket_cannot_leave_test_process():
    with pytest.raises(RuntimeError, match="Network disabled"):
        httpx.get("https://example.invalid", trust_env=False)
    with socket.socket() as connection:
        with pytest.raises(RuntimeError, match="Network disabled"):
            connection.connect(("127.0.0.1", 9))

"""Unit tests cannot access the network, including during test collection."""

import socket

import pytest


def _network_disabled(*args, **kwargs):
    raise RuntimeError("Network disabled in tests; use local fixtures or httpx.MockTransport")


def pytest_configure(config):
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    patch.setenv("HAYSTACK_TELEMETRY_ENABLED", "false")
    for name in ("create_connection", "getaddrinfo"):
        patch.setattr(socket, name, _network_disabled)
    for name in ("connect", "connect_ex", "sendto"):
        patch.setattr(socket.socket, name, _network_disabled)

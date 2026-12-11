"""Disable networking before importing experiment dependencies."""

import os
import socket

ATTEMPTS = 0


def _blocked(*args, **kwargs):
    global ATTEMPTS
    ATTEMPTS += 1
    raise RuntimeError("Network disabled for this offline experiment")


def block_network():
    os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "false"
    os.environ["RAGRAG_CACHE_ONLY"] = "1"
    for name in ("create_connection", "getaddrinfo"):
        setattr(socket, name, _blocked)
    for name in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, name, _blocked)

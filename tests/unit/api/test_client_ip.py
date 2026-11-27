from __future__ import annotations

import ipaddress
from types import SimpleNamespace

import pytest
from starlette.datastructures import State
from starlette.requests import Request

from yolo_factory.auth.middleware import (
    client_ip,
    trusted_proxy_networks_from_environment,
)


def make_request(peer: str, headers: dict[str, str] | None = None, networks=None):
    state = State()
    if networks is not None:
        state.trusted_proxy_networks = networks
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/auth/login",
        "headers": [
            (name.lower().encode(), value.encode()) for name, value in (headers or {}).items()
        ],
        "query_string": b"",
        "server": ("testserver", 80),
        "scheme": "http",
        "client": (peer, 50000),
        "app": SimpleNamespace(state=state),
    }
    return Request(scope)


TRUSTED = (ipaddress.ip_network("10.0.0.0/8"),)


def test_untrusted_peer_ignores_forwarding_headers() -> None:
    request = make_request(
        "203.0.113.7",
        {"x-real-ip": "198.51.100.1", "x-forwarded-for": "198.51.100.2"},
        TRUSTED,
    )
    assert client_ip(request) == "203.0.113.7"


def test_trusted_peer_uses_real_ip() -> None:
    request = make_request("10.0.0.5", {"x-real-ip": "198.51.100.1"}, TRUSTED)
    assert client_ip(request) == "198.51.100.1"


def test_trusted_peer_ignores_malformed_real_ip() -> None:
    request = make_request("10.0.0.5", {"x-real-ip": "not-an-ip"}, TRUSTED)
    assert client_ip(request) == "10.0.0.5"


def test_forwarded_for_walks_from_the_right() -> None:
    request = make_request(
        "10.0.0.5", {"x-forwarded-for": "1.2.3.4, 198.51.100.9"}, TRUSTED
    )
    assert client_ip(request) == "198.51.100.9"


def test_forwarded_for_skips_trusted_hops() -> None:
    request = make_request(
        "10.0.0.5", {"x-forwarded-for": "198.51.100.9, 10.9.9.9"}, TRUSTED
    )
    assert client_ip(request) == "198.51.100.9"


def test_forwarded_for_malformed_rightmost_falls_back_to_peer() -> None:
    request = make_request(
        "10.0.0.5", {"x-forwarded-for": "198.51.100.9, not-an-ip"}, TRUSTED
    )
    assert client_ip(request) == "10.0.0.5"


def test_ipv6_proxy_and_bracketed_hop() -> None:
    request = make_request(
        "::1", {"x-forwarded-for": "[2001:db8::1]:443"}, (ipaddress.ip_network("::1/128"),)
    )
    assert client_ip(request) == "2001:db8::1"


def test_missing_client_returns_none() -> None:
    request = make_request("10.0.0.5", networks=TRUSTED)
    request.scope.pop("client")
    assert client_ip(request) is None


def test_defaults_cover_loopback_and_private_networks() -> None:
    networks = trusted_proxy_networks_from_environment({})
    addresses = {str(network) for network in networks}
    assert "127.0.0.0/8" in addresses
    assert "::1/128" in addresses
    assert "172.16.0.0/12" in addresses


def test_environment_overrides_defaults() -> None:
    networks = trusted_proxy_networks_from_environment(
        {"AUTH_TRUSTED_PROXIES": "198.51.100.0/24, 10.0.0.0/8"}
    )
    assert networks == (
        ipaddress.ip_network("198.51.100.0/24"),
        ipaddress.ip_network("10.0.0.0/8"),
    )


def test_invalid_network_is_rejected() -> None:
    with pytest.raises(ValueError, match="AUTH_TRUSTED_PROXIES"):
        trusted_proxy_networks_from_environment({"AUTH_TRUSTED_PROXIES": "10.0.0.0/8, nope"})

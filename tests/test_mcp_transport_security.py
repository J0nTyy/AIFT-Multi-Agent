"""The optional MCP HTTP adapter must not expose unauthenticated remote tools."""

import asyncio

import pytest

import aift_mcp
from app.automation.mcp_factory import build_mcp_server


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20", "example.com", "localhost.", ""])
def test_mcp_factory_rejects_remote_or_ambiguous_bind_host(host):
    with pytest.raises(ValueError, match="local-only"):
        build_mcp_server(transport_host=host)


@pytest.mark.parametrize("port", [0, 65536, True, "8765"])
def test_mcp_factory_rejects_invalid_port(port):
    with pytest.raises(ValueError, match="port"):
        build_mcp_server(transport_port=port)


def test_direct_http_runner_cannot_bypass_cli_bind_guard():
    with pytest.raises(aift_mcp.MCPStartupError, match="local-only"):
        aift_mcp._build_and_run_server("streamable-http", host="0.0.0.0")


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.0.0.2"])
def test_real_mcp_sdk_rejects_host_and_origin_attacks(host):
    pytest.importorskip("mcp")
    from mcp.server.transport_security import TransportSecurityMiddleware
    from starlette.requests import HTTPConnection

    server = build_mcp_server(run_manager=object(), transport_host=host, transport_port=8766)
    settings = server.settings.transport_security
    assert settings.enable_dns_rebinding_protection is True
    assert not any("*" in item for item in settings.allowed_hosts + settings.allowed_origins)
    middleware = TransportSecurityMiddleware(settings)
    header_host = f"[{host}]:8766" if ":" in host else f"{host}:8766"

    def validate(host_header, origin=None):
        headers = [(b"host", host_header.encode()), (b"content-type", b"application/json")]
        if origin is not None:
            headers.append((b"origin", origin.encode()))
        connection = HTTPConnection({"type": "http", "headers": headers})
        return asyncio.run(middleware.validate_request(connection, is_post=True))

    assert validate(header_host) is None
    assert validate(header_host, f"http://{header_host}") is None
    assert validate("attacker.invalid:8766").status_code == 421
    assert validate(header_host, "https://attacker.invalid").status_code == 403
    assert validate(header_host, "null").status_code == 403
    assert validate(header_host, "http://localhost:9999").status_code == 403


def test_mcp_http_default_port_origin_uses_browser_serialization():
    pytest.importorskip("mcp")
    server = build_mcp_server(run_manager=object(), transport_port=80)
    settings = server.settings.transport_security
    assert "localhost" in settings.allowed_hosts
    assert "http://localhost" in settings.allowed_origins

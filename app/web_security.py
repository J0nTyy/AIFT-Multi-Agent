"""Local-only HTTP boundaries for the unauthenticated forensic workstation UI.

Loopback binding alone does not stop a hostile web page from addressing a
local server. Validate the peer, Host, and browser origin before routes can
read evidence or change state. These checks are not multi-user authentication.
"""

from __future__ import annotations

import ipaddress
import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from flask import Flask


def is_loopback_host(host: object) -> bool:
    """Accept localhost or a literal loopback IP, without resolving DNS."""
    if not isinstance(host, str) or not host or host != host.strip() or "%" in host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def _canonical_host(host: str) -> str:
    """Normalize IP spelling and domain case for exact origin comparison."""
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return host.lower()


def _origin(value: str) -> tuple[str, str, int] | None:
    """Parse a strict HTTP(S) origin, rejecting credentials and URL suffixes."""
    if not value or any(char.isspace() or ord(char) < 32 for char in value):
        return None
    if any(char in value for char in "\\%?#"):
        return None
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            return None
        if re.fullmatch(r"(?:\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9.-]+)(?::[0-9]+)?", parsed.netloc) is None:
            return None
        port = parsed.port
        if port is None:
            port = 443 if parsed.scheme == "https" else 80
        if not 1 <= port <= 65535 or parsed.netloc.endswith(":"):
            return None
        return parsed.scheme, _canonical_host(parsed.hostname), port
    except ValueError:
        return None


def register_web_security(app: Flask, host: str) -> None:
    """Reject remote deployment and install guards before application routes."""
    from flask import jsonify, request

    if not is_loopback_host(host):
        raise ValueError(
            "AIFT's web interface is local-only because it has no user authentication. "
            "Set server.host to 127.0.0.1, localhost, or ::1. "
            "The Ollama server may still run on another machine."
        )
    allowed_hosts = {"localhost", "127.0.0.1", "::1", _canonical_host(host)}
    forwarded_headers = (
        "Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto",
        "X-Forwarded-Port", "X-Forwarded-Prefix",
    )

    @app.before_request
    def _local_request_boundary() -> tuple | None:
        # Never trust forwarding headers: the local UI does not support a
        # reverse proxy that could turn a remote user into a loopback peer.
        if any(header in request.headers for header in forwarded_headers):
            return jsonify({"error": "Forwarded requests are not supported."}), 403
        if not is_loopback_host(request.remote_addr) or request.remote_addr.lower() == "localhost":
            return jsonify({"error": "AIFT accepts local connections only."}), 403

        # Parse the raw Host header rather than trusting URL reconstruction,
        # which can discard malformed characters or reinterpret an authority.
        authority = request.environ.get("HTTP_HOST", "")
        current_origin = _origin(f"{request.scheme}://{authority}")
        if current_origin is None or current_origin[1] not in allowed_hosts:
            return jsonify({"error": "Invalid or untrusted Host header."}), 400

        fetch_site = request.headers.get("Sec-Fetch-Site")
        if fetch_site is not None and fetch_site.lower() not in {"same-origin", "none"}:
            return jsonify({"error": "Cross-origin browser requests are not allowed."}), 403

        origin_header = request.headers.get("Origin")
        if origin_header is not None and _origin(origin_header) != current_origin:
            return jsonify({"error": "Cross-origin browser requests are not allowed."}), 403
        return None

    @app.after_request
    def _security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        # App scripts are repository-local. Inline styles are used by the
        # report template and UI positioning, but inline scripts are forbidden.
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
            "connect-src 'self'; object-src 'none'; base-uri 'none'; "
            "frame-ancestors 'none'; form-action 'self'"
        )
        if not request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, private"
            response.headers["Pragma"] = "no-cache"
        return response

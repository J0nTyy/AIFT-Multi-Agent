"""Regression tests for local web access, DNS rebinding, and browser origins."""

from unittest.mock import patch

import pytest

from app import create_app
from app.utils.config import get_default_config


@pytest.fixture
def app():
    application = create_app(config=get_default_config())
    application.testing = True

    @application.post("/api/security-test")
    def security_test():
        return {"changed": True}

    return application


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20", "example.com", "localhost.evil", "", None])
def test_remote_web_configuration_cannot_start(host):
    config = get_default_config()
    config["server"]["host"] = host
    with pytest.raises(ValueError, match="local-only"):
        create_app(config=config)


@pytest.mark.parametrize("base_url,peer", [
    ("http://localhost:5000", "127.0.0.1"),
    ("http://127.0.0.1:5000", "127.0.0.1"),
    ("http://[::1]:5000", "::1"),
    ("http://[0:0:0:0:0:0:0:1]:5000", "::ffff:127.0.0.1"),
])
def test_local_ipv4_ipv6_and_same_origin_browser_access(app, base_url, peer):
    response = app.test_client().get(
        "/api/csrf-token", base_url=base_url,
        headers={"Origin": base_url, "Sec-Fetch-Site": "same-origin"},
        environ_overrides={"REMOTE_ADDR": peer},
    )
    assert response.status_code == 200
    assert response.json["csrf_token"] == app.config["CSRF_TOKEN"]


def test_configured_alternate_loopback_address_is_allowed():
    config = get_default_config()
    config["server"]["host"] = "127.0.0.2"
    client = create_app(config=config).test_client()
    assert client.get("/api/csrf-token", base_url="http://127.0.0.2:5000").status_code == 200


@pytest.mark.parametrize("host", [
    "attacker.invalid:5000", "localhost.attacker.invalid", "localhost.",
    "127.0.0.1.attacker.invalid", "localhost@attacker.invalid", "attacker.invalid@localhost",
    "localhost/", "localhost?", "localhost#", "localhost:", "localhost:65536",
    "localhost:0", "localhost:abc", "localhost,attacker.invalid", "localhost%00",
    "[::1]attacker.invalid", "[::1].attacker.invalid", "[::1", "",
])
def test_untrusted_and_malformed_host_cannot_read_csrf_token(app, host):
    response = app.test_client().get("/api/csrf-token", environ_overrides={"HTTP_HOST": host})
    assert response.status_code == 400
    assert "csrf_token" not in response.get_data(as_text=True)


@pytest.mark.parametrize("peer", ["192.168.1.20", "8.8.8.8", "::ffff:192.168.1.20", "localhost", "LOCALHOST", "", None])
def test_remote_or_missing_peer_cannot_read_settings(app, peer):
    response = app.test_client().get("/api/settings", environ_overrides={"REMOTE_ADDR": peer})
    assert response.status_code == 403


@pytest.mark.parametrize("header", [
    "Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto",
    "X-Forwarded-Port", "X-Forwarded-Prefix",
])
def test_forwarded_requests_cannot_impersonate_local_browser(app, header):
    assert app.test_client().get("/api/csrf-token", headers={header: "localhost"}).status_code == 403


@pytest.mark.parametrize("headers", [
    {"Origin": "https://attacker.invalid"}, {"Origin": "null"}, {"Origin": ""},
    {"Origin": "http://localhost:5001"}, {"Origin": "http://127.0.0.1:5000"},
    {"Origin": "http://localhost:5000/"}, {"Origin": "http://localhost:5000?"},
    {"Origin": "http://localhost:5000 http://attacker.invalid"},
    {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"},
    {"Origin": "http://localhost:5000", "Sec-Fetch-Site": "cross-site"},
])
def test_cross_origin_multipart_cannot_start_automation(app, headers):
    with patch("app.routes.automation.ROUTE_RUN_MANAGER.start_run") as start:
        response = app.test_client().post(
            "/api/automation/run", base_url="http://localhost:5000", headers=headers,
            data={"evidence_path": "synthetic.e01", "prompt": "Synthetic review"},
            content_type="multipart/form-data",
        )
    assert response.status_code == 403
    start.assert_not_called()


def test_cross_origin_reads_are_also_rejected(app):
    client = app.test_client()
    for path in ("/api/csrf-token", "/api/settings", "/api/automation/runs"):
        assert client.get(path, headers={"Origin": "null"}).status_code == 403


@pytest.mark.parametrize("headers", [{}, {"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"}])
def test_local_programmatic_and_same_origin_automation_remain_supported(app, headers):
    with patch("app.routes.automation.ROUTE_RUN_MANAGER.start_run", return_value={"run_id": "synthetic"}) as start:
        response = app.test_client().post(
            "/api/automation/run", headers=headers,
            json={"evidence_path": "synthetic.e01", "prompt": "Synthetic review"},
        )
    assert response.status_code == 202
    start.assert_called_once()


def test_existing_gui_csrf_still_required_and_nonascii_token_fails_closed(app):
    client = app.test_client()
    headers = {"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"}
    assert client.post("/api/security-test", headers=headers).status_code == 403
    assert client.post("/api/security-test", headers={**headers, "X-CSRF-Token": "é"}).status_code == 403
    response = client.post("/api/security-test", headers={**headers, "X-CSRF-Token": app.config["CSRF_TOKEN"]})
    assert response.status_code == 200
    assert response.json["changed"] is True


def test_sensitive_responses_and_errors_have_defensive_headers(app):
    for path in ("/", "/api/csrf-token", "/api/settings", "/missing-page"):
        response = app.test_client().get(path)
        assert response.headers["Cache-Control"] == "no-store, private"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Referrer-Policy"] == "no-referrer"
        assert "script-src 'self';" in response.headers["Content-Security-Policy"]
        assert "object-src 'none'" in response.headers["Content-Security-Policy"]
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]

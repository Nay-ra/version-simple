import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from dashboard import (
    app,
    _has_valid_session,
    _local_demo_enabled,
    _make_session_token,
    _same_origin,
    _valid_session_token,
)


class DashboardSecurityTests(unittest.TestCase):
    def test_signed_session_token_expires_and_rejects_tampering(self):
        secret = "s" * 40
        token = _make_session_token(secret, now=1000)
        encoded_payload, encoded_signature = token.split(".", 1)
        changed_signature = ("A" if encoded_signature[0] != "A" else "B") + encoded_signature[1:]

        self.assertTrue(_valid_session_token(token, secret, now=1001))
        self.assertFalse(_valid_session_token(token, "x" * 40, now=1001))
        self.assertFalse(
            _valid_session_token(f"{encoded_payload}.{changed_signature}", secret, now=1001)
        )
        self.assertFalse(_valid_session_token(token, secret, now=1000 + 12 * 60 * 60))

    def test_same_origin_requires_matching_host_and_http_scheme(self):
        self.assertTrue(_same_origin("https://demo.example", "demo.example"))
        self.assertTrue(_same_origin("http://127.0.0.1:8000", "127.0.0.1:8000"))
        self.assertFalse(_same_origin("https://attacker.example", "demo.example"))
        self.assertFalse(_same_origin("file://demo.example", "demo.example"))
        self.assertFalse(_same_origin(None, "demo.example"))

    def test_local_demo_skips_login_only_for_loopback_requests(self):
        with patch.dict(os.environ, {"LOCAL_DEMO_MODE": "true"}):
            self.assertTrue(_local_demo_enabled("127.0.0.1", "127.0.0.1:8000"))
            self.assertTrue(_has_valid_session(None, "127.0.0.1", "localhost:8000"))
            self.assertFalse(_has_valid_session(None, "192.168.1.10", "192.168.1.10:8000"))
            self.assertFalse(_has_valid_session(None, "127.0.0.1", "demo.example"))

    def test_password_login_sets_http_only_cookie_and_logout_clears_session(self):
        environment = {
            "APP_PASSWORD": "safe-demo-password",
            "SESSION_SECRET": "k" * 40,
            "COOKIE_SECURE": "false",
        }
        with patch.dict(os.environ, environment):
            with TestClient(app, base_url="http://testserver") as client:
                self.assertFalse(client.get("/api/session").json()["authenticated"])
                response = client.post(
                    "/api/login",
                    headers={"Origin": "http://testserver"},
                    json={"password": "safe-demo-password"},
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn("httponly", response.headers["set-cookie"].lower())
                self.assertTrue(client.get("/api/session").json()["authenticated"])
                self.assertEqual(
                    client.post(
                        "/api/logout",
                        headers={"Origin": "http://testserver"},
                    ).status_code,
                    200,
                )
                self.assertFalse(client.get("/api/session").json()["authenticated"])

    def test_login_rejects_bad_password_and_cross_origin_request(self):
        environment = {
            "APP_PASSWORD": "safe-demo-password",
            "SESSION_SECRET": "k" * 40,
        }
        with patch.dict(os.environ, environment):
            with TestClient(app, base_url="http://testserver") as client:
                bad_password = client.post(
                    "/api/login",
                    headers={"Origin": "http://testserver"},
                    json={"password": "wrong-password-123"},
                )
                self.assertEqual(bad_password.status_code, 401)
                cross_origin = client.post(
                    "/api/login",
                    headers={"Origin": "https://attacker.example"},
                    json={"password": "safe-demo-password"},
                )
                self.assertEqual(cross_origin.status_code, 403)

    def test_websocket_rejects_unauthenticated_client_before_loading_models(self):
        environment = {
            "APP_PASSWORD": "safe-demo-password",
            "SESSION_SECRET": "k" * 40,
        }
        with patch.dict(os.environ, environment):
            with TestClient(app, base_url="http://testserver") as client:
                with self.assertRaises(WebSocketDisconnect):
                    with client.websocket_connect(
                        "/ws",
                        headers={"origin": "http://testserver"},
                    ):
                        pass


if __name__ == "__main__":
    unittest.main()

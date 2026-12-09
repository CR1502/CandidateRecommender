"""
Unit tests for URL enrichment: SSRF guard, domain skipping, and timeouts.
No real network access — DNS and HTTP are mocked.
"""

import http.server
import socket
import threading
import time
from unittest.mock import Mock, patch

import pytest
from urllib3.exceptions import NewConnectionError

from candidate_recommender.core import enricher


def _resolve_to(ip):
    """Fake getaddrinfo that resolves every host to `ip`."""
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    return lambda host, port, *a, **k: [(family, socket.SOCK_STREAM, 6, "", (ip, 0))]


class TestIsPublicUrl:
    @pytest.mark.parametrize(
        "ip",
        [
            "127.0.0.1",
            "10.0.0.5",
            "192.168.1.1",
            "172.16.0.1",
            "169.254.169.254",
            "0.0.0.0",
            "::1",
            "fd00::1",
        ],
    )
    def test_rejects_non_public_addresses(self, ip):
        with patch("candidate_recommender.core.enricher.socket.getaddrinfo", _resolve_to(ip)):
            assert not enricher.is_public_url("http://example.com/")

    def test_accepts_public_address(self):
        with patch(
            "candidate_recommender.core.enricher.socket.getaddrinfo", _resolve_to("93.184.216.34")
        ):
            assert enricher.is_public_url("https://example.com/portfolio")

    @pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com", "http://"])
    def test_rejects_bad_schemes_and_hosts(self, url):
        assert not enricher.is_public_url(url)

    def test_rejects_unresolvable_host(self):
        with patch(
            "candidate_recommender.core.enricher.socket.getaddrinfo", side_effect=socket.gaierror
        ):
            assert not enricher.is_public_url("http://nope.invalid/")


class TestFetchWebpage:
    def test_redirect_to_private_address_is_not_followed(self):
        redirect = Mock(is_redirect=True, headers={"Location": "http://internal.test/"})

        def resolve(host, port, *a, **k):
            ip = "10.0.0.1" if host == "internal.test" else "93.184.216.34"
            return _resolve_to(ip)(host, port)

        session = Mock()
        session.get.return_value = redirect
        with (
            patch("candidate_recommender.core.enricher.socket.getaddrinfo", resolve),
            patch.object(enricher, "_public_session", return_value=session),
        ):
            assert enricher.fetch_webpage_text("http://example.com/") == ""
        assert session.get.call_count == 1  # never requested the internal host

    def test_skips_blocked_domains_by_hostname(self):
        session = Mock()
        with patch.object(enricher, "_public_session", return_value=session):
            assert enricher.fetch_webpage_text("https://www.linkedin.com/in/jane") == ""
        session.get.assert_not_called()

    def test_dns_rebinding_to_loopback_is_refused_at_connect_time(self):
        # The DNS check passes (a hostile resolver answered with a public IP),
        # but the connection lands on this machine: nothing may be sent.
        requests_seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                requests_seen.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<p>" + b"internal secret " * 20 + b"</p>")

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/admin"
        try:
            with patch.object(enricher, "is_public_url", return_value=True):
                assert enricher.fetch_webpage_text(url) == ""
        finally:
            server.shutdown()
        assert requests_seen == []

    @pytest.mark.parametrize("peer, allowed", [("93.184.216.34", True), ("10.0.0.1", False)])
    def test_connection_checks_the_socket_peer(self, peer, allowed):
        sock = Mock()
        sock.getpeername.return_value = (peer, 80)
        conn = enricher._PublicHTTPConnection("example.com", 80)
        with patch("urllib3.connection.HTTPConnection._new_conn", return_value=sock):
            if allowed:
                assert conn._new_conn() is sock
            else:
                with pytest.raises(NewConnectionError):
                    conn._new_conn()
                sock.close.assert_called_once()


def test_domain_skip_matches_hostname_not_substring():
    assert enricher._is_skipped_domain("www.linkedin.com")
    assert not enricher._is_skipped_domain("notlinkedin.com.example.org")


def test_enrich_candidate_deadline_returns_instead_of_raising():
    def slow(_):
        time.sleep(0.5)
        return "late"

    with (
        patch.object(enricher, "_ENRICH_DEADLINE", 0.05),
        patch.object(enricher, "fetch_github_info", slow),
    ):
        start = time.monotonic()
        result = enricher.enrich_candidate("", {"github": "github.com/janedoe"})
        elapsed = time.monotonic() - start

    assert result == ""
    assert elapsed < 0.4  # didn't wait for the straggler


def test_github_block_leaves_out_name_username_and_location():
    profile = Mock(status_code=200)
    profile.json.return_value = {
        "login": "janedoe", "name": "Jane Doe", "location": "Boston, MA",
        "bio": "Backend engineer", "company": "Acme", "public_repos": 3, "followers": 1,
    }  # fmt: skip
    repos = Mock(status_code=200)
    repos.json.return_value = [{"name": "payments-api", "language": "Python", "fork": False}]
    with patch.object(enricher._requests, "get", side_effect=[profile, repos]):
        block = enricher.fetch_github_info("janedoe")
    assert "Backend engineer" in block and "payments-api" in block
    for secret in ("janedoe", "Jane", "Doe", "Boston"):
        assert secret not in block

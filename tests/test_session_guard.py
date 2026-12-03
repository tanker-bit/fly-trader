import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from broker.session_guard import BridgeDown, BridgeSession, install_bridge, prepare_session

SEEN = {}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers["Content-Length"])
        SEEN["key"], SEEN["body"] = self.headers.get("X-Bridge-Key"), json.loads(self.rfile.read(n))
        out = json.dumps({"status": 200, "text": json.dumps({"data": {"ok": True}})}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    s = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield s.server_address[1]
    s.shutdown()


def test_post_goes_through_the_bridge_with_the_key(server):
    b = BridgeSession("K123", port=server)
    r = b.post("https://api.investopedia.com/simulator/graphql", data='{"query": "x"}')
    assert r.ok and r.status_code == 200 and r.json() == {"data": {"ok": True}}
    assert SEEN["key"] == "K123"
    assert SEEN["body"] == {"url": "https://api.investopedia.com/simulator/graphql", "body": '{"query": "x"}'}
    b.post("u", data={"a": 1})                                 # dicts are sent as json text
    assert json.loads(SEEN["body"]["body"]) == {"a": 1}


def test_bridge_down_gives_a_clear_message():
    b = BridgeSession("K", port=1)
    with pytest.raises(BridgeDown, match="token_keeper"):
        b.post("u", data="x")


def test_library_login_is_replaced_and_logout_blocked():
    class FakeSession:
        _Session__session = None

        @classmethod
        def login(cls, c):
            raise AssertionError("must be replaced")

    S = install_bridge(FakeSession, "K")
    assert S.login({"username": "x"}).headers.get("Authorization") and S._Session__session is not None
    assert S.refresh_token() is S._Session__session
    with pytest.raises(BridgeDown):
        S.logout()


def test_prepare_needs_a_running_bridge(tmp_path):
    with pytest.raises(BridgeDown, match="not found"):
        prepare_session(tmp_path)

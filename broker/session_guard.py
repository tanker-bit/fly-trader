"""V2b: let the Investopedia library work through the browser bridge (broker/token_keeper.mjs) and NEVER log in or out by itself.

The site blocks plain Python requests to its API with a 403 (Cloudflare) but lets your own logged-in browser window in. token_keeper.mjs keeps
that window logged in and forwards the library's calls through it. This module, used before the library is called:
  * moves into the library folder and puts it on sys.path (the library uses flat imports);
  * replaces the library's Session login / token renewal / logout with a BridgeSession whose .post() sends the call to the local bridge
    (127.0.0.1 only, secret key from bridge_key.txt) and returns a requests-like answer (.status_code, .text, .ok, .json(), .raise_for_status());
  * stops with a clear message if the bridge is not running. Order calls are refused by the bridge unless it was started with --allow-orders.
"""
from __future__ import annotations

import json as _json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DUMMY_CREDENTIALS = {"username": "bridge", "password": ""}      # the library asks for credentials; with the bridge they are never used
KEY_FILE = "bridge_key.txt"
PORT = 8765


class BridgeDown(RuntimeError):
    pass


class BridgeResponse:
    def __init__(self, status, text):
        self.status_code, self.text, self.headers = int(status), text or "", {"content-type": "application/json", "server": "browser bridge"}

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        return _json.loads(self.text)

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text[:200]}")


class BridgeSession:
    def __init__(self, key, port=PORT, opener=urllib.request.urlopen):
        self.key, self.port, self.opener = key, port, opener
        self.headers = {"Authorization": "bridge"}              # the library only checks that this header exists

    def post(self, url, data=None, json=None, **kw):             # noqa: A002  (same signature style as requests)
        payload = data if data is not None else json
        body = payload if isinstance(payload, str) else (payload.decode() if isinstance(payload, bytes) else _json.dumps(payload))
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/", data=_json.dumps({"url": url, "body": body}).encode(),
                                     headers={"X-Bridge-Key": self.key, "Content-Type": "application/json"}, method="POST")
        try:
            with self.opener(req, timeout=60) as r:
                out = _json.loads(r.read().decode())
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            raise BridgeDown("Cannot reach the browser bridge. In the library folder run  node token_keeper.mjs  , log in if asked, and leave it running.") from e
        return BridgeResponse(out.get("status", 502), out.get("text", ""))


def install_bridge(Session, key, port=PORT, opener=urllib.request.urlopen):
    sess = BridgeSession(key, port, opener)

    def login(cls, credentials=None):
        setattr(cls, "_Session__session", sess)
        return sess

    def refresh(cls):
        return sess

    def logout(cls):
        raise BridgeDown("The library tried to log out. Nothing was changed. Check that node token_keeper.mjs is running and logged in.")

    Session.login = classmethod(login)
    Session.refresh_token = classmethod(refresh)
    Session.logout = classmethod(logout)
    Session._load_tokens = classmethod(lambda cls: None)
    return Session


def prepare_session(lib_dir, port=PORT):
    lib = Path(lib_dir).expanduser().resolve()
    kf = lib / KEY_FILE
    if not kf.exists():
        raise BridgeDown(f"{kf} not found. In the library folder run  node token_keeper.mjs  , log in if asked, and leave it running.")
    key = kf.read_text().strip()
    sys.path.insert(0, str(lib))
    os.chdir(lib)
    from session_singleton import Session        # noqa: E402  (the library's own module)
    return install_bridge(Session, key, port)

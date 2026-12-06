import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

from bondengine.errors import BondEngineError, TermSheetError
from bondengine.server import make_server, price_request

REQ = {"term_sheet": {"bond_id": "T", "issue_date": "2024-03-15", "maturity_date": "2031-03-15",
                      "coupon_rate": "8.45", "frequency": 1, "day_count": "ACT/365L"},
       "settlement": "2026-12-07", "yield": 0.081}


def test_price_request_roundtrip():
    r = price_request(REQ)
    r2 = price_request({**{k: v for k, v in REQ.items() if k != "yield"}, "clean_price": r["clean"]})
    assert abs(r2["yield"] - 0.081) < 1e-12
    assert len(r["schedule"]) == 7 and r["cash_flows"][-1]["amount"] > 100


def test_price_request_errors():
    with pytest.raises(BondEngineError):
        price_request({k: v for k, v in REQ.items() if k != "yield"})
    with pytest.raises(TermSheetError):
        price_request({**REQ, "term_sheet": {**REQ["term_sheet"], "frequency": 7}})


def test_http_concurrent_requests_are_consistent():
    srv = make_server("127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/api/price"

    def call(body):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        with ThreadPoolExecutor(32) as ex:
            res = list(ex.map(call, [REQ] * 256))
        assert all(code == 200 for code, _ in res)
        assert len({r["clean"] for _, r in res}) == 1           # identical under concurrency
        code, body = call({**REQ, "term_sheet": {**REQ["term_sheet"], "coupon_rate": "x"}})
        assert code == 400 and body["code"] == "INVALID_TERM_SHEET"
    finally:
        srv.shutdown()

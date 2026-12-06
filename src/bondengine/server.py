"""Minimal HTTP API + single-page UI (stdlib only: no extra dependency to pin).

POST /api/price   {"term_sheet": {...}, "settlement": "YYYY-MM-DD" | "trade_date": ...,
                   "yield": 0.0735 | "clean_price": 99.5}
GET  /api/summary latest pipeline summary (if a run output directory was given)
GET  /            calculator UI

ThreadingHTTPServer handles requests concurrently; each request builds its own
engine from the posted term sheet, so there is no shared mutable state.
"""
from __future__ import annotations

import json
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


from .calendar import HolidayCalendar
from .engine import BondEngine
from .errors import BondEngineError
from .termsheet import TermSheet

MAX_BODY = 64 * 1024


def price_request(req: dict, calendars: dict[str, HolidayCalendar] | None = None) -> dict:
    ts = TermSheet.from_dict(req["term_sheet"])
    eng = BondEngine([ts], calendars or {})
    if req.get("settlement"):
        settle = date.fromisoformat(req["settlement"])
    else:
        settle = eng.settlement(ts.bond_id, date.fromisoformat(req["trade_date"]))
    batch = eng.compile({ts.bond_id: settle})
    if "yield" in req:
        y = float(req["yield"])
    elif "clean_price" in req:
        ys, ok = batch.yield_from_clean(float(req["clean_price"]))
        if not ok[0]:
            raise BondEngineError("no yield reproduces that price (outside [-50%k, 1000%])")
        y = float(ys[0])
    else:
        raise BondEngineError("provide 'yield' or 'clean_price'")
    r = batch.price_from_yield(y)
    row = batch.rows[0]
    return {
        "bond_id": ts.bond_id, "settlement": settle.isoformat(), "yield": y,
        **{k: float(v[0]) for k, v in r.items()},
        "ex_coupon": row.ex_coupon,
        "cash_flows": [{"payment_date": f.payment_date.isoformat(), "accrual_end": f.accrual_end.isoformat(),
                        "amount": float(f.amount), "t_periods": float(f.t_units)} for f in row.flows],
        "schedule": [{"start": p.accrual_start.isoformat(), "end": p.accrual_end.isoformat(),
                      "pay": p.payment_date.isoformat(), "rate": float(p.rate),
                      "year_fraction": str(p.year_fraction), "coupon": float(p.coupon),
                      "principal": float(p.principal), "stub": p.is_stub}
                     for p in eng.schedules[ts.bond_id].periods],
    }


PAGE = (Path(__file__).parent / "ui.html")


def make_handler(calendars, summary_path: Path | None):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/summary" and summary_path and summary_path.exists():
                self._send(200, summary_path.read_bytes())
            elif self.path == "/healthz":
                self._send(200, b'{"ok":true}')
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self):
            if self.path != "/api/price":
                return self._send(404, b'{"error":"not found"}')
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, b'{"error":"body missing or too large"}')
            try:
                req = json.loads(self.rfile.read(n))
                out = price_request(req, calendars)
                self._send(200, json.dumps(out).encode())
            except BondEngineError as e:
                self._send(400, json.dumps({"error": str(e), "code": e.code, "field": e.field}).encode())
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
                self._send(400, json.dumps({"error": f"bad request: {e}", "code": "BAD_REQUEST"}).encode())
    return H


class EngineHTTPServer(ThreadingHTTPServer):
    # socketserver's default listen backlog is 5: a burst of >5 simultaneous
    # connects under load gets ECONNRESET (found by the concurrency test).
    request_queue_size = 256
    daemon_threads = True


def make_server(host: str, port: int, calendars=None, summary_path: Path | None = None) -> EngineHTTPServer:
    return EngineHTTPServer((host, port), make_handler(calendars or {}, summary_path))


def serve(port: int = 8080, calendars=None, summary_path: Path | None = None) -> None:  # pragma: no cover
    httpd = make_server("0.0.0.0", port, calendars, summary_path)
    print(f"bond engine UI on http://localhost:{port}")
    httpd.serve_forever()



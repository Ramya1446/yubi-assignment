"""Command line: run | generate | bench | serve | price."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .errors import BondEngineError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondengine", description="High-precision bond pricing engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="price a market snapshot end-to-end")
    r.add_argument("--input", default="data/sample")
    r.add_argument("--out", default="out")
    g = sub.add_parser("generate", help="generate an out-of-sample synthetic market")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--bonds", type=int, default=48)
    b = sub.add_parser("bench", help="throughput / latency benchmark")
    b.add_argument("--bonds", type=int, default=10_000)
    b.add_argument("--ticks", type=int, default=30)
    b.add_argument("--out")
    s = sub.add_parser("serve", help="HTTP API + calculator UI")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--input", default="data/sample")
    s.add_argument("--summary", default="out/summary.json")
    p = sub.add_parser("price", help="price one bond from a JSON request on stdin")
    a = ap.parse_args(argv)

    try:
        if a.cmd == "run":
            from .pipeline import run
            s_ = run(Path(a.input), Path(a.out))
            return 0 if s_["invariants"]["all_pass"] else 2
        if a.cmd == "generate":
            from .synth import generate
            generate(Path(a.out), seed=a.seed, n_corporates=a.bonds)
            print(f"wrote synthetic market (seed={a.seed}) to {a.out}")
            return 0
        if a.cmd == "bench":
            from .bench import run as bench
            res = bench(a.bonds, a.ticks)
            txt = json.dumps(res, indent=2)
            print(txt)
            if a.out:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(txt)
            return 0
        if a.cmd == "serve":
            from .calendar import load_calendars
            from .server import serve
            cp = Path(a.input) / "calendars.json"
            serve(a.port, load_calendars(cp) if cp.exists() else {}, Path(a.summary))
            return 0
        if a.cmd == "price":
            from .server import price_request
            print(json.dumps(price_request(json.load(sys.stdin)), indent=2))
            return 0
    except BondEngineError as e:
        print(f"error [{e.code}]: {e}", file=sys.stderr)
        return 1
    return 1  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

import random
from datetime import datetime, timedelta

from bondengine.marketdata import Quote, build_snapshot

NOW = datetime(2026, 12, 4, 17, 0)


def q(bond="X", src="A", mins=5, bid=99.9, ask=100.1, qt="PRICE"):
    return Quote(bond, src, NOW - timedelta(minutes=mins), bid, ask, qt)


def reasons(snap):
    return sorted(r["reason"] for r in snap.rejections)


def test_each_rejection_reason():
    snap = build_snapshot([
        q(src="A"), q(src="B", bid=float("nan")), q(src="C", bid=100.5, ask=100.0),
        q(src="D", mins=60 * 30), q(src="E", mins=-30), q(src="F", bid=0.5, ask=0.6),
        q(bond="Y", qt="YIELD", bid=0.07, ask=0.071),      # crossed in yield terms
        q(bond="Z", qt="BOGUS"),
    ], NOW)
    assert reasons(snap) == sorted(["NON_FINITE", "CROSSED", "STALE", "FUTURE_TIMESTAMP",
                                    "OUT_OF_BOUNDS", "CROSSED", "BAD_TYPE"])
    assert snap.quotes["X"].mid == 100.0


def test_outlier_and_median_consolidation():
    snap = build_snapshot([q(src="A", bid=99.9, ask=100.1), q(src="B", bid=99.95, ask=100.15),
                           q(src="C", bid=99.85, ask=100.05), q(src="D", bid=103.9, ask=104.1)], NOW)
    assert reasons(snap) == ["OUTLIER"]
    assert snap.quotes["X"].n_sources == 3 and abs(snap.quotes["X"].mid - 100.0) < 1e-12


def test_superseded_and_mixed_types():
    snap = build_snapshot([q(src="A", mins=50, bid=98, ask=98.2), q(src="A", mins=5)], NOW)
    assert reasons(snap) == ["SUPERSEDED"] and snap.quotes["X"].mid == 100.0
    snap = build_snapshot([q(src="A"), q(src="B", qt="YIELD", bid=0.072, ask=0.071)], NOW)
    assert "X" not in snap.quotes and reasons(snap) == ["MIXED_QUOTE_TYPES"] * 2


def test_snapshot_is_order_invariant():
    quotes = [q(bond=f"B{i % 7}", src=f"S{i % 4}", mins=i, bid=99 + (i % 5) * 0.01, ask=99.2 + (i % 5) * 0.01)
              for i in range(60)]
    h = set()
    for seed in range(5):
        random.Random(seed).shuffle(quotes)
        h.add(build_snapshot(list(quotes), NOW).content_hash())
    assert len(h) == 1


def test_two_sources_skip_outlier_test_but_still_consolidate():
    snap = build_snapshot([q(src="A"), q(src="B", bid=101.9, ask=102.1)], NOW)
    assert snap.quotes["X"].n_sources == 2 and snap.quotes["X"].mid == 101.0

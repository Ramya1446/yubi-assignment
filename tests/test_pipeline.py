"""End-to-end: sample data, fresh out-of-sample markets, and adversarial inputs."""
import json
import shutil
from pathlib import Path

import pytest

from bondengine.errors import MarketDataError, TermSheetError
from bondengine.pipeline import run
from bondengine.synth import generate

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_sample_run_passes_invariants_and_catches_every_corruption(tmp_path):
    s = run(SAMPLE, tmp_path / "o", verbose=False)
    assert s["invariants"]["all_pass"], s["invariants"]
    assert {"STALE", "CROSSED", "FUTURE_TIMESTAMP", "NON_FINITE", "MALFORMED_ROW", "OUTLIER"} <= \
        set(s["rejection_reasons"])
    assert s["model_priced"] == 2
    assert s["scoring"]["price_mae_vs_truth"] < 0.1


def test_run_is_byte_for_byte_reproducible(tmp_path):
    a = run(SAMPLE, tmp_path / "a", verbose=False)
    b = run(SAMPLE, tmp_path / "b", verbose=False)
    assert a["output_sha256"] == b["output_sha256"] and a["snapshot_sha256"] == b["snapshot_sha256"]


@pytest.mark.parametrize("seed", [101, 202, 303])
def test_out_of_sample_markets(tmp_path, seed):
    generate(tmp_path / "in", seed=seed, n_corporates=40)
    s = run(tmp_path / "in", tmp_path / "o", verbose=False)
    assert s["invariants"]["all_pass"], s["invariants"]
    assert s["scoring"]["price_mae_vs_truth"] < 0.1
    assert max(s["scoring"]["unquoted_model_price_abs_err"]) < 3.0  # peer-spread model, ~±40bp spread noise


def test_missing_all_benchmarks_fails_cleanly(tmp_path):
    d = tmp_path / "in"
    shutil.copytree(SAMPLE, d)
    lines = (d / "quotes.csv").read_text().splitlines()
    (d / "quotes.csv").write_text("\n".join(l for l in lines if not l.startswith("GS")) + "\n")
    with pytest.raises(MarketDataError):
        run(d, tmp_path / "o", verbose=False)


def test_bad_term_sheet_rejected_with_field(tmp_path):
    d = tmp_path / "in"
    shutil.copytree(SAMPLE, d)
    bonds = json.loads((d / "bonds.json").read_text())
    bonds[3]["frequency"] = 5
    (d / "bonds.json").write_text(json.dumps(bonds))
    with pytest.raises(TermSheetError) as ei:
        run(d, tmp_path / "o", verbose=False)
    assert ei.value.field == "frequency"


def test_quote_for_unknown_bond_is_rejected_not_fatal(tmp_path):
    d = tmp_path / "in"
    shutil.copytree(SAMPLE, d)
    with open(d / "quotes.csv", "a") as fh:
        fh.write("GHOST,SRC_A,2026-12-04T16:00:00,99.0,99.2,PRICE\n")
    s = run(d, tmp_path / "o", verbose=False)
    assert s["rejection_reasons"].get("UNKNOWN_BOND") == 1 and s["invariants"]["all_pass"]

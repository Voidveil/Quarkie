import json
import subprocess
import sys
import pandas as pd
from provenance import build_experiment_snapshot, parse_experiment_snapshot
from candidate_tester import validate_candidate_catalog


def test_provenance_snapshot_roundtrip():
    snap = build_experiment_snapshot(
        B_MeV=56.0, Delta_MeV=115.0, ms_MeV=95.0, M_cool=1.4, spin_hz=205.0,
        has_crust=True, has_dm=True, dm_pct=4.5, m_chi_gev=15.0,
        m_max=2.24, r_14=11.68, lam_14=425.0, max_cs=0.65, causal_ok=True,
        total_chi2=1.25, f_kep=1100.0
    )
    assert snap["schema_version"] == "1.0.0"
    assert "environment" in snap
    restored = parse_experiment_snapshot(json.dumps(snap))
    assert restored["B_MeV"] == 56.0
    assert restored["has_dm"] is True
    assert restored["dm_pct"] == 4.5


def test_custom_catalog_validation():
    good_df = pd.DataFrame([{
        "Name": "Test Star", "Mass_Msun": 1.5, "Mass_Err_Plus": 0.1, "Mass_Err_Minus": 0.1,
        "Radius_km": 11.5, "Radius_Err_Plus": 0.5, "Radius_Err_Minus": 0.5
    }])
    clean, errs = validate_candidate_catalog(good_df)
    assert not errs
    assert len(clean) == 1

    bad_df = pd.DataFrame([{"Name": "Missing"}])
    _, bad_errs = validate_candidate_catalog(bad_df)
    assert len(bad_errs) > 0


def test_headless_cli_solve(tmp_path):
    out_json = tmp_path / "cli_snap.json"
    proc = subprocess.run(
        [sys.executable, "quarkie_cli.py", "solve", "--B", "56", "--Delta", "115", "--ms", "95", "--points", "25", "--out-json", str(out_json)],
        capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "M_max=" in proc.stdout
    assert out_json.is_file()

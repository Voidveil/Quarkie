import os
import pandas as pd
from logger_utils import get_quarkie_logger, log_telemetry_event, list_recent_logs, read_log_tail, TELEMETRY_PATH
from candidate_tester import load_local_dataset, evaluate_model_against_candidates
from sky_map import build_celestial_skymap
from report_exporter import generate_latex_report, generate_pdf_report
from physics_core import solve_star_family


def test_local_datasets_present_and_valid():
    for kind in ("candidates_base", "candidates_extended", "atnf", "ligo", "eos_benchmarks"):
        df = load_local_dataset(kind)
        assert not df.empty, f"Dataset {kind} should not be empty"

    ext = load_local_dataset("candidates_extended")
    assert len(ext) >= 10
    assert "PSR J0952-0607 (Black Widow)" in ext["Name"].values

    atnf = load_local_dataset("atnf")
    assert "Spin_Freq_Hz" in atnf.columns
    assert float(atnf["Spin_Freq_Hz"].max()) > 700.0


def test_logging_and_telemetry(tmp_path):
    logger, log_path, dbg_path = get_quarkie_logger("test_quarkie", "pytest")
    logger.info("Test info log line")
    logger.debug("Test debug log line")
    for h in logger.handlers[:]:
        h.flush()
        h.close()
        logger.removeHandler(h)

    assert os.path.isfile(log_path)
    assert os.path.isfile(dbg_path)
    assert "Test info log line" in read_log_tail(log_path, max_lines=10)

    rec = log_telemetry_event("TEST", "Pytest telemetry event", {"ok": True})
    assert rec["category"] == "TEST"
    assert os.path.isfile(TELEMETRY_PATH)
    recent = list_recent_logs(limit=10)
    assert len(recent) >= 1


def test_skymap_and_report_exporters():
    cat_df = load_local_dataset("candidates_extended")
    atnf_df = load_local_dataset("atnf")
    fig = build_celestial_skymap(cat_df, atnf_df)
    assert len(fig.data) >= 3

    report_df, chi2, m_pk, f_kep = evaluate_model_against_candidates(56.0, 115.0, 95.0, has_crust=True, catalog_df=cat_df)
    assert not report_df.empty
    assert chi2 >= 0.0

    fam = solve_star_family(56.0, 115.0, 95.0, num_points=30)
    stable = fam[fam["Stable"]]
    tex = generate_latex_report(56.0, 115.0, 95.0, 0.0, True, m_pk, 11.7, 420.0, 0.65, chi2, f_kep, report_df)
    assert "\\documentclass" in tex
    pdf_bytes = generate_pdf_report(56.0, 115.0, 95.0, 0.0, True, m_pk, 11.7, 420.0, 0.65, chi2, f_kep, stable, report_df)
    assert pdf_bytes.startswith(b"%PDF")

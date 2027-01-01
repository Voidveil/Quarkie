import os
import time
import traceback
import xml.etree.ElementTree as ET
from urllib.parse import quote
import requests
import numpy as np
import pandas as pd
from physics_core import solve_star_family
from logger_utils import get_quarkie_logger, log_telemetry_event

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")

# Global Multi-Continent Mirror Endpoints (Africa, Europe, Asia, North America + LIGO GWOSC)
SESAME_MIRRORS = [
    ("IDIA-SouthAfrica", "https://vizier." + "idia.ac.za/viz-bin/nph-sesame/-ox/?"),
    ("CDS-Strasbourg-EU", "https://cdsweb." + "u-strasbg.fr/viz-bin/nph-sesame/-ox/?"),
    ("NAOJ-Tokyo-JP", "https://vizier." + "nao.ac.jp/viz-bin/nph-sesame/-ox/?"),
    ("CfA-Harvard-US", "https://vizier." + "cfa.harvard.edu/viz-bin/nph-sesame/-ox/?"),
]
VIZIER_MIRRORS = [
    ("ATNF-VizieR-IDIA", "https://vizier." + "idia.ac.za/viz-bin/asu-tsv"),
    ("ATNF-VizieR-CDS-EU", "https://vizier." + "cds.unistra.fr/viz-bin/asu-tsv"),
    ("ATNF-VizieR-NAOJ-JP", "https://vizier." + "nao.ac.jp/viz-bin/asu-tsv"),
    ("ATNF-VizieR-CfA-US", "https://vizier." + "cfa.harvard.edu/viz-bin/asu-tsv"),
]
GWOSC_API_URL = "https://www." + "gwosc.org/eventapi/json/GWTC/"

HEADERS = {"User-Agent": "QuarkieAstrophysicsLab/1.0 (Python requests)"}

BASE_CANDIDATES = [
    {
        "Name": "HESS J1731-347 (XMMU J173203.3-344518)",
        "Category": "Primary Strange-Star Candidate",
        "Instrument": "XMM-Newton / Gaia / H.E.S.S.",
        "Mass_Msun": 0.77, "Mass_Err_Plus": 0.20, "Mass_Err_Minus": 0.17,
        "Radius_km": 10.40, "Radius_Err_Plus": 0.86, "Radius_Err_Minus": 0.78,
        "Lambda_Obs": np.nan, "Lambda_Max": np.nan,
        "Age_yr": 4000.0, "Temp_K": 1.78e6,
        "Simbad_ID": "SNR G353.6-00.7"
    },
    {
        "Name": "PSR J0740+6620",
        "Category": "2-Solar-Mass Upper Limit Anchor",
        "Instrument": "NICER / XMM-Newton / NANOGrav",
        "Mass_Msun": 2.08, "Mass_Err_Plus": 0.07, "Mass_Err_Minus": 0.07,
        "Radius_km": 12.39, "Radius_Err_Plus": 1.30, "Radius_Err_Minus": 0.98,
        "Lambda_Obs": np.nan, "Lambda_Max": np.nan,
        "Age_yr": 5.0e9, "Temp_K": np.nan,
        "Simbad_ID": "PSR J0740+6620"
    },
    {
        "Name": "PSR J0437-4715",
        "Category": "Nearest Millisecond Pulsar",
        "Instrument": "NICER / Parkes",
        "Mass_Msun": 1.418, "Mass_Err_Plus": 0.037, "Mass_Err_Minus": 0.037,
        "Radius_km": 11.36, "Radius_Err_Plus": 0.95, "Radius_Err_Minus": 0.63,
        "Lambda_Obs": np.nan, "Lambda_Max": np.nan,
        "Age_yr": 1.59e9, "Temp_K": np.nan,
        "Simbad_ID": "PSR J0437-4715"
    },
    {
        "Name": "PSR J0030+0451",
        "Category": "Canonical 1.4 M_sun Pulsar",
        "Instrument": "NICER",
        "Mass_Msun": 1.44, "Mass_Err_Plus": 0.15, "Mass_Err_Minus": 0.14,
        "Radius_km": 13.02, "Radius_Err_Plus": 1.24, "Radius_Err_Minus": 1.06,
        "Lambda_Obs": np.nan, "Lambda_Max": np.nan,
        "Age_yr": 7.5e9, "Temp_K": np.nan,
        "Simbad_ID": "PSR J0030+0451"
    },
    {
        "Name": "GW170817 (Canonical 1.4 M_sun)",
        "Category": "Binary Merger Tidal Constraint",
        "Instrument": "LIGO / Virgo",
        "Mass_Msun": 1.40, "Mass_Err_Plus": 0.06, "Mass_Err_Minus": 0.06,
        "Radius_km": 11.90, "Radius_Err_Plus": 1.40, "Radius_Err_Minus": 1.40,
        "Lambda_Obs": 190.0, "Lambda_Max": 580.0,
        "Age_yr": np.nan, "Temp_K": np.nan,
        "Simbad_ID": "NGC 4993"
    },
    {
        "Name": "3C 58 (PSR J0205+6449)",
        "Category": "Rapid-Cooling Exotic Candidate",
        "Instrument": "Chandra X-Ray Observatory",
        "Mass_Msun": 1.40, "Mass_Err_Plus": 0.25, "Mass_Err_Minus": 0.25,
        "Radius_km": 11.00, "Radius_Err_Plus": 1.50, "Radius_Err_Minus": 1.50,
        "Lambda_Obs": np.nan, "Lambda_Max": np.nan,
        "Age_yr": 840.0, "Temp_K": 1.02e6,
        "Simbad_ID": "3C 58"
    }
]

def sync_simbad_coordinates(catalog_df, logger=None, debug_records=None):
    """Resolves live J2000 RA, Dec, and Object Type via CDS Sesame XML Mirrors."""
    df = catalog_df.copy()
    ra_list, dec_list, otype_list = [], [], []

    for _, row in df.iterrows():
        sid = row["Simbad_ID"]
        resolved = False

        for mirror_name, base_url in SESAME_MIRRORS:
            url = base_url + quote(sid)
            t0 = time.perf_counter()
            try:
                r = requests.get(url, headers=HEADERS, timeout=10)
                ms = round((time.perf_counter() - t0) * 1000, 1)
                r.raise_for_status()
                root = ET.fromstring(r.text)
                jradeg = root.findtext(".//jradeg")
                jdedeg = root.findtext(".//jdedeg")
                otype = root.findtext(".//otype") or "Resolved"

                if jradeg is not None and jdedeg is not None:
                    ra_val = round(float(jradeg), 5)
                    dec_val = round(float(jdedeg), 5)
                    ra_list.append(ra_val)
                    dec_list.append(dec_val)
                    otype_list.append(otype.strip())
                    resolved = True
                    if debug_records is not None:
                        debug_records.append({
                            "Source": f"Sesame-{mirror_name}:{sid}", "Status": r.status_code,
                            "Latency_ms": ms, "Content_Type": r.headers.get("Content-Type", ""),
                            "URL": url, "Raw_Preview": f"RA={ra_val}, Dec={dec_val}, Type={otype.strip()}"
                        })
                    if logger:
                        logger.info(f"SIMBAD/Sesame ({mirror_name}): {row['Name']} -> RA={ra_val}°, Dec={dec_val}° ({otype.strip()})")
                    break
            except Exception as exc:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                if debug_records is not None:
                    debug_records.append({
                        "Source": f"Sesame-{mirror_name}:{sid}", "Status": "ERROR",
                        "Latency_ms": ms, "Content_Type": "N/A", "URL": url, "Raw_Preview": str(exc)
                    })
                if logger:
                    logger.debug(f"Mirror {mirror_name} failed for {sid}: {exc}")

        if not resolved:
            ra_list.append(np.nan)
            dec_list.append(np.nan)
            otype_list.append("Offline Fallback")
            if logger:
                logger.warning(f"All mirrors failed for {sid}; using local catalog entry.")

    df["RA_deg"] = ra_list
    df["Dec_deg"] = dec_list
    df["Simbad_Type"] = otype_list
    return df

REQUIRED_CATALOG_COLS = [
    "Name", "Mass_Msun", "Mass_Err_Plus", "Mass_Err_Minus",
    "Radius_km", "Radius_Err_Plus", "Radius_Err_Minus",
]


def validate_candidate_catalog(df):
    """Validates and normalizes a user-uploaded compact-object observational CSV catalog."""
    if df is None or df.empty:
        return pd.DataFrame(), ["Uploaded catalog is empty."]
    missing = [col for col in REQUIRED_CATALOG_COLS if col not in df.columns]
    if missing:
        return pd.DataFrame(), [f"Missing required columns: {', '.join(missing)}"]

    clean = df.copy()
    numeric_cols = [
        "Mass_Msun", "Mass_Err_Plus", "Mass_Err_Minus",
        "Radius_km", "Radius_Err_Plus", "Radius_Err_Minus",
        "Lambda_Obs", "Lambda_Max", "Age_yr", "Temp_K", "RA_deg", "Dec_deg",
    ]
    for col in numeric_cols:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")
        else:
            clean[col] = np.nan

    for text_col, default_val in [
        ("Category", "Custom Lab Target"),
        ("Instrument", "User Upload"),
        ("Simbad_ID", ""),
    ]:
        if text_col not in clean.columns:
            clean[text_col] = default_val
        else:
            clean[text_col] = clean[text_col].fillna(default_val).astype(str)

    clean = clean.dropna(subset=["Name", "Mass_Msun", "Radius_km"]).reset_index(drop=True)
    if clean.empty:
        return pd.DataFrame(), ["No valid rows remain after parsing numeric Mass_Msun and Radius_km."]
    return clean, []


def load_local_dataset(kind):
    """Loads curated local fallback/reference datasets from datasets/ or project root."""
    candidates_map = {
        "candidates_base": [os.path.join(BASE_DIR, "candidates_catalog.csv")],
        "candidates_extended": [os.path.join(DATASETS_DIR, "extended_candidates.csv")],
        "atnf": [
            os.path.join(BASE_DIR, "live_atnf_pulsars.csv"),
            os.path.join(DATASETS_DIR, "atnf_millisecond_pulsars.csv"),
        ],
        "ligo": [os.path.join(BASE_DIR, "live_ligo_mergers.csv")],
        "eos_benchmarks": [os.path.join(DATASETS_DIR, "eos_benchmarks.csv")],
    }
    for path in candidates_map.get(kind, []):
        if os.path.isfile(path):
            return pd.read_csv(path)
    if kind in ("candidates_base", "candidates_extended"):
        return pd.DataFrame(BASE_CANDIDATES)
    return pd.DataFrame()


def pull_atnf_fastest_pulsars(limit=20, logger=None, debug_records=None):
    """Pulls fastest millisecond pulsars from ATNF Catalogue via VizieR mirrors with local fallback."""
    params = {
        "-source": "B/psr/psr",
        "-out": "PSRJ,RAJ,DEJ,P0,P1,Dist,Age,BSurf",
        "-out.max": str(limit),
        "-sort": "+P0",
        "P0": ">0"
    }
    for mirror_name, mirror_url in VIZIER_MIRRORS:
        t0 = time.perf_counter()
        try:
            r = requests.get(mirror_url, params=params, headers=HEADERS, timeout=15)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            r.raise_for_status()
            lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            hdr_idx = next(i for i, ln in enumerate(lines) if "PSRJ" in ln)
            cols = [c.strip() for c in lines[hdr_idx].split("\t")]
            data_rows = []
            for ln in lines[hdr_idx + 1:]:
                if set(ln.replace("\t", "").strip()) <= {"-", " "}:
                    continue
                parts = [p.strip() for p in ln.split("\t")]
                if len(parts) == len(cols) and parts[0].startswith("J"):
                    data_rows.append(parts)

            df = pd.DataFrame(data_rows, columns=cols)
            df["P0_sec"] = pd.to_numeric(df["P0"], errors="coerce")
            df["Spin_Freq_Hz"] = 1.0 / df["P0_sec"]
            if debug_records is not None:
                debug_records.append({
                    "Source": mirror_name, "Status": r.status_code, "Latency_ms": ms,
                    "Content_Type": r.headers.get("Content-Type", ""), "URL": r.url,
                    "Raw_Preview": f"Parsed {len(df)} pulsars | Top: {df.iloc[0]['PSRJ']} ({df.iloc[0]['Spin_Freq_Hz']:.1f} Hz)"
                })
            if logger:
                logger.info(f"{mirror_name}: Pulled {len(df)} fastest pulsars (Top: {df.iloc[0]['PSRJ']} at {df.iloc[0]['Spin_Freq_Hz']:.1f} Hz)")
            log_telemetry_event("API", f"ATNF pull succeeded via {mirror_name}", {"count": len(df), "latency_ms": ms})
            return df
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000, 1)
            if debug_records is not None:
                debug_records.append({
                    "Source": mirror_name, "Status": "ERROR", "Latency_ms": ms,
                    "Content_Type": "N/A", "URL": mirror_url, "Raw_Preview": str(exc)
                })
            if logger:
                logger.warning(f"{mirror_name} error: {exc}")

    fallback_df = load_local_dataset("atnf").head(limit)
    if not fallback_df.empty:
        if debug_records is not None:
            debug_records.append({
                "Source": "ATNF-Local-Dataset", "Status": "FALLBACK", "Latency_ms": 0.0,
                "Content_Type": "text/csv", "URL": "datasets/atnf_millisecond_pulsars.csv",
                "Raw_Preview": f"Loaded {len(fallback_df)} cached pulsars"
            })
        log_telemetry_event("API", "ATNF offline fallback used", {"count": len(fallback_df)}, level="WARNING")
    return fallback_df

def pull_ligo_compact_mergers(logger=None, debug_records=None):
    """Pulls real binary merger events with sub-2.8 M_sun components from LIGO GWOSC with local fallback."""
    t0 = time.perf_counter()
    try:
        r = requests.get(GWOSC_API_URL, headers=HEADERS, timeout=15)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        r.raise_for_status()
        payload = r.json()
        events = payload.get("events", {})
        rows = []
        for ev_key, ev in events.items():
            m1 = ev.get("mass_1_source")
            m2 = ev.get("mass_2_source")
            if m1 is not None and m2 is not None and m2 <= 2.8:
                rows.append({
                    "Event": ev.get("commonName", ev_key),
                    "Mass_1_Msun": round(float(m1), 2),
                    "Mass_2_Msun": round(float(m2), 2),
                    "Chirp_Mass_Msun": round(float(ev.get("chirp_mass_source", np.nan)), 3),
                    "Distance_Mpc": round(float(ev.get("luminosity_distance", np.nan)), 1)
                })
        df = pd.DataFrame(rows).drop_duplicates(subset=["Event"]).sort_values("Mass_2_Msun")
        if debug_records is not None:
            debug_records.append({
                "Source": "LIGO-GWOSC", "Status": r.status_code, "Latency_ms": ms,
                "Content_Type": r.headers.get("Content-Type", ""), "URL": r.url,
                "Raw_Preview": f"Parsed {len(df)} low-mass compact mergers"
            })
        if logger:
            logger.info(f"LIGO GWOSC API: Pulled {len(df)} compact merger events")
        log_telemetry_event("API", "LIGO GWOSC pull succeeded", {"count": len(df), "latency_ms": ms})
        return df
    except Exception as exc:
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if debug_records is not None:
            debug_records.append({
                "Source": "LIGO-GWOSC", "Status": "ERROR", "Latency_ms": ms,
                "Content_Type": "N/A", "URL": GWOSC_API_URL, "Raw_Preview": str(exc)
            })
        if logger:
            logger.warning(f"LIGO GWOSC error: {exc}")
        fallback_df = load_local_dataset("ligo")
        if not fallback_df.empty:
            if debug_records is not None:
                debug_records.append({
                    "Source": "LIGO-Local-Dataset", "Status": "FALLBACK", "Latency_ms": 0.0,
                    "Content_Type": "text/csv", "URL": "live_ligo_mergers.csv",
                    "Raw_Preview": f"Loaded {len(fallback_df)} cached mergers"
                })
            log_telemetry_event("API", "LIGO GWOSC offline fallback used", {"count": len(fallback_df)}, level="WARNING")
        return fallback_df

def evaluate_model_against_candidates(B_MeV, Delta_MeV, ms_MeV, has_crust=False, catalog_df=None):
    if catalog_df is None:
        catalog_df = pd.DataFrame(BASE_CANDIDATES)

    df_eos = solve_star_family(B_MeV, Delta_MeV, ms_MeV, num_points=70)
    stable = df_eos[df_eos["Stable"]].copy() if not df_eos.empty else pd.DataFrame()
    if stable.empty:
        return pd.DataFrame(), 999.0, 0.0, 0.0
    if has_crust:
        stable["Radius_km"] += 0.15

    m_max = float(stable["Mass_Msun"].max())
    causal_ok = bool(df_eos["Causal"].all())

    if m_max >= 1.4:
        r_14 = float(np.interp(1.4, stable["Mass_Msun"], stable["Radius_km"]))
        f_kepler_hz = 1045.0 * np.sqrt(1.4 / ((r_14 / 10.0) ** 3))
    else:
        r_top = float(stable.iloc[-1]["Radius_km"])
        f_kepler_hz = 1045.0 * np.sqrt(m_max / ((r_top / 10.0) ** 3))

    eval_rows = []
    total_chi2 = 0.0

    for _, cand in catalog_df.iterrows():
        m_obs = cand["Mass_Msun"]
        r_obs = cand["Radius_km"]

        if not causal_ok or m_max < (m_obs - cand["Mass_Err_Minus"]):
            eval_rows.append({
                "Candidate": cand["Name"],
                "Category": cand["Category"],
                "Obs_Mass_Msun": f"{m_obs:.2f} (+{cand['Mass_Err_Plus']}/-{cand['Mass_Err_Minus']})",
                "Obs_Radius_km": f"{r_obs:.2f} (+{cand['Radius_Err_Plus']}/-{cand['Radius_Err_Minus']})",
                "Model_Radius_km": np.nan,
                "Model_Lambda": np.nan,
                "Sigma_Deviation": 99.0,
                "Verdict": "FAIL (Exceeds TOV Max Mass)"
            })
            total_chi2 += 25.0
            continue

        m_eval = min(m_obs, m_max)
        r_pred = float(np.interp(m_eval, stable["Mass_Msun"], stable["Radius_km"]))
        lam_pred = float(np.interp(m_eval, stable["Mass_Msun"], stable["Tidal_Lambda"]))

        r_err = cand["Radius_Err_Plus"] if r_pred >= r_obs else cand["Radius_Err_Minus"]
        z_r = abs(r_pred - r_obs) / max(r_err, 0.1)

        tidal_ok = True
        if not np.isnan(cand["Lambda_Max"]) and lam_pred > cand["Lambda_Max"]:
            tidal_ok = False
            z_r += (lam_pred - cand["Lambda_Max"]) / 120.0

        total_chi2 += z_r ** 2
        if z_r <= 1.0 and tidal_ok:
            verdict = "STRONG MATCH (<=1 sigma)"
        elif z_r <= 2.0 and tidal_ok:
            verdict = "COMPATIBLE (<=2 sigma)"
        else:
            verdict = "TENSION (>2 sigma)"

        eval_rows.append({
            "Candidate": cand["Name"],
            "Category": cand["Category"],
            "Obs_Mass_Msun": f"{m_obs:.2f} (+{cand['Mass_Err_Plus']}/-{cand['Mass_Err_Minus']})",
            "Obs_Radius_km": f"{r_obs:.2f} (+{cand['Radius_Err_Plus']}/-{cand['Radius_Err_Minus']})",
            "Model_Radius_km": round(r_pred, 2),
            "Model_Lambda": round(lam_pred, 1),
            "Sigma_Deviation": round(z_r, 2),
            "Verdict": verdict
        })

    return pd.DataFrame(eval_rows), round(total_chi2, 3), m_max, round(f_kepler_hz, 1)

if __name__ == "__main__":
    logger, log_path, debug_log_path = get_quarkie_logger("candidate_tester", "live_api_test")
    dbg_records = []
    logger.info("Starting Live Astronomical API Pull via CfA Harvard & IDIA Mirrors...")

    cat_df = sync_simbad_coordinates(pd.DataFrame(BASE_CANDIDATES), logger=logger, debug_records=dbg_records)
    cat_df.to_csv("candidates_catalog.csv", index=False)

    atnf_df = pull_atnf_fastest_pulsars(limit=15, logger=logger, debug_records=dbg_records)
    if not atnf_df.empty:
        atnf_df.to_csv("live_atnf_pulsars.csv", index=False)

    gw_df = pull_ligo_compact_mergers(logger=logger, debug_records=dbg_records)
    if not gw_df.empty:
        gw_df.to_csv("live_ligo_mergers.csv", index=False)

    dbg_df = pd.DataFrame(dbg_records)
    dbg_df.to_csv("api_debug_trace.csv", index=False)

    report_df, chi2, m_peak, f_kep = evaluate_model_against_candidates(56.0, 115.0, 95.0, has_crust=True, catalog_df=cat_df)
    report_df.to_csv("candidate_test_report.csv", index=False)

    print("\n=== LIVE SIMBAD / SESAME COORDINATE SYNC ===")
    print(cat_df[["Name", "RA_deg", "Dec_deg", "Simbad_Type"]].to_string(index=False))

    if not atnf_df.empty:
        print("\n=== TOP 5 FASTEST SPINNING PULSARS (ATNF LIVE MIRROR) ===")
        print(atnf_df[["PSRJ", "Spin_Freq_Hz", "Dist", "Age"]].head(5).to_string(index=False))

    print("\n=== API DEBUG TRACE ===")
    print(dbg_df[["Source", "Status", "Latency_ms", "Raw_Preview"]].to_string(index=False))

    print("\n=== MULTI-CANDIDATE QUARK STAR SCORECARD ===")
    print(report_df.to_string(index=False))
    logger.info(f"Standard Log: {log_path} | Debug Log: {debug_log_path}")

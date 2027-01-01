import json
import platform
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy

SCHEMA_VERSION = "1.0.0"


def build_experiment_snapshot(
    B_MeV,
    Delta_MeV,
    ms_MeV,
    M_cool,
    spin_hz,
    has_crust,
    has_dm,
    dm_pct,
    m_chi_gev,
    m_max,
    r_14,
    lam_14,
    max_cs,
    causal_ok,
    total_chi2,
    f_kep,
    report_df=None,
):
    """Builds a reproducible JSON-serializable experiment snapshot with environment provenance."""
    return {
        "schema_version": SCHEMA_VERSION,
        "program": "Quarkie Relativistic Astrophysics Lab",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
        "parameters": {
            "B_MeV": float(B_MeV),
            "Delta_MeV": float(Delta_MeV),
            "ms_MeV": float(ms_MeV),
            "M_cool": float(M_cool),
            "spin_hz": float(spin_hz),
            "has_crust": bool(has_crust),
            "has_dm": bool(has_dm),
            "dm_pct": float(dm_pct),
            "m_chi_gev": float(m_chi_gev),
        },
        "observables": {
            "m_max_msun": round(float(m_max), 4),
            "r_14_km": None if np.isnan(r_14) else round(float(r_14), 4),
            "lambda_14": None if np.isnan(lam_14) else round(float(lam_14), 2),
            "max_sound_speed_c": round(float(max_cs), 4),
            "causal": bool(causal_ok),
            "total_chi2": round(float(total_chi2), 4),
            "f_kepler_hz": round(float(f_kep), 2),
        },
        "scorecard": report_df.to_dict(orient="records") if report_df is not None and not report_df.empty else [],
    }


def parse_experiment_snapshot(raw_text):
    """Parses and validates a JSON experiment snapshot for reloading into Quarkie."""
    data = json.loads(raw_text)
    if not isinstance(data, dict) or "parameters" not in data:
        raise ValueError("Invalid Quarkie snapshot: missing 'parameters' section.")
    params = data["parameters"]
    required = ["B_MeV", "Delta_MeV", "ms_MeV"]
    for k in required:
        if k not in params:
            raise ValueError(f"Invalid Quarkie snapshot: missing parameter '{k}'.")
    return {
        "B_MeV": float(params["B_MeV"]),
        "Delta_MeV": float(params["Delta_MeV"]),
        "ms_MeV": float(params["ms_MeV"]),
        "M_cool": float(params.get("M_cool", 1.4)),
        "spin_hz": float(params.get("spin_hz", 0.0)),
        "has_crust": bool(params.get("has_crust", False)),
        "has_dm": bool(params.get("has_dm", False)),
        "dm_pct": float(params.get("dm_pct", 5.0)),
        "m_chi_gev": float(params.get("m_chi_gev", 10.0)),
    }

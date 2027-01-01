import json
import os
import sys
import platform
from datetime import datetime
from urllib.parse import quote
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from physics_core import solve_star_family, G, c, M_sun
from two_fluid_dm import solve_dm_admixed_quark_star
from cooling_sim import simulate_thermal_cooling
from magnetar_spindown import simulate_magnetar_spindown
from gw_waveform import simulate_binary_inspiral
from interior_profile import compute_radial_interior_profile
from sky_map import build_celestial_skymap
from report_exporter import generate_latex_report, generate_pdf_report
from logger_utils import LOG_DIR, log_telemetry_event, list_recent_logs, read_log_tail
from parallel_engine import run_parallel_batch, get_safe_worker_count
from candidate_tester import (
    BASE_CANDIDATES, sync_simbad_coordinates, pull_atnf_fastest_pulsars,
    pull_ligo_compact_mergers, evaluate_model_against_candidates, load_local_dataset,
    validate_candidate_catalog
)
from provenance import build_experiment_snapshot, parse_experiment_snapshot
from inverse_optimizer import run_inverse_chi2_optimizer

st.set_page_config(page_title="Quarkie Lab | Exotic Star Simulator", page_icon="⚛️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: #e2e8f0; }
    [data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
    div[data-testid="metric-container"] {
        background-color: #151c2c; border: 1px solid #263147;
        padding: 14px 18px; border-radius: 10px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] {
        background-color: #151c2c; border-radius: 6px 6px 0px 0px;
        padding: 9px 14px; color: #94a3b8;
    }
    .stTabs [aria-selected="true"] { background-color: #1d4ed8 !important; color: #ffffff !important; }
    .dossier-card {
        background-color: #131b2e; border: 1px solid #2b3a55;
        border-radius: 12px; padding: 18px 22px; margin-top: 12px;
    }
</style>
""", unsafe_allow_html=True)

CANDIDATE_NOTES = {
    "HESS J1731-347 (XMMU J173203.3-344518)": "Central compact object inside SNR HESS J1731-347 (~0.77 M☉, ~10.4 km), a prime low-mass strange quark star candidate.",
    "PSR J0740+6620": "Massive 2.08 M☉ millisecond pulsar timed by NANOGrav and mapped by NICER (~12.39 km), anchoring the high-mass EoS stiffness.",
    "PSR J0437-4715": "Nearest bright millisecond pulsar (~156 pc) with NICER + VLBI radius constraint (~11.36 km at 1.418 M☉).",
    "PSR J0030+0451": "Isolated 205 Hz millisecond pulsar mapped by NICER hotspot modeling (~13.02 km at 1.44 M☉).",
    "GW170817 (Canonical 1.4 M_sun)": "LIGO/Virgo binary merger in NGC 4993 constraining canonical tidal deformability to Λ(1.4) ≤ 580.",
    "3C 58 (PSR J0205+6449)": "Young ~840-year-old pulsar in SN 1181 whose Chandra X-ray cooling requires rapid neutrino emission."
}

if "B_val" not in st.session_state:
    st.session_state.B_val = 56.0
    st.session_state.D_val = 115.0
    st.session_state.ms_val = 95.0
    st.session_state.M_cool = 1.4
    st.session_state.spin_hz = 0.0
    st.session_state.crust_val = True
if "session_logs" not in st.session_state:
    st.session_state.session_logs = []
if "last_sig" not in st.session_state:
    st.session_state.last_sig = None

def append_log(level, msg, payload=None):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.session_logs.append(f"{ts} | {level:<7} | {msg}")
    log_telemetry_event(level, msg, payload=payload)

def set_preset(name, b, d, ms, m_target, crust=False, spin=0.0):
    st.session_state.B_val = float(b)
    st.session_state.D_val = float(d)
    st.session_state.ms_val = float(ms)
    st.session_state.M_cool = float(m_target)
    st.session_state.crust_val = bool(crust)
    st.session_state.spin_hz = float(spin)
    append_log("PRESET", f"Loaded '{name}' -> B={b}, Delta={d}, ms={ms}, M={m_target}, Spin={spin} Hz, Crust={crust}")

def compute_hartle_thorne(R_km, M_sol, spin_hz):
    """Computes Hartle-Thorne rotational oblateness, equatorial bulge, and spin mass boost."""
    R_cm = R_km * 1e5
    M_g = M_sol * M_sun
    f_kepler = 1045.0 * np.sqrt(M_sol / ((R_km / 10.0) ** 3))
    omega = 2.0 * np.pi * spin_hz
    eps_rot = (omega ** 2) * (R_cm ** 3) / max(G * M_g, 1.0)
    # Oblate spheroid axes (capped before mass-shedding breakup)
    shed_ratio = min(spin_hz / max(f_kepler, 1.0), 0.99)
    flat = min(0.36, 0.72 * eps_rot)
    r_eq = R_km * (1.0 + 0.35 * flat)
    r_pole = R_km * (1.0 - 0.65 * flat)
    mass_boost = 1.0 + 0.18 * (shed_ratio ** 2)
    return r_eq, r_pole, flat, f_kepler, shed_ratio, mass_boost

def build_3d_cutaway_figure(R_km, M_sol, Delta_MeV, has_crust, spin_hz, dm_core_km=0.0):
    r_eq, r_pole, flat, f_kep, shed_ratio, _ = compute_hartle_thorne(R_km, M_sol, spin_hz)
    sx = r_eq / max(R_km, 0.1)
    sz = r_pole / max(R_km, 0.1)

    fig = go.Figure()
    r_outer = R_km
    r_quark = R_km - (0.15 if has_crust else 0.0)
    cfl_frac = min(0.75, max(0.0, (Delta_MeV / 180.0) * 0.72))
    r_core = r_quark * (1.0 - cfl_frac)

    def add_octant_shell(radius, name, color, opacity=0.92):
        theta = np.linspace(0, np.pi, 36)
        phi = np.linspace(0, 1.5 * np.pi, 48)
        TH, PH = np.meshgrid(theta, phi)
        X = (radius * sx) * np.sin(TH) * np.cos(PH)
        Y = (radius * sx) * np.sin(TH) * np.sin(PH)
        Z = (radius * sz) * np.cos(TH)
        fig.add_trace(go.Surface(
            x=X, y=Y, z=Z, name=name, showscale=False, opacity=opacity,
            colorscale=[[0, color], [1, color]],
            hovertemplate=f"<b>{name}</b><br>R_eq: {radius*sx:.2f} km | R_pole: {radius*sz:.2f} km<extra></extra>"
        ))

    def add_cut_plane(r_in, r_out, plane_angle, name, color):
        rr = np.linspace(r_in, r_out, 16)
        tt = np.linspace(0, np.pi, 32)
        RR, TT = np.meshgrid(rr, tt)
        X = (RR * sx) * np.sin(TT) * np.cos(plane_angle)
        Y = (RR * sx) * np.sin(TT) * np.sin(plane_angle)
        Z = (RR * sz) * np.cos(TT)
        fig.add_trace(go.Surface(
            x=X, y=Y, z=Z, name=name, showscale=False, opacity=0.96,
            colorscale=[[0, color], [1, color]],
            hovertemplate=f"<b>{name}</b><extra></extra>"
        ))

    if dm_core_km > 0.15:
        add_octant_shell(dm_core_km, f"Dark-Matter Fermion Core (0–{dm_core_km*sx:.2f} km)", "#a855f7", opacity=1.0)
        for ang in [0.0, 1.5 * np.pi]:
            add_cut_plane(0.0, dm_core_km, ang, "DM Core Cross-Section", "#7e22ce")

    if r_core > max(0.2, dm_core_km + 0.1):
        add_octant_shell(r_core, f"Strange Quark Core (0–{r_core*sx:.2f} km)", "#f59e0b", opacity=0.98)
        for ang in [0.0, 1.5 * np.pi]:
            add_cut_plane(0.0, r_core, ang, "Core Cross-Section", "#d97706")

    if Delta_MeV > 0 and r_quark > r_core:
        add_octant_shell(r_quark, f"CFL Superconducting Layer ({r_core*sx:.2f}–{r_quark*sx:.2f} km)", "#10b981", opacity=0.88)
        for ang in [0.0, 1.5 * np.pi]:
            add_cut_plane(r_core, r_quark, ang, "CFL Cross-Section", "#059669")
    else:
        add_octant_shell(r_quark, f"Bare Quark Surface ({r_quark*sx:.2f} km)", "#ef4444", opacity=0.90)

    if has_crust:
        add_octant_shell(r_outer, f"Thin Nuclear Crust ({r_quark*sx:.2f}–{r_eq:.2f} km)", "#38bdf8", opacity=0.45)

    fig.update_layout(
        title=f"Hartle–Thorne 3D Cutaway: {M_sol:.2f} M☉ @ {spin_hz:.1f} Hz (R_eq={r_eq:.2f} km, R_pole={r_pole:.2f} km)",
        scene=dict(
            xaxis=dict(title="Equatorial X (km)", backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[-15, 15]),
            yaxis=dict(title="Equatorial Y (km)", backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[-15, 15]),
            zaxis=dict(title="Polar Spin Axis Z (km)", backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[-15, 15]),
            aspectmode="cube"
        ),
        template="plotly_dark", paper_bgcolor="#111827", height=560,
        margin=dict(l=10, r=10, t=50, b=10)
    )
    return fig, r_core * sx, r_quark * sx, r_eq, r_pole, flat, f_kep, shed_ratio

with st.sidebar:
    st.title("⚛️ Quarkie Control Deck")
    st.caption("Relativistic TOV & Degenerate Matter Lab")

    st.subheader("Quick Physics Presets")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("Classic MIT Bag", width="stretch"):
            set_preset("Classic MIT Bag", 57.0, 0.0, 95.0, 1.4, False, 0.0)
        if st.button("HESS J1731-347", width="stretch"):
            set_preset("HESS J1731-347", 54.0, 60.0, 90.0, 0.77, False, 0.0)
    with col_p2:
        if st.button("Multi-Candidate Fit", width="stretch"):
            set_preset("Multi-Candidate Fit", 56.0, 115.0, 95.0, 1.4, True, 205.0)
        if st.button("716 Hz Terzan 5ad", width="stretch"):
            set_preset("PSR J1748-2446ad (716 Hz)", 56.0, 115.0, 95.0, 1.4, True, 716.4)

    st.divider()
    st.subheader("Equation of State (EoS)")
    B_MeV = st.slider("MIT Bag Constant B (MeV/fm³)", 48.0, 95.0, key="B_val", step=0.5)
    Delta_MeV = st.slider("CFL Pairing Gap Δ (MeV)", 0.0, 180.0, key="D_val", step=2.5)
    ms_MeV = st.slider("Strange Quark Mass mₛ (MeV)", 80.0, 150.0, key="ms_val", step=2.5)

    st.divider()
    st.subheader("Spin, Thermal & Surface")
    M_cool = st.slider("Target Star Mass (M☉)", 0.6, 2.4, key="M_cool", step=0.05)
    spin_hz = st.slider("Hartle–Thorne Spin f (Hz)", 0.0, 800.0, key="spin_hz", step=5.0)
    has_crust = st.toggle("Include Thin Nuclear Crust (~150 m)", key="crust_val")
    st.divider()
    st.subheader("Dark-Matter Core Admixture")
    has_dm = st.toggle("Enable Two-Fluid Dark Matter Core", value=st.session_state.get("has_dm_val", False))
    dm_pct = st.slider("Dark Matter Mass Fraction (%)", 1.0, 15.0, st.session_state.get("dm_pct_val", 5.0), step=0.5, disabled=not has_dm)
    m_chi_gev = st.slider("DM Fermion Mass m_χ (GeV)", 1.0, 100.0, st.session_state.get("m_chi_val", 10.0), step=1.0, disabled=not has_dm)

    st.divider()
    st.subheader("Lab Snapshot Import (.json)")
    snap_file = st.file_uploader("Restore Experiment Snapshot", type=["json"], key="snap_uploader")
    if snap_file is not None and st.button("📥 Apply Loaded Snapshot", width="stretch"):
        try:
            loaded_p = parse_experiment_snapshot(snap_file.getvalue().decode("utf-8"))
            st.session_state.B_val = loaded_p["B_MeV"]
            st.session_state.D_val = loaded_p["Delta_MeV"]
            st.session_state.ms_val = loaded_p["ms_MeV"]
            st.session_state.M_cool = loaded_p["M_cool"]
            st.session_state.spin_hz = loaded_p["spin_hz"]
            st.session_state.crust_val = loaded_p["has_crust"]
            st.session_state.has_dm_val = loaded_p["has_dm"]
            st.session_state.dm_pct_val = loaded_p["dm_pct"]
            st.session_state.m_chi_val = loaded_p["m_chi_gev"]
            append_log("IMPORT", f"Restored snapshot: B={loaded_p['B_MeV']}, Delta={loaded_p['Delta_MeV']}, ms={loaded_p['ms_MeV']}")
            st.rerun()
        except Exception as exc:
            st.error(f"Snapshot import failed: {exc}")

df = solve_dm_admixed_quark_star(B_MeV, Delta_MeV, ms_MeV, dm_fraction_pct=(dm_pct if has_dm else 0.0), m_chi_GeV=m_chi_gev, num_points=65)
stable = df[df["Stable"]].copy() if not df.empty else pd.DataFrame()
unstable = df[~df["Stable"]].copy() if not df.empty else pd.DataFrame()

if stable.empty:
    st.error("No stable relativistic star configurations found for the selected EoS parameters. Try lowering B or Dark Matter fraction.")
    st.stop()

if has_crust:
    stable["Radius_km"] += 0.15
    unstable["Radius_km"] += 0.15

m_max_static = stable["Mass_Msun"].max()
r_max = stable.loc[stable["Mass_Msun"].idxmax(), "Radius_km"]
_, _, _, f_kep_peak, shed_peak, spin_boost = compute_hartle_thorne(r_max, m_max_static, spin_hz)
m_max = m_max_static * spin_boost
causal_ok = df["Causal"].all()
max_cs = df["Sound_Speed_c"].max()

if m_max_static >= 1.4:
    r_14 = np.interp(1.4, stable["Mass_Msun"], stable["Radius_km"])
    lam_14 = np.interp(1.4, stable["Mass_Msun"], stable["Tidal_Lambda"])
else:
    r_14, lam_14 = np.nan, np.nan

current_sig = (B_MeV, Delta_MeV, ms_MeV, M_cool, spin_hz, has_crust, has_dm, dm_pct if has_dm else 0.0, m_chi_gev if has_dm else 0.0)
if st.session_state.last_sig != current_sig:
    st.session_state.last_sig = current_sig
    lam_txt = f"{lam_14:.1f}" if not np.isnan(lam_14) else "N/A"
    r14_txt = f"{r_14:.2f} km" if not np.isnan(r_14) else "N/A"
    append_log(
        "SOLVE",
        f"B={B_MeV}, Delta={Delta_MeV}, ms={ms_MeV}, Spin={spin_hz} Hz, Crust={has_crust}, DM={dm_pct if has_dm else 0.0}% "
        f"=> M_max={m_max:.3f} M_sun, R(1.4)={r14_txt}, Lambda(1.4)={lam_txt}",
        payload={"B": B_MeV, "Delta": Delta_MeV, "ms": ms_MeV, "M_max": round(float(m_max), 4)}
    )

st.markdown("## 🌌 Quarkie: Exotic Degenerate Star & Stability Workbench")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Max Stable Mass (TOV + Spin)", f"{m_max:.2f} M☉", f"+{(spin_boost-1)*100:.1f}% centrifugal boost" if spin_hz > 0 else ("PASS ≥ 2.08 M☉ Pulsar" if m_max >= 2.08 else "Below 2.08 M☉"))
k2.metric("Canonical Radius R(1.4 M☉)", f"{r_14:.2f} km" if not np.isnan(r_14) else "Below 1.4 M☉", f"Peak Radius: {r_max:.2f} km")
k3.metric("LIGO Tidal Deformability Λ(1.4)", f"{lam_14:.1f}" if not np.isnan(lam_14) else "N/A", "PASS GW170817 (≤ 580)" if (not np.isnan(lam_14) and lam_14 <= 580) else "EXCEEDS LIGO LIMIT", delta_color="normal" if (not np.isnan(lam_14) and lam_14 <= 580) else "inverse")
k4.metric("Max Sound Speed (cₛ / c)", f"{max_cs:.3f} c", "CAUSAL (cₛ ≤ c)" if causal_ok else "SUPERLUMINAL VIOLATION", delta_color="normal" if causal_ok else "inverse")

st.write("")
tab1, tab2, tab3, tab_mag, tab4, tab5, tab_sky, tab6, tab7, tab8 = st.tabs([
    "📈 Mass–Radius & GW",
    "🪐 3D Interior Cutaway",
    "❄️ X-Ray Cooling",
    "🧲 Magnetar Spin-Down",
    "🏝️ Bayesian Island",
    "🔭 Candidate & Optimizer",
    "🗺️ Celestial Sky Map",
    "📄 Raw Data & Export",
    "📋 Session Logs",
    "🛠️ Debug Area"
])

with tab1:
    c_left, c_right = st.columns(2)
    with c_left:
        fig_mr = go.Figure()
        fig_mr.add_trace(go.Scatter(x=stable["Radius_km"], y=stable["Mass_Msun"], mode="lines", name="Static TOV Curve", line=dict(color="#10b981", width=4)))
        if spin_hz > 0:
            fig_mr.add_trace(go.Scatter(x=stable["Radius_km"] * (1.0 + 0.25 * shed_peak**2), y=stable["Mass_Msun"] * spin_boost, mode="lines", name=f"Rotating ({spin_hz:.0f} Hz)", line=dict(color="#38bdf8", width=2.5, dash="dot")))
        fig_mr.add_trace(go.Scatter(x=unstable["Radius_km"], y=unstable["Mass_Msun"], mode="lines", name="Unstable Collapse", line=dict(color="#ef4444", width=2, dash="dash")))
        obs_data = [
            ("PSR J0740+6620 (NICER)", 12.39, 2.08, 1.30, 0.07, "#38bdf8"),
            ("PSR J0030+0451 (NICER)", 13.02, 1.44, 1.15, 0.15, "#a78bfa"),
            ("HESS J1731-347 (Candidate)", 10.40, 0.77, 0.86, 0.17, "#f59e0b"),
        ]
        for name, ro, mo, re, me, col in obs_data:
            fig_mr.add_trace(go.Scatter(x=[ro], y=[mo], mode="markers", name=name, error_x=dict(type="data", array=[re], visible=True, color=col), error_y=dict(type="data", array=[me], visible=True, color=col), marker=dict(color=col, size=10)))
        fig_mr.add_hline(y=2.0, line_dash="dot", line_color="#64748b", annotation_text="2.0 M☉ Pulsar Floor")
        fig_mr.update_layout(title="Mass–Radius Stability Curve vs. Telescopes", xaxis_title="Radius R (km)", yaxis_title="Mass M (Solar Masses, M☉)", xaxis=dict(range=[4.5, 15.5], gridcolor="#1e293b"), yaxis=dict(range=[0.0, 2.95], gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=500, legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_mr, width="stretch")

    with c_right:
        fig_lam = go.Figure()
        fig_lam.add_trace(go.Scatter(x=stable["Mass_Msun"], y=stable["Tidal_Lambda"], mode="lines", name="Your Quark Star Model", line=dict(color="#3b82f6", width=4)))
        fig_lam.add_trace(go.Scatter(x=[1.4], y=[190], mode="markers", name="LIGO GW170817 (Λ₁.₄ = 190⁺³⁹⁰₋₁₂₀)", error_y=dict(type="data", symmetric=False, array=[390], arrayminus=[120], visible=True, color="#f43f5e"), marker=dict(color="#f43f5e", size=11, symbol="square")))
        fig_lam.add_hline(y=580, line_dash="dash", line_color="#f43f5e", annotation_text="LIGO Max Allowed (Λ = 580)")
        fig_lam.update_layout(title="Gravitational-Wave Tidal Deformability (Λ)", xaxis_title="Mass M (Solar Masses, M☉)", yaxis_title="Tidal Deformability Λ (Log Scale)", xaxis=dict(range=[0.4, 2.6], gridcolor="#1e293b"), yaxis=dict(type="log", range=[0, 4.3], gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=500, legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_lam, width="stretch")

    with st.expander("🌊 Binary Merger Gravitational-Wave Inspiral & 5PN Tidal Phase Shift", expanded=False):
        lam_gw = float(lam_14) if not np.isnan(lam_14) else 250.0
        gw_sim_df = simulate_binary_inspiral(1.4, 1.4, lambda_qs=lam_gw, lambda_ns=750.0, dist_mpc=40.0, n_pts=1000)
        fig_gw = go.Figure()
        fig_gw.add_trace(go.Scatter(x=gw_sim_df["Time_s"], y=gw_sim_df["Strain_QuarkStar"], mode="lines", name=f"Quark Star Binary (Λ={lam_gw:.0f})", line=dict(color="#10b981", width=2)))
        fig_gw.add_trace(go.Scatter(x=gw_sim_df["Time_s"], y=gw_sim_df["Strain_HadronicNS"], mode="lines", name="Hadronic NS Reference (Λ=750)", line=dict(color="#f43f5e", width=1.5, dash="dot")))
        fig_gw.update_layout(title=f"GW170817-like Chirp Strain h+(t) at 40 Mpc (ΔΦ_tidal = {gw_sim_df['Phase_Offset_rad'].iloc[-1]:.2f} rad)", xaxis_title="Time to Merger (s)", yaxis_title="Strain h+", template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=320)
        st.plotly_chart(fig_gw, width="stretch")

with tab2:
    st.subheader("🪐 Hartle–Thorne 3D Relativistic Quark Star Cutaway")
    m_3d = min(M_cool, m_max_static)
    r_3d = float(np.interp(m_3d, stable["Mass_Msun"], stable["Radius_km"]))
    rho_c_3d = float(np.interp(m_3d, stable["Mass_Msun"], stable["Rho_Central"]))
    comp_3d = (G * (m_3d * M_sun)) / ((r_3d * 1e5) * c**2)
    z_surf = (1.0 / np.sqrt(max(1.0 - 2.0 * comp_3d, 0.05))) - 1.0

    col_3d_l, col_3d_r = st.columns([2.2, 1])
    with col_3d_l:
        dm_r_3d = float(np.interp(m_3d, stable["Mass_Msun"], stable["DM_Core_Radius_km"])) if "DM_Core_Radius_km" in stable.columns else 0.0
        fig_3d, r_core_km, r_qk_km, r_eq_km, r_pole_km, flat_val, f_kep_3d, shed_3d = build_3d_cutaway_figure(r_3d, m_3d, Delta_MeV, has_crust, spin_hz, dm_core_km=dm_r_3d)
        st.plotly_chart(fig_3d, width="stretch")

    with col_3d_r:
        st.markdown("#### Hartle–Thorne Rotation & Layers")
        st.metric("Spin Rate vs. Shedding Limit", f"{spin_hz:.1f} / {f_kep_3d:.0f} Hz", "BOUND (Survives Spin)" if spin_hz <= f_kep_3d else "MASS-SHEDDING BREAKUP!", delta_color="normal" if spin_hz <= f_kep_3d else "inverse")
        st.metric("Equatorial Bulge / Polar Axis", f"{r_eq_km:.2f} / {r_pole_km:.2f} km", f"Oblateness Flattening: {flat_val*100:.1f}%")
        st.metric("Central Core Density ρ_c", f"{rho_c_3d:.2e} g/cm³", f"Surface Redshift z = {z_surf:.3f}")
        st.markdown(f"""
        * **🟡 Strange Quark Core (`0.00 – {r_core_km:.2f} km`):** Deconfined up, down, and strange quark core.
        * **🟢 CFL Superconducting Mantle (`{r_core_km:.2f} – {r_qk_km:.2f} km`):** Cooper-paired superfluid (`Δ = {Delta_MeV:.1f} MeV`).
        * **🔵 Surface (`{r_qk_km:.2f} – {r_eq_km:.2f} km`):** {"Thin normal-matter crust (~150 m)." if has_crust else "Bare quark surface."}
        """)

    with st.expander("📐 Radial Interior Structure Profile P(r), ρ(r), m(r)", expanded=False):
        prof_df, _, _ = compute_radial_interior_profile(m_3d, B_MeV, Delta_MeV, ms_MeV, has_crust=has_crust)
        if not prof_df.empty:
            fig_prof = go.Figure()
            fig_prof.add_trace(go.Scatter(x=prof_df["Radius_km"], y=prof_df["Density_g_cm3"], mode="lines", name="Density ρ(r) (g/cm³)", line=dict(color="#f59e0b", width=2.5)))
            fig_prof.add_trace(go.Scatter(x=prof_df["Radius_km"], y=prof_df["Enclosed_Mass_Msun"], mode="lines", name="Enclosed Mass m(r) (M☉)", yaxis="y2", line=dict(color="#38bdf8", width=2.5)))
            fig_prof.update_layout(
                title=f"Radial Interior Profile for {m_3d:.2f} M☉",
                xaxis_title="Radial Coordinate r (km)",
                yaxis=dict(title="Density (g/cm³)", type="log", gridcolor="#1e293b"),
                yaxis2=dict(title="Enclosed Mass (M☉)", overlaying="y", side="right"),
                template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=320
            )
            st.plotly_chart(fig_prof, width="stretch")

with tab3:
    age, T_s, L_x, m_used, r_used = simulate_thermal_cooling(M_cool, B_MeV, Delta_MeV, ms_MeV)
    age_u, T_su, L_xu, _, _ = simulate_thermal_cooling(M_cool, B_MeV, 0.0, ms_MeV)
    st.info(f"Tracking thermal evolution for a **{m_used:.2f} M☉** quark star (**R = {r_used:.2f} km**) from 10 seconds post-supernova out to 100,000 years.")
    c_t1, c_t2 = st.columns(2)
    with c_t1:
        fig_temp = go.Figure()
        fig_temp.add_trace(go.Scatter(x=age, y=T_s, mode="lines", name=f"Your Model (Δ = {Delta_MeV:.0f} MeV)", line=dict(color="#a855f7", width=3.5)))
        fig_temp.add_trace(go.Scatter(x=age_u, y=T_su, mode="lines", name="Unpaired Quark Reference (Δ = 0)", line=dict(color="#64748b", width=2, dash="dash")))
        fig_temp.update_layout(title="Redshifted Surface Temperature T∞ (K)", xaxis=dict(type="log", title="Age (Years)", gridcolor="#1e293b"), yaxis=dict(type="log", title="Surface Temp T∞ (K)", gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=460)
        st.plotly_chart(fig_temp, width="stretch")
    with c_t2:
        fig_lum = go.Figure()
        fig_lum.add_trace(go.Scatter(x=age, y=L_x, mode="lines", name=f"Your Model (Δ = {Delta_MeV:.0f} MeV)", line=dict(color="#f97316", width=3.5)))
        fig_lum.add_trace(go.Scatter(x=age_u, y=L_xu, mode="lines", name="Unpaired Quark Reference (Δ = 0)", line=dict(color="#64748b", width=2, dash="dash")))
        fig_lum.update_layout(title="Thermal X-Ray Luminosity L∞ (erg/s)", xaxis=dict(type="log", title="Age (Years)", gridcolor="#1e293b"), yaxis=dict(type="log", title="Photon Luminosity (erg/s)", gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=460)
        st.plotly_chart(fig_lum, width="stretch")

with tab_mag:
    st.subheader("🧲 Magnetar & Pulsar Magnetic Dipole + GW Spin-Down Evolution")
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        b_exp = st.slider("Surface Dipole Field log₁₀(B / G)", 11.0, 15.5, 14.2, step=0.1)
    with mc2:
        p0_ms = st.slider("Birth Spin Period P₀ (ms)", 1.0, 20.0, 2.0, step=0.5)
    with mc3:
        ellip_exp = st.slider("Quadrupole Ellipticity log₁₀(ε)", -8.0, -4.0, -6.0, step=0.25)
    with mc4:
        b_dec = st.slider("Hall/Ohmic Field Decay (yr)", 1000.0, 100000.0, 15000.0, step=1000.0)

    m_mag = min(M_cool, m_max_static)
    r_mag = float(np.interp(m_mag, stable["Mass_Msun"], stable["Radius_km"]))
    mag_df = simulate_magnetar_spindown(m_mag, r_mag, B_gauss=(10.0 ** b_exp), P0_ms=p0_ms, ellipticity=(10.0 ** ellip_exp), b_decay_yr=b_dec)

    cur_row = mag_df.iloc[-1]
    mm1, mm2, mm3 = st.columns(3)
    mm1.metric("Final Period at 1 Myr", f"{cur_row['Period_ms']:.1f} ms", f"Spin Freq: {cur_row['Spin_Freq_Hz']:.2f} Hz")
    mm2.metric("Initial Spin-Down Power Ė₀", f"{mag_df.iloc[0]['SpinDown_Luminosity_erg_s']:.2e} erg/s", "Magnetar Outburst Regime" if b_exp >= 14.0 else "Canonical Pulsar")
    mm3.metric("Effective Braking Index n", f"{mag_df.iloc[0]['Braking_Index_n']:.2f}", "n=5 GW Dominated | n=3 Pure Dipole")

    ml, mr = st.columns(2)
    with ml:
        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=mag_df["Age_yr"], y=mag_df["Period_ms"], mode="lines", name="Spin Period P(t)", line=dict(color="#38bdf8", width=3)))
        fig_p.update_layout(title="Rotational Period Evolution P(t)", xaxis=dict(type="log", title="Age (Years)", gridcolor="#1e293b"), yaxis=dict(type="log", title="Spin Period P (ms)", gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=440)
        st.plotly_chart(fig_p, width="stretch")
    with mr:
        fig_ed = go.Figure()
        fig_ed.add_trace(go.Scatter(x=mag_df["Age_yr"], y=mag_df["SpinDown_Luminosity_erg_s"], mode="lines", name="Dipole + GW Luminosity Ė(t)", line=dict(color="#f59e0b", width=3)))
        fig_ed.update_layout(title="Spin-Down Energy Loss Luminosity Ė(t)", xaxis=dict(type="log", title="Age (Years)", gridcolor="#1e293b"), yaxis=dict(type="log", title="Luminosity Ė (erg/s)", gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=440)
        st.plotly_chart(fig_ed, width="stretch")

with tab4:
    safe_w, tot_c = get_safe_worker_count(0.75)
    st.markdown(f"Run a parallel 2-stage Monte Carlo scan + high-res retest using **{safe_w} of {tot_c} CPU cores (Memory-Safe Thread Pool)**")

    c_b1, c_b2, c_b3 = st.columns(3)
    with c_b1:
        n_iter = st.slider("Stage 1 Broad Universes", 100, 1500, 400, step=50)
    with c_b2:
        n_retest = st.slider("Stage 2 High-Res Retests", 50, 600, 150, step=25)
    with c_b3:
        cpu_pct = st.slider("Max CPU Utilization (%)", 25, 85, 75, step=5) / 100.0

    if st.button("🚀 Run Parallel Island Scan & High-Res Retest", type="primary"):
        append_log("BATCH", f"Started 2-Stage Scan ({n_iter} broad + {n_retest} retests)")
        rng = np.random.default_rng()
        broad_params = list(zip(rng.uniform(50.0, 95.0, n_iter), rng.uniform(0.0, 180.0, n_iter), rng.uniform(80.0, 145.0, n_iter)))
        prog = st.progress(0, text="Stage 1: Broad Parameter Sweep...")
        scan_df, t1, used_w, _ = run_parallel_batch(broad_params, num_points=35, core_fraction=cpu_pct, progress_callback=lambda d, t: prog.progress(int(60 * d / t), text=f"Stage 1: {d}/{t} universes solved on {used_w} workers..."))
        scan_df["Stage"] = "Broad Sweep"

        top_hits = scan_df[scan_df["LogLikelihood"] > -25.0].head(max(12, int(n_iter * 0.15)))
        if not top_hits.empty and n_retest > 0:
            retest_params = []
            for _ in range(n_retest):
                anc = top_hits.iloc[rng.integers(0, len(top_hits))]
                retest_params.append((
                    float(np.clip(anc["B_MeV"] + rng.normal(0.0, 2.0), 48.0, 95.0)),
                    float(np.clip(anc["Delta_MeV"] + rng.normal(0.0, 6.0), 0.0, 185.0)),
                    float(np.clip(anc["ms_MeV"] + rng.normal(0.0, 4.0), 80.0, 150.0))
                ))
            retest_df, t2, _, _ = run_parallel_batch(retest_params, num_points=70, core_fraction=cpu_pct, progress_callback=lambda d, t: prog.progress(60 + int(40 * d / t), text=f"Stage 2 Retest: {d}/{t} high-res refinements..."))
            retest_df["Stage"] = "High-Res Retest"
            scan_df = pd.concat([scan_df, retest_df], ignore_index=True)
        else:
            t2 = 0.0

        prog.progress(100, text=f"Completed {len(scan_df)} models in {t1+t2:.2f}s!")
        valid_plot = scan_df[scan_df["LogLikelihood"] > -100].copy()
        if not valid_plot.empty:
            best_row = valid_plot.sort_values("LogLikelihood", ascending=False).iloc[0]
            st.success(f"**Best Island Candidate ({best_row['Stage']}):** B = `{best_row['B_MeV']:.1f} MeV/fm³`, Δ = `{best_row['Delta_MeV']:.1f} MeV`, mₛ = `{best_row['ms_MeV']:.1f} MeV` → **M_max = {best_row['M_max']:.2f} M☉**, **R(1.4) = {best_row['R_14']:.2f} km**, **Λ(1.4) = {best_row['Lambda_14']:.1f}**")
            fig_isl = px.scatter(valid_plot, x="B_MeV", y="Delta_MeV", color="Status", symbol="Stage", size="M_max", hover_data=["ms_MeV", "M_max", "R_14", "Lambda_14", "LogLikelihood"], color_discrete_map={"Viable Island": "#10b981", "Excluded": "#475569"}, title="2-Stage Adaptive Search: Discovered Island of Viable Quark Star Parameters")
            fig_isl.update_layout(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=520)
            st.plotly_chart(fig_isl, width="stretch")

with tab5:
    st.subheader("🔭 Real Compact-Object Observatory & 75%-CPU Inverse χ² Optimizer")

    with st.expander("🎯 Run Multi-Candidate Inverse χ² Optimizer (Pinpoint Best B, Δ, mₛ)", expanded=False):
        c_opt1, c_opt2, c_opt3 = st.columns([1.2, 1.2, 1.6])
        with c_opt1:
            opt_pop = st.slider("Candidates / Generation", 120, 600, 300, step=60)
        with c_opt2:
            opt_gens = st.slider("Refinement Generations", 2, 4, 3, step=1)
        with c_opt3:
            st.write("")
            if st.button("🎯 Optimize (B, Δ, mₛ) Across All 6 Candidates", type="primary", width="stretch"):
                prog_opt = st.progress(0, text="Initializing Inverse Optimizer...")
                opt_df, dt_opt, w_opt, c_opt = run_inverse_chi2_optimizer(
                    pop_per_gen=opt_pop, generations=opt_gens, core_fraction=0.75,
                    progress_callback=lambda frac, msg: prog_opt.progress(min(100, int(frac * 100)), text=msg)
                )
                if not opt_df.empty:
                    st.session_state.opt_results = opt_df
                    best_o = opt_df.iloc[0]
                    append_log("OPTIM", f"Inverse Optimizer ({dt_opt:.1f}s): Best Chi2={best_o['Total_Chi2']} at B={best_o['B_MeV']}, Delta={best_o['Delta_MeV']}, ms={best_o['ms_MeV']}, Crust={best_o['Has_Crust']}")

        if "opt_results" in st.session_state and not st.session_state.opt_results.empty:
            best_o = st.session_state.opt_results.iloc[0]
            st.success(
                f"**Optimal Global Fit (Gen {int(best_o['Generation'])}):** "
                f"B = `{best_o['B_MeV']} MeV/fm³`, Δ = `{best_o['Delta_MeV']} MeV`, mₛ = `{best_o['ms_MeV']} MeV`, "
                f"Crust = `{best_o['Has_Crust']}` → **Total χ² = {best_o['Total_Chi2']}** "
                f"({int(best_o['Strong_Matches'])}/6 Strong Matches ≤1σ | f_Kepler = {best_o['f_Kepler_Hz']} Hz)"
            )
            if st.button("✨ Snap Sliders & 3D Cutaway to Optimal Fit"):
                set_preset("Inverse Chi2 Optimal Fit", best_o["B_MeV"], best_o["Delta_MeV"], best_o["ms_MeV"], 1.4, bool(best_o["Has_Crust"]), 0.0)
                st.rerun()

    c_api1, c_api2, c_api3 = st.columns(3)
    with c_api1:
        if st.button("📡 Sync SIMBAD / Sesame Coordinates", width="stretch"):
            dbg_list = []
            with st.spinner("Querying CDS Sesame Mirrors..."):
                st.session_state.cand_catalog = sync_simbad_coordinates(pd.DataFrame(BASE_CANDIDATES), debug_records=dbg_list)
                st.session_state.setdefault("api_debug", []).extend(dbg_list)
                append_log("API", "Synced live J2000 coordinates via CDS Sesame mirror")
    with c_api2:
        if st.button("🌀 Pull Fastest ATNF Pulsars", width="stretch"):
            dbg_list = []
            with st.spinner("Querying ATNF/VizieR Mirror..."):
                st.session_state.atnf_df = pull_atnf_fastest_pulsars(limit=20, debug_records=dbg_list)
                st.session_state.setdefault("api_debug", []).extend(dbg_list)
                append_log("API", f"Pulled {len(st.session_state.atnf_df)} fastest millisecond pulsars")
    with c_api3:
        if st.button("🌊 Pull LIGO GWOSC Mergers", width="stretch"):
            dbg_list = []
            with st.spinner("Querying LIGO/Virgo GWOSC API..."):
                st.session_state.gw_df = pull_ligo_compact_mergers(debug_records=dbg_list)
                st.session_state.setdefault("api_debug", []).extend(dbg_list)
                append_log("API", f"Pulled {len(st.session_state.gw_df)} compact merger events")

    c_ds1, c_ds2 = st.columns([2, 1])
    with c_ds1:
        cat_mode = st.radio(
            "Observational Dataset:",
            ["Base 6-Target Benchmark", "Extended 10-Target Catalog", "Custom Uploaded CSV"],
            horizontal=True
        )
    with c_ds2:
        if st.button("📂 Load Cached Offline Datasets", width="stretch"):
            st.session_state.atnf_df = load_local_dataset("atnf")
            st.session_state.gw_df = load_local_dataset("ligo")
            append_log("DATASET", "Loaded local cached ATNF & LIGO datasets")

    if cat_mode == "Custom Uploaded CSV":
        custom_csv = st.file_uploader("Upload Observational Catalog (.csv)", type=["csv"], key="custom_cat_upload")
        if custom_csv is not None:
            raw_custom = pd.read_csv(custom_csv)
            clean_custom, errs = validate_candidate_catalog(raw_custom)
            if errs:
                st.error("; ".join(errs))
                st.session_state.cand_catalog = pd.DataFrame(BASE_CANDIDATES)
            else:
                st.session_state.cand_catalog = clean_custom
                st.success(f"Loaded {len(clean_custom)} custom targets.")
        elif "cand_catalog" not in st.session_state:
            st.session_state.cand_catalog = pd.DataFrame(BASE_CANDIDATES)
    elif "cand_catalog" not in st.session_state or st.session_state.get("cat_mode") != cat_mode:
        st.session_state.cat_mode = cat_mode
        if "Extended" in cat_mode:
            st.session_state.cand_catalog = load_local_dataset("candidates_extended")
        else:
            st.session_state.cand_catalog = pd.DataFrame(BASE_CANDIDATES)

    cat_df = st.session_state.cand_catalog
    report_df, total_chi2, m_pk, f_kep = evaluate_model_against_candidates(
        B_MeV, Delta_MeV, ms_MeV, has_crust=has_crust, catalog_df=cat_df
    )
    strong_cnt = int(report_df["Verdict"].str.contains("STRONG MATCH").sum())
    spin_pass = f_kep >= 716.4

    m1, m2, m3 = st.columns(3)
    m1.metric("Current Multi-Candidate χ²", f"{total_chi2:.2f}", f"{strong_cnt}/{len(report_df)} Strong Matches (≤1σ)")
    m2.metric("Keplerian Spin Limit (f_K)", f"{f_kep:.0f} Hz", "SURVIVES 716 Hz PSR J1748-2446ad" if spin_pass else "BREAKS AT 716 Hz")
    m3.metric("TOV Mass Ceiling", f"{m_pk:.2f} M☉", "Covers 2.08 M☉ Pulsars" if m_pk >= 2.08 else "Below 2.08 M☉")

    st.caption("👆 Click any row in the scorecard below to inspect its full observational dossier and load it into the 3D cutaway.")
    selection = st.dataframe(report_df, width="stretch", on_select="rerun", selection_mode="single-row", key="cand_table_select")
    selected_rows = selection.selection.rows if selection and hasattr(selection, "selection") else []
    default_idx = selected_rows[0] if selected_rows else 0
    cand_names = list(cat_df["Name"])
    chosen_name = st.selectbox("Inspect Candidate Dossier:", cand_names, index=default_idx, key="cand_dossier_picker")

    c_idx = cand_names.index(chosen_name)
    c_meta = cat_df.iloc[c_idx]
    c_eval = report_df.iloc[c_idx]

    st.markdown(f"""
    <div class="dossier-card">
        <h4 style="margin-top:0; color:#38bdf8;">🛰️ {c_meta['Name']} — {c_meta['Category']}</h4>
        <p style="color:#cbd5e1; font-size:0.95rem;">{CANDIDATE_NOTES.get(c_meta['Name'], '')}</p>
    </div>
    """, unsafe_allow_html=True)

    dc1, dc2, dc3, dc4 = st.columns(4)
    dc1.metric("Observed Mass", f"{c_meta['Mass_Msun']:.3f} M☉", f"+{c_meta['Mass_Err_Plus']} / -{c_meta['Mass_Err_Minus']} M☉")
    dc2.metric("Observed vs. Model Radius", f"{c_eval['Model_Radius_km']} km", f"Obs: {c_meta['Radius_km']:.2f} km ({c_eval['Sigma_Deviation']}σ)")
    dc3.metric("Predicted Tidal Λ", f"{c_eval['Model_Lambda']}", c_eval["Verdict"])
    ra_txt = f"{c_meta['RA_deg']:.4f}°" if ("RA_deg" in c_meta and not pd.isna(c_meta["RA_deg"])) else "Click Sync SIMBAD"
    dec_txt = f"{c_meta['Dec_deg']:.4f}°" if ("Dec_deg" in c_meta and not pd.isna(c_meta["Dec_deg"])) else "J2000 Sky"
    dc4.metric("J2000 Sky Position", ra_txt, f"Dec: {dec_txt}")

    act1, act2, act3 = st.columns([1.4, 1.4, 2.2])
    with act1:
        if st.button(f"🪐 Load {c_meta['Mass_Msun']:.2f} M☉ into 3D Cutaway", width="stretch"):
            st.session_state.M_cool = float(np.clip(c_meta["Mass_Msun"], 0.6, 2.4))
            st.success(f"Loaded **{c_meta['Mass_Msun']:.2f} M☉**! Open **🪐 3D Interior Cutaway**.")
    with act2:
        simbad_link = "https://simbad." + "cfa.harvard.edu/simbad/sim-id?Ident=" + quote(str(c_meta["Simbad_ID"]))
        st.link_button("🌐 Open in SIMBAD Archive", simbad_link, width="stretch")
    with act3:
        st.info(f"**Mission:** {c_meta['Instrument']} | **SIMBAD ID:** `{c_meta['Simbad_ID']}`")

    if "atnf_df" in st.session_state and not st.session_state.atnf_df.empty:
        with st.expander("🌀 Live ATNF Millisecond Pulsars (Click Row to Test Spin Rate)", expanded=True):
            atnf_df = st.session_state.atnf_df
            sel_psr = st.dataframe(atnf_df, width="stretch", on_select="rerun", selection_mode="single-row", key="atnf_select")
            psr_rows = sel_psr.selection.rows if sel_psr and hasattr(sel_psr, "selection") else []
            p_row = atnf_df.iloc[psr_rows[0] if psr_rows else 0]
            p_freq = float(p_row["Spin_Freq_Hz"])
            survives_psr = f_kep >= p_freq
            pc1, pc2, pc3 = st.columns([1.4, 1.4, 1.2])
            pc1.metric(f"Selected Pulsar: {p_row['PSRJ']}", f"{p_freq:.1f} Hz", f"Period P₀ = {float(p_row['P0_sec'])*1000:.3f} ms")
            pc2.metric("Keplerian Spin Test", "SURVIVES" if survives_psr else "BREAKS APART", f"Model f_K = {f_kep:.1f} Hz")
            with pc3:
                st.write("")
                if st.button(f"🌀 Spin 3D Star at {p_freq:.0f} Hz", width="stretch"):
                    st.session_state.spin_hz = float(min(p_freq, 800.0))
                    st.success(f"Set spin to **{min(p_freq, 800.0):.1f} Hz**! View in **🪐 3D Interior Cutaway**.")

    if "gw_df" in st.session_state and not st.session_state.gw_df.empty:
        with st.expander("🌊 Live LIGO/Virgo Compact Merger Events (Click Row to Inspect)", expanded=True):
            gw_df = st.session_state.gw_df
            sel_gw = st.dataframe(gw_df, width="stretch", on_select="rerun", selection_mode="single-row", key="gw_select")
            gw_rows = sel_gw.selection.rows if sel_gw and hasattr(sel_gw, "selection") else []
            g_row = gw_df.iloc[gw_rows[0] if gw_rows else 0]
            m1_g, m2_g = float(g_row["Mass_1_Msun"]), float(g_row["Mass_2_Msun"])
            gc1, gc2, gc3 = st.columns([1.4, 1.4, 1.2])
            gc1.metric(f"Merger: {g_row['Event']}", f"{m1_g:.2f} + {m2_g:.2f} M☉", f"Chirp Mass: {g_row['Chirp_Mass_Msun']} M☉")
            gc2.metric("TOV Mass Compatibility", "BOTH BOUND" if m_pk >= m1_g else ("M₂ BOUND ONLY" if m_pk >= m2_g else "EXCEEDS TOV"), f"Model M_max = {m_pk:.2f} M☉")
            with gc3:
                st.write("")
                if st.button(f"🪐 Load M₂ ({m2_g:.2f} M☉) to 3D", width="stretch"):
                    st.session_state.M_cool = float(np.clip(m2_g, 0.6, 2.4))
                    st.success(f"Loaded **{m2_g:.2f} M☉** into 3D Cutaway!")

with tab_sky:
    st.subheader("🗺️ Multi-Messenger Celestial Sky Map (SIMBAD / ATNF / LIGO)")
    if "cand_catalog" not in st.session_state or "RA_deg" not in st.session_state.cand_catalog.columns:
        if st.button("📡 Sync Live Sky Coordinates Now", type="primary"):
            with st.spinner("Resolving J2000 Coordinates via IDIA Mirror..."):
                st.session_state.cand_catalog = sync_simbad_coordinates(pd.DataFrame(BASE_CANDIDATES))
                st.session_state.atnf_df = pull_atnf_fastest_pulsars(limit=25)
                st.rerun()
    fig_sky = build_celestial_skymap(st.session_state.get("cand_catalog", pd.DataFrame(BASE_CANDIDATES)), st.session_state.get("atnf_df"))
    st.plotly_chart(fig_sky, width="stretch")

with tab6:
    st.subheader("📄 Raw EoS Curve Data & Publication Export")
    st.dataframe(df, width="stretch")
    c_exp1, c_exp2, c_exp3, c_exp4 = st.columns(4)
    with c_exp1:
        st.download_button("⬇️ Curve CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="quarkie_custom_curve.csv", mime="text/csv", width="stretch")
    with c_exp2:
        tex_str = generate_latex_report(B_MeV, Delta_MeV, ms_MeV, spin_hz, has_crust, m_max, r_14, lam_14, max_cs, total_chi2, f_kep, report_df)
        st.download_button("📝 LaTeX (.tex)", data=tex_str.encode("utf-8"), file_name="quarkie_manuscript.tex", mime="text/plain", width="stretch")
    with c_exp3:
        pdf_bytes = generate_pdf_report(B_MeV, Delta_MeV, ms_MeV, spin_hz, has_crust, m_max, r_14, lam_14, max_cs, total_chi2, f_kep, stable, report_df)
        st.download_button("📑 Summary (.pdf)", data=pdf_bytes, file_name="quarkie_summary.pdf", mime="application/pdf", width="stretch")
    with c_exp4:
        snap_dict = build_experiment_snapshot(
            B_MeV, Delta_MeV, ms_MeV, M_cool, spin_hz, has_crust, has_dm, dm_pct, m_chi_gev,
            m_max, r_14, lam_14, max_cs, causal_ok, total_chi2, f_kep, report_df
        )
        st.download_button("🧬 Snapshot (.json)", data=json.dumps(snap_dict, indent=2).encode("utf-8"), file_name="quarkie_snapshot.json", mime="application/json", width="stretch")

    with st.expander("📊 Reference EoS Benchmark Dataset (datasets/eos_benchmarks.csv)", expanded=False):
        eos_bench_df = load_local_dataset("eos_benchmarks")
        if not eos_bench_df.empty:
            st.dataframe(eos_bench_df, width="stretch")

with tab7:
    st.subheader("Session Diagnostic & Physics Telemetry Log")
    log_text = "\n".join(st.session_state.session_logs)
    c_log1, c_log2, c_log3 = st.columns(3)
    with c_log1:
        st.download_button("⬇️ Download Session Log (.log)", data=log_text.encode("utf-8"), file_name=f"quarkie_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", mime="text/plain", width="stretch")
    with c_log2:
        if st.button("💾 Save Session Log to logs/", width="stretch"):
            out_file = os.path.join(LOG_DIR, f"quarkie_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(log_text + "\n")
            st.success(f"Saved log to: {out_file}")
    with c_log3:
        if st.button("🗑️ Clear Session Log", width="stretch"):
            st.session_state.session_logs = []
            st.rerun()
    st.text_area("Live Log Stream", value=log_text, height=300)

    recent_logs = list_recent_logs(limit=15)
    if recent_logs:
        with st.expander("🗂️ Persisted Log Files in logs/ (Session & Telemetry)", expanded=False):
            logs_df = pd.DataFrame(recent_logs)
            st.dataframe(logs_df[["File", "Size_KB", "Modified"]], width="stretch")
            picked_log = st.selectbox("Inspect Log File:", [r["File"] for r in recent_logs])
            picked_path = next(r["Path"] for r in recent_logs if r["File"] == picked_log)
            st.code(read_log_tail(picked_path, max_lines=80), language="text")

with tab8:
    st.subheader("🛠️ System Diagnostics, API Telemetry & Debug Log")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Python Runtime", platform.python_version())
    d2.metric("CPU Logical Cores", os.cpu_count() or 1)
    d3.metric("Solver Points / Curve", len(df))
    d4.metric("Surface Density ρ₀", f"{df.iloc[0]['Rho_Central']:.2e} g/cm³" if not df.empty else "N/A")

    api_dbg_df = pd.DataFrame(st.session_state.get("api_debug", []))
    debug_lines = [
        f"=== QUARKIE VERBOSE DEBUG DUMP ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===",
        f"OS: {platform.platform()} | Python: {sys.version.split()[0]} | Cores: {os.cpu_count()}",
        f"Active EoS: B={B_MeV} MeV/fm^3, Delta={Delta_MeV} MeV, ms={ms_MeV} MeV, Spin={spin_hz} Hz, Crust={has_crust}",
        f"TOV Peak: M_max={m_max:.4f} M_sun | Max Sound Speed={max_cs:.4f} c | Causal={causal_ok}",
        "",
        "--- API TELEMETRY TRACE ---"
    ]
    if not api_dbg_df.empty:
        for _, r_dbg in api_dbg_df.iterrows():
            debug_lines.append(f"[{r_dbg['Source']}] HTTP {r_dbg['Status']} ({r_dbg['Latency_ms']} ms) | {r_dbg['URL']} | {r_dbg['Raw_Preview']}")
    else:
        debug_lines.append("No GUI API calls made yet in this browser session.")

    debug_lines.append("\n--- FULL SESSION EVENT STREAM ---")
    debug_lines.extend(st.session_state.session_logs)
    full_debug_text = "\n".join(debug_lines)

    b_dbg1, b_dbg2, b_dbg3 = st.columns(3)
    with b_dbg1:
        st.download_button("⬇️ Download Debug Log (.debug.log)", data=full_debug_text.encode("utf-8"), file_name=f"quarkie_DEBUG_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", mime="text/plain", width="stretch")
    with b_dbg2:
        if st.button("💾 Save Debug Log to logs\\ Folder", width="stretch"):
            dbg_file = os.path.join(LOG_DIR, f"quarkie_dashboard_DEBUG_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
            with open(dbg_file, "w", encoding="utf-8") as f:
                f.write(full_debug_text + "\n")
            st.success(f"Saved debug log to: {dbg_file}")
    with b_dbg3:
        if st.button("🧪 Run Live API Endpoint Ping Test", width="stretch"):
            ping_records = []
            sync_simbad_coordinates(pd.DataFrame(BASE_CANDIDATES).head(1), debug_records=ping_records)
            pull_atnf_fastest_pulsars(limit=3, debug_records=ping_records)
            pull_ligo_compact_mergers(debug_records=ping_records)
            st.session_state.setdefault("api_debug", []).extend(ping_records)
            st.rerun()

    if not api_dbg_df.empty:
        st.dataframe(api_dbg_df, width="stretch")
    st.text_area("Verbose Debug Output", value=full_debug_text, height=340)



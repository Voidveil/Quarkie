import os
from datetime import datetime
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from physics_core import solve_star_family
from cooling_sim import simulate_thermal_cooling
from logger_utils import LOG_DIR
from candidate_tester import BASE_CANDIDATES, sync_simbad_coordinates, pull_atnf_fastest_pulsars, pull_ligo_compact_mergers, evaluate_model_against_candidates
from parallel_engine import run_parallel_batch, get_safe_worker_count, GPU_AVAILABLE, GPU_NAME

st.set_page_config(page_title="Quarkie Lab | Exotic Star Simulator", page_icon="⚛️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: #e2e8f0; }
    [data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
    div[data-testid="metric-container"] {
        background-color: #151c2c; border: 1px solid #263147;
        padding: 14px 18px; border-radius: 10px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #151c2c; border-radius: 6px 6px 0px 0px;
        padding: 10px 20px; color: #94a3b8;
    }
    .stTabs [aria-selected="true"] { background-color: #1d4ed8 !important; color: #ffffff !important; }
</style>
""", unsafe_allow_html=True)

if "B_val" not in st.session_state:
    st.session_state.B_val = 60.0
    st.session_state.D_val = 100.0
    st.session_state.ms_val = 100.0
    st.session_state.M_cool = 1.4
if "session_logs" not in st.session_state:
    st.session_state.session_logs = []
if "last_sig" not in st.session_state:
    st.session_state.last_sig = None

def append_log(level, msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.session_logs.append(f"{ts} | {level:<7} | {msg}")

def set_preset(name, b, d, ms, m_target):
    st.session_state.B_val = b
    st.session_state.D_val = d
    st.session_state.ms_val = ms
    st.session_state.M_cool = m_target
    append_log("PRESET", f"Loaded '{name}' -> B={b}, Delta={d}, ms={ms}, M_cool={m_target}")

with st.sidebar:
    st.title("⚛️ Quarkie Control Deck")
    st.caption("Relativistic TOV & Degenerate Matter Lab")

    st.subheader("Quick Physics Presets")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("Classic MIT Bag", use_container_width=True):
            set_preset("Classic MIT Bag", 57.0, 0.0, 95.0, 1.4)
        if st.button("HESS J1731-347", use_container_width=True):
            set_preset("HESS J1731-347", 54.0, 60.0, 90.0, 0.8)
    with col_p2:
        if st.button("CFL Superfluid", use_container_width=True):
            set_preset("CFL Superfluid", 60.0, 110.0, 100.0, 1.4)
        if st.button("2.5 M☉ Titan", use_container_width=True):
            set_preset("2.5 M_sun Titan", 55.0, 155.0, 95.0, 2.2)

    st.divider()
    st.subheader("Equation of State (EoS)")
    B_MeV = st.slider("MIT Bag Constant B (MeV/fm³)", 48.0, 95.0, key="B_val", step=0.5)
    Delta_MeV = st.slider("CFL Pairing Gap Δ (MeV)", 0.0, 180.0, key="D_val", step=2.5)
    ms_MeV = st.slider("Strange Quark Mass mₛ (MeV)", 80.0, 150.0, key="ms_val", step=2.5)

    st.divider()
    st.subheader("Thermal & Surface Options")
    M_cool = st.slider("Cooling Star Mass (M☉)", 0.6, 2.4, key="M_cool", step=0.05)
    has_crust = st.toggle("Include Thin Nuclear Crust (~100 m)", value=False)

df = solve_star_family(B_MeV, Delta_MeV, ms_MeV, num_points=65)
stable = df[df["Stable"]].copy()
unstable = df[~df["Stable"]].copy()

if has_crust:
    stable["Radius_km"] += 0.15
    unstable["Radius_km"] += 0.15

m_max = stable["Mass_Msun"].max()
r_max = stable.loc[stable["Mass_Msun"].idxmax(), "Radius_km"]
causal_ok = df["Causal"].all()
max_cs = df["Sound_Speed_c"].max()

if m_max >= 1.4:
    r_14 = np.interp(1.4, stable["Mass_Msun"], stable["Radius_km"])
    lam_14 = np.interp(1.4, stable["Mass_Msun"], stable["Tidal_Lambda"])
else:
    r_14, lam_14 = np.nan, np.nan

current_sig = (B_MeV, Delta_MeV, ms_MeV, M_cool, has_crust)
if st.session_state.last_sig != current_sig:
    st.session_state.last_sig = current_sig
    lam_txt = f"{lam_14:.1f}" if not np.isnan(lam_14) else "N/A"
    r14_txt = f"{r_14:.2f} km" if not np.isnan(r_14) else "N/A"
    append_log(
        "SOLVE",
        f"B={B_MeV} MeV/fm3, Delta={Delta_MeV} MeV, ms={ms_MeV} MeV, Crust={has_crust} "
        f"=> M_max={m_max:.3f} M_sun (R={r_max:.2f} km), R(1.4)={r14_txt}, Lambda(1.4)={lam_txt}, Causal={causal_ok}"
    )

st.markdown("## 🌌 Quarkie: Exotic Degenerate Star & Stability Workbench")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Max Stable Mass (TOV Limit)", f"{m_max:.2f} M☉", "PASS ≥ 2.08 M☉ Pulsar" if m_max >= 2.08 else ("MARGINAL (2.0-2.08)" if m_max >= 2.0 else "FAIL < 2.0 M☉"), delta_color="normal" if m_max >= 2.0 else "inverse")
k2.metric("Canonical Radius R(1.4 M☉)", f"{r_14:.2f} km" if not np.isnan(r_14) else "Below 1.4 M☉", f"Peak Radius: {r_max:.2f} km")
k3.metric("LIGO Tidal Deformability Λ(1.4)", f"{lam_14:.1f}" if not np.isnan(lam_14) else "N/A", "PASS GW170817 (≤ 580)" if (not np.isnan(lam_14) and lam_14 <= 580) else "EXCEEDS LIGO LIMIT", delta_color="normal" if (not np.isnan(lam_14) and lam_14 <= 580) else "inverse")
k4.metric("Max Sound Speed (cₛ / c)", f"{max_cs:.3f} c", "CAUSAL (cₛ ≤ c)" if causal_ok else "SUPERLUMINAL VIOLATION", delta_color="normal" if causal_ok else "inverse")

st.write("")
tab1, tab2, tab3, tab4, tab5, tab7 = st.tabs([
    "📈 Mass–Radius & Gravitational Waves",
    "🔥 100,000-Year X-Ray Cooling",
    "🏝️ Bayesian Parameter Island",
    "📋 Raw Simulation Data",
    "🔭 Candidate & Live API Lab", "📜 Simulation Logs", "🛠️ Debug Area"
])

with tab1:
    c_left, c_right = st.columns(2)
    with c_left:
        fig_mr = go.Figure()
        fig_mr.add_trace(go.Scatter(x=stable["Radius_km"], y=stable["Mass_Msun"], mode="lines", name="Stable Quark Star", line=dict(color="#10b981", width=4)))
        fig_mr.add_trace(go.Scatter(x=unstable["Radius_km"], y=unstable["Mass_Msun"], mode="lines", name="Unstable (Black Hole Collapse)", line=dict(color="#ef4444", width=2, dash="dash")))
        fig_mr.add_trace(go.Scatter(x=[r_max], y=[m_max], mode="markers", name="TOV Collapse Peak", marker=dict(color="#facc15", size=12, symbol="star")))
        obs_data = [
            ("PSR J0740+6620 (NICER)", 12.39, 2.08, 1.30, 0.07, "#38bdf8"),
            ("PSR J0030+0451 (NICER)", 13.02, 1.44, 1.15, 0.15, "#a78bfa"),
            ("HESS J1731-347 (Candidate)", 10.40, 0.77, 0.86, 0.17, "#f59e0b"),
        ]
        for name, ro, mo, re, me, col in obs_data:
            fig_mr.add_trace(go.Scatter(x=[ro], y=[mo], mode="markers", name=name, error_x=dict(type="data", array=[re], visible=True, color=col), error_y=dict(type="data", array=[me], visible=True, color=col), marker=dict(color=col, size=10)))
        fig_mr.add_hline(y=2.0, line_dash="dot", line_color="#64748b", annotation_text="2.0 M☉ Pulsar Floor")
        fig_mr.update_layout(title="Mass–Radius Stability Curve vs. Telescopes", xaxis_title="Radius R (km)", yaxis_title="Mass M (Solar Masses, M☉)", xaxis=dict(range=[4.5, 15.0], gridcolor="#1e293b"), yaxis=dict(range=[0.0, 2.85], gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=500, legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_mr, use_container_width=True)

    with c_right:
        fig_lam = go.Figure()
        fig_lam.add_trace(go.Scatter(x=stable["Mass_Msun"], y=stable["Tidal_Lambda"], mode="lines", name="Your Quark Star Model", line=dict(color="#3b82f6", width=4)))
        fig_lam.add_trace(go.Scatter(x=[1.4], y=[190], mode="markers", name="LIGO GW170817 (Λ₁.₄ = 190⁺³⁹⁰₋₁₂₀)", error_y=dict(type="data", symmetric=False, array=[390], arrayminus=[120], visible=True, color="#f43f5e"), marker=dict(color="#f43f5e", size=11, symbol="square")))
        fig_lam.add_hline(y=580, line_dash="dash", line_color="#f43f5e", annotation_text="LIGO Max Allowed (Λ = 580)")
        fig_lam.update_layout(title="Gravitational-Wave Tidal Deformability (Λ)", xaxis_title="Mass M (Solar Masses, M☉)", yaxis_title="Tidal Deformability Λ (Log Scale)", xaxis=dict(range=[0.4, 2.6], gridcolor="#1e293b"), yaxis=dict(type="log", range=[0, 4.3], gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=500, legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_lam, use_container_width=True)

with tab2:
    age, T_s, L_x, m_used, r_used = simulate_thermal_cooling(M_cool, B_MeV, Delta_MeV, ms_MeV)
    age_u, T_su, L_xu, _, _ = simulate_thermal_cooling(M_cool, B_MeV, 0.0, ms_MeV)
    st.info(f"Tracking thermal evolution for a **{m_used:.2f} M☉** quark star (**R = {r_used:.2f} km**) from 10 seconds post-supernova out to 100,000 years.")
    c_t1, c_t2 = st.columns(2)
    with c_t1:
        fig_temp = go.Figure()
        fig_temp.add_trace(go.Scatter(x=age, y=T_s, mode="lines", name=f"Your Model (Δ = {Delta_MeV:.0f} MeV)", line=dict(color="#a855f7", width=3.5)))
        fig_temp.add_trace(go.Scatter(x=age_u, y=T_su, mode="lines", name="Unpaired Quark Reference (Δ = 0)", line=dict(color="#64748b", width=2, dash="dash")))
        fig_temp.update_layout(title="Redshifted Surface Temperature T∞ (K)", xaxis=dict(type="log", title="Age (Years)", gridcolor="#1e293b"), yaxis=dict(type="log", title="Surface Temp T∞ (K)", gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=460)
        st.plotly_chart(fig_temp, use_container_width=True)
    with c_t2:
        fig_lum = go.Figure()
        fig_lum.add_trace(go.Scatter(x=age, y=L_x, mode="lines", name=f"Your Model (Δ = {Delta_MeV:.0f} MeV)", line=dict(color="#f97316", width=3.5)))
        fig_lum.add_trace(go.Scatter(x=age_u, y=L_xu, mode="lines", name="Unpaired Quark Reference (Δ = 0)", line=dict(color="#64748b", width=2, dash="dash")))
        fig_lum.update_layout(title="Thermal X-Ray Luminosity L∞ (erg/s)", xaxis=dict(type="log", title="Age (Years)", gridcolor="#1e293b"), yaxis=dict(type="log", title="Photon Luminosity (erg/s)", gridcolor="#1e293b"), template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=460)
        st.plotly_chart(fig_lum, use_container_width=True)

with tab3:
    safe_w, tot_c = get_safe_worker_count(0.75)
    gpu_badge = f"GPU Active ({GPU_NAME})" if GPU_AVAILABLE else "Multi-Core CPU Mode"
    st.markdown(f"Run a parallel 2-stage Monte Carlo scan + high-res retest using **{safe_w} of {tot_c} CPU cores (75% cap)** | `{gpu_badge}`")

    c_b1, c_b2, c_b3 = st.columns(3)
    with c_b1:
        n_iter = st.slider("Stage 1 Broad Universes", 100, 1500, 400, step=50)
    with c_b2:
        n_retest = st.slider("Stage 2 High-Res Retests", 50, 600, 150, step=25)
    with c_b3:
        cpu_pct = st.slider("Max CPU Utilization (%)", 25, 85, 75, step=5) / 100.0

    if st.button("🚀 Run Parallel Island Scan & High-Res Retest", type="primary"):
        append_log("BATCH", f"Started 2-Stage Parallel Scan ({n_iter} broad + {n_retest} retests at {int(cpu_pct*100)}% CPU)")
        rng = np.random.default_rng()
        broad_params = list(zip(rng.uniform(50.0, 95.0, n_iter), rng.uniform(0.0, 180.0, n_iter), rng.uniform(80.0, 145.0, n_iter)))
        prog = st.progress(0, text="Stage 1: Broad Parameter Sweep...")
        scan_df, t1, used_w, _ = run_parallel_batch(broad_params, num_points=35, core_fraction=cpu_pct, progress_callback=lambda d, t: prog.progress(int(60 * d / t), text=f"Stage 1: {d}/{t} universes solved on {used_w} cores..."))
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

        prog.progress(100, text=f"Completed {len(scan_df)} models in {t1+t2:.2f}s using {used_w}/{tot_c} CPU cores!")
        valid_plot = scan_df[scan_df["LogLikelihood"] > -100].copy()
        if not valid_plot.empty:
            viable_cnt = int((valid_plot["Status"] == "Viable Island").sum())
            best_row = valid_plot.sort_values("LogLikelihood", ascending=False).iloc[0]
            append_log("BATCH", f"Finished in {t1+t2:.2f}s ({used_w} cores): {viable_cnt} Viable Island hits | Best: B={best_row['B_MeV']:.1f}, Delta={best_row['Delta_MeV']:.1f}, M_max={best_row['M_max']:.2f} M_sun")
            st.success(f"**Best Island Candidate ({best_row['Stage']}):** B = `{best_row['B_MeV']:.1f} MeV/fm³`, Δ = `{best_row['Delta_MeV']:.1f} MeV`, mₛ = `{best_row['ms_MeV']:.1f} MeV` → **M_max = {best_row['M_max']:.2f} M☉**, **R(1.4) = {best_row['R_14']:.2f} km**, **Λ(1.4) = {best_row['Lambda_14']:.1f}**")
            fig_isl = px.scatter(valid_plot, x="B_MeV", y="Delta_MeV", color="Status", symbol="Stage", size="M_max", hover_data=["ms_MeV", "M_max", "R_14", "Lambda_14", "LogLikelihood"], color_discrete_map={"Viable Island": "#10b981", "Excluded": "#475569"}, title="2-Stage Adaptive Search: Discovered Island of Viable Quark Star Parameters")
            fig_isl.update_layout(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f19", height=520)
            st.plotly_chart(fig_isl, use_container_width=True)

with tab4:
    st.dataframe(df, use_container_width=True)
    st.download_button("⬇️ Download Current Curve CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="quarkie_custom_curve.csv", mime="text/csv")

with tab5:
    st.subheader("🔭 Real Compact-Object Candidate Observatory & Live API Lab")
    st.markdown("Pull live astronomical telemetry from **SIMBAD**, **ATNF Pulsar Catalogue (VizieR)**, and **LIGO/Virgo GWOSC**, and test your current **(B, Δ, mₛ)** star against real candidates.")

    c_api1, c_api2, c_api3 = st.columns(3)
    with c_api1:
        if st.button("📡 Sync SIMBAD Sky Coordinates", use_container_width=True):
            with st.spinner("Querying SIMBAD TAP API..."):
                dbg_list = [] ; st.session_state.cand_catalog = sync_simbad_coordinates(pd.DataFrame(BASE_CANDIDATES), debug_records=dbg_list) ; st.session_state.setdefault("api_debug", []).extend(dbg_list)
                append_log("API", "Synced live J2000 coordinates & classifications from SIMBAD TAP")
    with c_api2:
        if st.button("🌀 Pull Fastest ATNF Pulsars", use_container_width=True):
            with st.spinner("Querying ATNF/VizieR Pulsar Catalogue..."):
                dbg_list = [] ; st.session_state.atnf_df = pull_atnf_fastest_pulsars(limit=20, debug_records=dbg_list) ; st.session_state.setdefault("api_debug", []).extend(dbg_list)
                append_log("API", f"Pulled {len(st.session_state.atnf_df)} fastest millisecond pulsars from ATNF/VizieR")
    with c_api3:
        if st.button("🌊 Pull LIGO GWOSC Mergers", use_container_width=True):
            with st.spinner("Querying LIGO/Virgo GWOSC Event API..."):
                dbg_list = [] ; st.session_state.gw_df = pull_ligo_compact_mergers(debug_records=dbg_list) ; st.session_state.setdefault("api_debug", []).extend(dbg_list)
                append_log("API", f"Pulled {len(st.session_state.gw_df)} low-mass compact merger events from LIGO GWOSC")

    if "cand_catalog" not in st.session_state:
        st.session_state.cand_catalog = pd.DataFrame(BASE_CANDIDATES)

    report_df, total_chi2, m_pk, f_kep = evaluate_model_against_candidates(
        B_MeV, Delta_MeV, ms_MeV, has_crust=has_crust, catalog_df=st.session_state.cand_catalog
    )
    strong_cnt = int(report_df["Verdict"].str.contains("STRONG MATCH").sum())
    spin_pass = f_kep >= 716.4

    m1, m2, m3 = st.columns(3)
    m1.metric("Multi-Candidate χ² Score", f"{total_chi2:.2f}", f"{strong_cnt}/{len(report_df)} Strong Matches (≤1σ)")
    m2.metric("Keplerian Spin Limit (f_K)", f"{f_kep:.0f} Hz", "SURVIVES 716 Hz PSR J1748-2446ad" if spin_pass else "BREAKS AT 716 Hz")
    m3.metric("TOV Mass Ceiling", f"{m_pk:.2f} M☉", "Covers 2.08 M☉ Pulsars" if m_pk >= 2.08 else "Below 2.08 M☉")

    st.dataframe(report_df, use_container_width=True)

    with st.expander("📍 SIMBAD Candidate Coordinates & Observational Metadata"):
        st.dataframe(st.session_state.cand_catalog, use_container_width=True)

    if "atnf_df" in st.session_state and not st.session_state.atnf_df.empty:
        with st.expander("🌀 Live ATNF Millisecond Pulsars (Spin Frequency Benchmark)", expanded=True):
            st.dataframe(st.session_state.atnf_df, use_container_width=True)

    if "gw_df" in st.session_state and not st.session_state.gw_df.empty:
        with st.expander("🌊 Live LIGO/Virgo Compact Merger Events (GWOSC)", expanded=True):
            st.dataframe(st.session_state.gw_df, use_container_width=True)

with tab6:
    st.subheader("Session Diagnostic & Physics Telemetry Log")
    log_text = "\n".join(st.session_state.session_logs)
    c_log1, c_log2, c_log3 = st.columns(3)
    with c_log1:
        st.download_button("⬇️ Download Session Log (.log)", data=log_text.encode("utf-8"), file_name=f"quarkie_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", mime="text/plain", use_container_width=True)
    with c_log2:
        if st.button("💾 Save Log to W:\\Ai Arena\\Quarkie\\logs", use_container_width=True):
            out_file = os.path.join(LOG_DIR, f"quarkie_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(log_text + "\n")
            st.success(f"Saved log to: {out_file}")
    with c_log3:
        if st.button("🗑️ Clear Session Log", use_container_width=True):
            st.session_state.session_logs = []
            st.rerun()
    st.text_area("Live Log Stream", value=log_text, height=380)


with tab7:
    st.subheader("🛠️ System Diagnostics, API Telemetry & Debug Log")
    st.markdown("Inspect live HTTP request latencies, status codes, raw JSON payload previews, ODE solver diagnostics, and export verbose `.debug.log` files.")

    import platform, sys
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Python Runtime", platform.python_version())
    d2.metric("CPU Logical Cores", os.cpu_count() or 1)
    d3.metric("Solver Points / Curve", len(df))
    d4.metric("Surface Density ρ₀", f"{df.iloc[0]['Rho_Central']:.2e} g/cm³" if not df.empty else "N/A")

    # Build verbose debug report
    api_dbg_df = pd.DataFrame(st.session_state.get("api_debug", []))
    debug_lines = [
        f"=== QUARKIE VERBOSE DEBUG DUMP ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===",
        f"OS: {platform.platform()} | Python: {sys.version.split()[0]} | Cores: {os.cpu_count()}",
        f"Active EoS: B={B_MeV} MeV/fm^3, Delta={Delta_MeV} MeV, ms={ms_MeV} MeV, Crust={has_crust}",
        f"TOV Peak: M_max={m_max:.4f} M_sun at R={r_max:.4f} km | Max Sound Speed={max_cs:.4f} c | Causal={causal_ok}",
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
        st.download_button(
            "⬇️ Download Debug Log (.debug.log)",
            data=full_debug_text.encode("utf-8"),
            file_name=f"quarkie_DEBUG_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            mime="text/plain",
            use_container_width=True
        )
    with b_dbg2:
        if st.button("💾 Save Debug Log to logs\\ Folder", use_container_width=True):
            dbg_file = os.path.join(LOG_DIR, f"quarkie_dashboard_DEBUG_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
            with open(dbg_file, "w", encoding="utf-8") as f:
                f.write(full_debug_text + "\n")
            st.success(f"Saved debug log to: {dbg_file}")
    with b_dbg3:
        if st.button("🧪 Run Live API Endpoint Ping Test", use_container_width=True):
            ping_records = []
            sync_simbad_coordinates(pd.DataFrame(BASE_CANDIDATES).head(1), debug_records=ping_records)
            pull_atnf_fastest_pulsars(limit=3, debug_records=ping_records)
            pull_ligo_compact_mergers(debug_records=ping_records)
            st.session_state.setdefault("api_debug", []).extend(ping_records)
            st.rerun()

    if not api_dbg_df.empty:
        st.markdown("#### 🌐 HTTP / TAP API Request Trace")
        st.dataframe(api_dbg_df, use_container_width=True)

    st.markdown("#### 📄 Raw Debug Dump & Stack Trace Buffer")
    st.text_area("Verbose Debug Output", value=full_debug_text, height=340)

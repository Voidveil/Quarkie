import numpy as np
import pandas as pd
import plotly.graph_objects as go

def parse_sexagesimal_ra(ra_str):
    try:
        parts = [float(p) for p in str(ra_str).strip().split(":")]
        hh = parts[0] if len(parts) > 0 else 0.0
        mm = parts[1] if len(parts) > 1 else 0.0
        ss = parts[2] if len(parts) > 2 else 0.0
        return (hh + mm / 60.0 + ss / 3600.0) * 15.0
    except Exception:
        return np.nan

def parse_sexagesimal_dec(dec_str):
    try:
        s = str(dec_str).strip()
        sign = -1.0 if s.startswith("-") else 1.0
        parts = [abs(float(p)) for p in s.replace("+", "").replace("-", "").split(":")]
        dd = parts[0] if len(parts) > 0 else 0.0
        mm = parts[1] if len(parts) > 1 else 0.0
        ss = parts[2] if len(parts) > 2 else 0.0
        return sign * (dd + mm / 60.0 + ss / 3600.0)
    except Exception:
        return np.nan

def build_celestial_skymap(cand_df, atnf_df=None):
    """Builds an interactive Plotly Mollweide celestial projection of candidates & pulsars."""
    fig = go.Figure()

    # Galactic Plane reference track (b = 0 deg across l = 0..360 deg)
    l_rad = np.linspace(0, 2 * np.pi, 360)
    # Approximate J2000 equatorial coordinates of Galactic equator
    ra_gp = np.degrees(np.arctan2(np.cos(l_rad - np.radians(33.0)), np.sin(l_rad - np.radians(33.0)) * np.cos(np.radians(62.87)))) + 282.86
    ra_gp = ((ra_gp + 180.0) % 360.0) - 180.0
    dec_gp = np.degrees(np.arcsin(np.sin(l_rad - np.radians(33.0)) * np.sin(np.radians(62.87))))
    order = np.argsort(ra_gp)
    fig.add_trace(go.Scattergeo(
        lon=ra_gp[order], lat=dec_gp[order], mode="lines",
        name="Galactic Plane (b = 0°)",
        line=dict(color="#475569", width=1.6, dash="dot")
    ))

    # Plot Live ATNF Millisecond Pulsars if available
    if atnf_df is not None and not atnf_df.empty and "RAJ" in atnf_df.columns and "DEJ" in atnf_df.columns:
        ra_p = atnf_df["RAJ"].apply(parse_sexagesimal_ra)
        dec_p = atnf_df["DEJ"].apply(parse_sexagesimal_dec)
        valid_p = atnf_df[ra_p.notna() & dec_p.notna()].copy()
        lon_p = ((ra_p[valid_p.index] + 180.0) % 360.0) - 180.0
        lat_p = dec_p[valid_p.index]
        fig.add_trace(go.Scattergeo(
            lon=lon_p, lat=lat_p, mode="markers",
            name="ATNF Fastest Millisecond Pulsars",
            text=[f"{r['PSRJ']} ({r['Spin_Freq_Hz']:.1f} Hz)" for _, r in valid_p.iterrows()],
            marker=dict(size=9, color="#38bdf8", symbol="circle", opacity=0.82),
            hovertemplate="<b>%{text}</b><br>RA: %{lon:.2f}° | Dec: %{lat:.2f}°<extra></extra>"
        ))

    # Plot 6 Multi-Messenger Quark Star Candidates
    if "RA_deg" in cand_df.columns and cand_df["RA_deg"].notna().any():
        vis = cand_df[cand_df["RA_deg"].notna()].copy()
        lon_c = ((vis["RA_deg"] + 180.0) % 360.0) - 180.0
        lat_c = vis["Dec_deg"]
        fig.add_trace(go.Scattergeo(
            lon=lon_c, lat=lat_c, mode="markers+text",
            name="Quark Star Observational Targets",
            text=[n.split(" (")[0] for n in vis["Name"]],
            textposition="top center",
            textfont=dict(color="#facc15", size=11),
            marker=dict(size=14, color="#f59e0b", symbol="star", line=dict(color="#ffffff", width=1)),
            hovertemplate="<b>%{text}</b><br>RA: %{lon:.3f}° | Dec: %{lat:.3f}°<extra></extra>"
        ))

    fig.update_geos(
        projection_type="mollweide",
        showcoastlines=False, showland=False, showocean=False, showcountries=False,
        bgcolor="#0b0f19",
        lataxis=dict(showgrid=True, gridcolor="#1e293b", dtick=30),
        lonaxis=dict(showgrid=True, gridcolor="#1e293b", dtick=30)
    )
    fig.update_layout(
        title="Multi-Messenger Celestial Sky Map (J2000 Mollweide Projection)",
        template="plotly_dark", paper_bgcolor="#111827", height=540,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=-0.05)
    )
    return fig

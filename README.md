# ⚛️ Quarkie: Relativistic Quark Star & Degenerate Matter Lab

A modular relativistic astrophysics simulation suite for modeling **MIT Bag Model** and **Color-Flavor-Locked (CFL) Superconducting Strange Quark Stars**, testing them against real multi-messenger observations (**NICER**, **XMM-Newton**, **Chandra**, **LIGO/Virgo GW170817**, and **ATNF Millisecond Pulsars**).

## Quick Start
* **Windows GUI Launcher:** Double-click `Launch_Quarkie.bat` to start the dark-mode interactive Streamlit workbench at `http://localhost:8501`.
* **CLI Simulations:**
  * `python quarkie_sim.py` — Integrates coupled TOV + quadrupole tidal deformability equations and plots Mass–Radius & $\Lambda$ curves.
  * `python cooling_sim.py` — Simulates 100,000-year surface temperature and X-ray luminosity evolution.
  * `python bayesian_fitter.py` — Runs a 75%-CPU 2-stage Monte Carlo parameter search & high-res retest for the viable $(B, \Delta, m_s)$ island.
  * `python candidate_tester.py` — Pulls live J2000 coordinates, ATNF spin rates, and LIGO mergers via astronomical mirror APIs and scores candidates.

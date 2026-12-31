# ⚛️ Quarkie: Relativistic Quark Star & Degenerate Matter Lab

**Quarkie** is a modular relativistic astrophysics simulation suite for modeling **MIT Bag Model** and **Color-Flavor-Locked (CFL) Superconducting Strange Quark Stars**. It integrates general-relativistic stellar structure, gravitational-wave tidal perturbations, 100,000-year thermal cooling, parallel Monte Carlo parameter searches, and live multi-messenger astronomical catalog comparisons.

![Mass-Radius and Tidal Deformability Curves](quarkie_results.png)

---

## Key Capabilities

* **Relativistic TOV & Quadrupole Tidal Solver (`physics_core.py`, `quarkie_sim.py`):** Solves the coupled Tolman–Oppenheimer–Volkoff (TOV) and quadrupole metric perturbation equations across central densities with exact bare-surface density discontinuity corrections to compute Mass–Radius stability curves, sound speeds (`cs / c`), Love numbers (`k2`), and dimensionless tidal deformabilities (`Lambda`).
* **100,000-Year Thermal Cooling Simulator (`cooling_sim.py`):** Integrates relativistic thermal balance from 10 seconds post-supernova to 100,000 years, comparing rapid direct-Urca neutrino cooling in unpaired quark matter (`Delta = 0`) against exponential gap suppression in superconducting CFL quark stars (`Delta > 0`).
* **75%-CPU Parallel Adaptive Bayesian Fitter (`parallel_engine.py`, `bayesian_fitter.py`):** Distributes multi-universe `(B, Delta, ms)` sweeps across 75% of logical CPU cores (reserving cores for OS responsiveness) and performs a 2-stage adaptive zoom-in retest to pinpoint the viable parameter island passing NICER and LIGO limits simultaneously.
* **Live Multi-Messenger Candidate Observatory (`candidate_tester.py`):** Pulls live J2000 coordinates, millisecond pulsar spin frequencies, and binary merger events via **CDS Sesame / SIMBAD**, **ATNF / VizieR**, and **LIGO GWOSC** APIs, grading models against **HESS J1731−347**, **PSR J0740+6620**, **PSR J0437−4715**, **PSR J0030+0451**, **GW170817**, and **3C 58**, plus Keplerian mass-shedding spin limits.
* **Dark-Mode Interactive Web Workbench (`dashboard.py`, `Launch_Quarkie.bat`):** A 7-tab Streamlit + Plotly research GUI with real-time parameter sliders, physics presets, thin nuclear crust toggles, live API sync, and timestamped diagnostic log exports.

---

## Repository Structure

* `physics_core.py` — CGS constants, CFL superconducting EoS, coupled TOV + tidal solver
* `quarkie_sim.py` — CLI model sweep & Mass–Radius / Tidal Deformability plotter
* `cooling_sim.py` — 100,000-year surface temperature & X-ray luminosity integrator
* `parallel_engine.py` — Safe multi-core worker pool (75% CPU cap) & likelihood scoring
* `bayesian_fitter.py` — 2-stage Monte Carlo global sweep + high-resolution island retest
* `candidate_tester.py` — Live astronomical API client & multi-candidate chi-squared scorecard
* `dashboard.py` — 7-tab dark-mode Streamlit + Plotly interactive web application
* `logger_utils.py` — Timestamped session & verbose debug file logger (writes to `logs/`)
* `Launch_Quarkie.bat` — One-click Windows launcher for the local web dashboard
* `requirements.txt` — Pinned Python dependencies
* `LICENSE` — MIT License
* `.gitignore` — Excludes `.venv`, `__pycache__`, and runtime logs

---

## Installation

1. Clone the repository and open the folder:
   * `git clone https://github.com`
   * `cd Quarkie`
2. Create and activate the virtual environment:
   * `python -m venv .venv`
   * `.\.venv\Scripts\Activate.ps1`
3. Install dependencies:
   * `pip install -r requirements.txt`

---

## Usage

### 1. Interactive Web Dashboard (Recommended)
Double-click **`Launch_Quarkie.bat`** on Windows, or run manually from your activated virtual environment:

* `streamlit run dashboard.py --server.port 8501 --theme.base="dark"`

Open `http://localhost:8501` in your browser to access all 7 tabs:
1. **Mass–Radius & Gravitational Waves:** Adjust MIT Bag Constant `B` (48–95 MeV/fm³), CFL Pairing Gap `Delta` (0–180 MeV), Strange Quark Mass `ms` (80–150 MeV), and an optional ~150 m normal-matter nuclear crust against NICER and LIGO error bars.
2. **100,000-Year X-Ray Cooling:** Track redshifted surface temperature and photon luminosity for any target stellar mass.
3. **Bayesian Parameter Island:** Run parallel 2-stage Monte Carlo scans directly in the browser with configurable CPU utilization.
4. **Raw Simulation Data:** Inspect central density profiles, compactness `C`, sound speed `cs / c`, and export curves to `.csv`.
5. **Candidate & Live API Lab:** Sync live sky coordinates, ATNF spin rates, and LIGO mergers and evaluate multi-candidate chi-squared residuals and Keplerian spin limits.
6. **Simulation Logs:** View live telemetry and download `.log` files.
7. **Debug Area:** Inspect HTTP latencies, raw API payload previews, and export verbose `.debug.log` dumps.

### 2. Command-Line Simulations

* **Baseline TOV & Tidal Sweep** (exports `quarkie_data.csv` and `quarkie_results.png`):
  * `python quarkie_sim.py`
* **100,000-Year Thermal Cooling Comparison** (exports `quarkie_cooling.png`):
  * `python cooling_sim.py`
* **2-Stage Parallel Bayesian Island Search** (exports `quarkie_bayesian_samples.csv` and `quarkie_bayesian_island.png`):
  * `python bayesian_fitter.py`
* **Live Astronomical API Pull & Candidate Scorecard** (exports `candidates_catalog.csv`, `live_atnf_pulsars.csv`, `live_ligo_mergers.csv`, and `candidate_test_report.csv`):
  * `python candidate_tester.py`

---

## Physics Equations & Observational Constraints

* **Equation of State (CFL Strange Quark Matter):**
  `P(eps) = (1/3) * (eps - 4B) + a_pair * sqrt(eps - 4B)`, where `a_pair = (Delta^2 - ms^2 / 4) / (pi * (hbar * c)^(3/2))`
* **Observational Benchmarks:**
  * **HESS J1731−347:** `M = 0.77 (+0.20 / -0.17) M_sun`, `R = 10.40 (+0.86 / -0.78) km`
  * **PSR J0740+6620 (NICER):** `M = 2.08 +/- 0.07 M_sun`, `R = 12.39 (+1.30 / -0.98) km`
  * **PSR J0437−4715 (NICER):** `M = 1.418 +/- 0.037 M_sun`, `R = 11.36 (+0.95 / -0.63) km`
  * **PSR J0030+0451 (NICER):** `M = 1.44 (+0.15 / -0.14) M_sun`, `R = 13.02 (+1.24 / -1.06) km`
  * **LIGO GW170817:** `Lambda(1.4) = 190 (+390 / -120)` (`Lambda(1.4) <= 580` upper limit)
  * **Keplerian Spin Benchmark (ATNF):** `f_K >= 716.4 Hz` (**PSR J1748−2446ad**)

---

## Diagnostic Logs

Every CLI and GUI execution automatically writes timestamped logs to `logs/`:
* `quarkie_<module>_YYYYMMDD_HHMMSS.log` — Standard physics verdicts, fit scores, and file exports.
* `quarkie_<module>_DEBUG_YYYYMMDD_HHMMSS.log` — Verbose function tracebacks, HTTP status codes, and API response latencies.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

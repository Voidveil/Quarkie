# ⚛️ Quarkie: Relativistic Quark Star & Degenerate Matter Lab

**Quarkie** is a modular relativistic astrophysics simulation suite for modeling **MIT Bag Model**, **Color-Flavor-Locked (CFL) Superconducting**, and **Two-Fluid Dark-Matter Admixed Strange Quark Stars**. It integrates general-relativistic stellar structure, gravitational-wave inspiral waveforms, 100,000-year thermal cooling, magnetar dipole spin-down, parallel Monte Carlo parameter searches, and live multi-messenger astronomical catalog comparisons.

![Mass-Radius and Tidal Deformability Curves](quarkie_results.png)

![Inverse Chi-Squared Optimizer Convergence](quarkie_optimizer_convergence.png)

---

## Key Capabilities

* **Relativistic TOV & Quadrupole Tidal Solver (`physics_core.py`, `quarkie_sim.py`):** Solves the coupled Tolman–Oppenheimer–Volkoff (TOV) and quadrupole metric perturbation equations across central densities with exact bare-surface density discontinuity corrections to compute Mass–Radius stability curves, sound speeds (`cs / c`), Love numbers (`k2`), and dimensionless tidal deformabilities (`Lambda`).
* **Two-Fluid Dark-Matter Admixed Quark Stars (`two_fluid_dm.py`):** Couples the CFL strange quark fluid with an ultra-dense fermionic dark-matter core (`m_chi` in GeV, mass fraction `1%–15%`) to model ultra-compact dark-core stars.
* **Gravitational-Wave Inspiral & Tidal Phase Simulator (`gw_waveform.py`):** Simulates Post-Newtonian binary merger chirp strain `h+(t)` and 5PN tidal phase acceleration compared against a standard hadronic neutron star (`Lambda = 750`).
* **100,000-Year Thermal Cooling & Magnetar Spin-Down (`cooling_sim.py`, `magnetar_spindown.py`):** Models exponential CFL gap neutrino suppression over `10^5` years alongside magnetic dipole (`n = 3`) and gravitational-wave quadrupole (`n = 5`) rotational braking up to `10^6` years.
* **Memory-Safe Parallel Bayesian Fitter & Inverse Chi-Squared Optimizer (`worker_tasks.py`, `parallel_engine.py`, `bayesian_fitter.py`, `inverse_optimizer.py`):** Runs multi-threaded evolutionary and 2-stage Monte Carlo parameter searches across 6 multi-messenger targets simultaneously.
* **Live Multi-Messenger Observatory & LaTeX/PDF Exporter (`candidate_tester.py`, `report_exporter.py`):** Syncs live J2000 coordinates, ATNF millisecond pulsar spin frequencies, and LIGO GWOSC mergers, exporting compilable `.tex` manuscripts and publication `.pdf` summaries.
* **10-Tab Dark-Mode Interactive Workbench (`dashboard.py`, `Launch_Quarkie.bat`):** Includes a Hartle–Thorne rotating 3D interior cutaway, clickable candidate/pulsar/merger dossiers, and live diagnostic logs.

---

## Installation & Quick Start

1. Clone and activate the virtual environment:
   * `git clone https://github.com`
   * `cd Quarkie`
   * `python -m venv .venv`
   * `.\.venv\Scripts\Activate.ps1`
   * `pip install -r requirements.txt`
2. Launch the 10-tab web workbench:
   * Double-click **`Launch_Quarkie.bat`** or run `streamlit run dashboard.py --server.port 8501 --theme.base="dark"`

---

## Support the Project

If you find **Quarkie** useful for your research, teaching, or exploration of relativistic astrophysics, please consider supporting continued development:

[![Support on Ko-fi](https://img.shields.io/badge/Support%20on-Ko--fi-ff5e5b?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/keegan666)

* **Ko-fi:** [https://ko-fi.com/keegan666](https://ko-fi.com/keegan666) — Every contribution helps keep Quarkie open-source, lab-ready, and actively maintained.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

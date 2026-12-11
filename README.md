# bio-bandage-reproducibility — release v2.2.0

Finite-element solver, simulation data and analysis scripts for the manuscript
*"Coupled Cooling, Diclofenac Transport and Compression–Contact Modelling for the In Silico Design of a
Multilayer Cryo-Compression Bandage"*.

## What this release contains

| Folder | Content |
|---|---|
| `src/bandage_fem.py` | 1D linear finite-element solver: Pennes bioheat, enthalpy-form apparent-heat-capacity phase change (raised-cosine kernel), pressure-dependent contact resistance, layer-specific Arrhenius diclofenac diffusion, partitioning, contact-limited transfer. Backward Euler + Newton, tridiagonal solves (Numba). |
| `src/study.py` | Penalties, objective `J`, burden `B`, `R_B`, `S_T`, `S_C`, `ΔT_peak`, `S_rank`, scenarios A1–A4. |
| `src/verify.py` | Analytical steady-state check, quasi-steady flux check, mass balance, mesh and time-step refinement. |
| `src/doe.py` | Full-factorial DOE: **all 3 × 1296 = 3888 runs** (Ice, PCM-A, PCM-B). |
| `src/optimize_designs.py` | Multistart bounded Powell optimisation with the skin lower-bound constraint (exterior penalty, a-posteriori feasibility column `violation`), margin ε, and the vasoconstriction-robust option `--robust`. |
| `src/analysis.py`, `weights.py` | ε-margin sizing, lexicographic selection over all distinct optima, vasoconstriction-robust design D_R, scenarios, ablation, robustness, sensitivity, Pareto extraction, weight checks. |
| `src/supplementary_analyses.py` | Thermal/reservoir exchange of D2 and D_R with one-day permeation and residual inventories, consecutive-day carry-over check, perfusion-scaled clearance under vasoconstriction, permeation-target re-selection, re-optimisation under alternative concentration windows, melting-interval and contact-resistance sensitivity. |
| `src/figures.py`, `fig_permeation.py`, `graphical_abstract.py`, `make_tables.py` | Every figure and every LaTeX table of the manuscript, written directly from the result files. |
| `results/` | All outputs: `doe_runs.csv` (3888 runs), `doe_feasible_pareto.csv` (Pareto flags), `optimization_runs*.csv` (every start, start point, evaluations), verification, scenario, ablation, robustness, sensitivity and weight files. |

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py
```

## Changes in v2.2.0

- New script `src/supplementary_analyses.py` (added to `run_all.py`) writing
  `decomposition_thermal_reservoir.csv`, `consecutive_day.csv`, `cold_permeation_share.csv`,
  `clearance_vasoconstriction.csv`, `target_reselection.csv`, `window_sensitivity.csv`,
  `media_contact_sensitivity.csv` and `contact_threshold.json`.
- Solver options (defaults reproduce v2.1.0 exactly): `Params.clr_perfusion_scaling` scales the
  barrier-base clearance coefficient with the local perfusion factor; `Params.C_barrier_init` starts a
  run from a carried-over skin-barrier concentration profile.
- The drug endpoint is labelled "cumulative skin-barrier permeation" in figures and tables.

## Changes in v2.1.0

- Thickness normaliser of the objective corrected to the sum of the six layer upper bounds,
  `L_TOT_MAX = 16.3 mm` (1.0 + 8.0 + 3.0 + 3.0 + 0.30 + 1.0 mm); all results regenerated.
- The lexicographic selection now uses all distinct multistart optima (previously the first five).
- New vasoconstriction-robust design D_R (`results/robust_design.csv`, `optimization_runs_robust.csv`).
- A-posteriori constraint-violation check of every optimum; sensitivity table adds max |ΔS_rank|
  and flags perturbations that leave the admissible design box.
- At each session start the cooling pack (cooling layer and outer shell) is reset to its initial temperature;
  this is now stated explicitly.

## Scope

Every number in the manuscript is produced by the code in `src/`. All results are in silico model
predictions; no clinical, animal, ex vivo or bench-top data are involved.

# A nonthermal frequency scale for gravitational-wave reflection by Kerr black holes

Manuscript source, code and data for the Letter

> Jahed Abedi, *A Nonthermal Frequency Scale for Gravitational-Wave Reflection by Kerr Black Holes*, [arXiv:2612.16762](https://arxiv.org/abs/2612.16762) [gr-qc] (2026).

## Citation

If you use this code or data, please cite:

```bibtex
@article{Abedi:2026alj,
    author = "Abedi, Jahed",
    title = "{A Nonthermal Frequency Scale for Gravitational-Wave Reflection by Kerr Black Holes}",
    eprint = "2612.16762",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "12",
    year = "2026"
}
```

## Contents

| Path | What it is |
|---|---|
| `kerr_greybody_prl.tex`, `.bib`, `.bbl`, `.pdf` | The Letter |
| `fig1.pdf`, `reflection_scales.pdf`, `fig_mode_ratios.pdf` | Its three figures (vector) |
| `supplemental/` | Supplemental Material: proof of the physical matching estimate at fixed spin, with the published large-frequency angular expansion as input |
| `calculations/` | Solvers, drivers, checks and plotting scripts |
| `calculations/data/` | Computed fluxes and the tables the figures are drawn from |
| `calculations/local_checks/` | Lean, SymPy and ball-arithmetic checks, with saved output |
| `calculations/independent_checks/` | A second, separately written set of checks and a second radial solver, with saved output |

## Build the Letter

```
latexmk -pdf kerr_greybody_prl.tex
```

REVTeX 4.2, BibTeX and a standard TeX Live distribution.

## Quick checks

Run from the repository root. No file of the Letter needs to be edited.

```
python calculations/compare.py
python calculations/verify.py
python calculations/static_rule_check.py
python calculations/letter_fig_mechanism.py
python calculations/figure.py
python calculations/plot_fig_mode_ratios.py
```

* `compare.py` reads the raw, unscaled log fluxes and reports both fit windows, the held-out flux, the analytic normalization and the triplet result (Table I and the numbers quoted with it).
* `verify.py` solves the small linear systems again at 70 decimal digits with mpmath, evaluates the complex tortoise logarithms, checks two symbolic identities with SymPy, and reduces the high-frequency contour data.
* `static_rule_check.py` (needs mpmath) evaluates the static rule of Basha, Itzhaki and Liram (arXiv:1808.02036), energy rate 1/T_H - 1/T_-, with the two Kerr horizons. It is 8 pi M at every spin and equals four times the depth of r = 0, which the script also obtains by integrating dr_*/dr below both horizons. It then compares that rate, the geometric rate 4 M D(j) and the Hawking rate with the archived real-axis fluxes. Saved output: `calculations/static_rule_check.txt`. The numbers 25.13, 26.10, 26.84, 12.566 and 3.8%-6.8% in the Letter come from it.
* The last three scripts redraw Figs. 1, 2 and 3 from the included data. Figure 1 uses the analytic barrier curves, the exterior Kerr tortoise coordinate (up to a real additive constant) and the archived window fluxes. The mode-ratio script also writes a PNG.

## Reproducing the seven real-axis fluxes at j = 0.998

```
python calculations/rapid_spin.py
python calculations/contour_check.py
```

Both drivers write into `calculations/data`. To keep the archived numbers, run them in a disposable copy.

* The real-axis program uses M = 1 internally and x = 2 M omega as input. The contour solver uses 2M = 1, with the same dimensionless frequency x.
* Real-axis runs: Python 3.13.0 and mpmath 1.4.1, with 154-606 working digits in the baseline and 186-638 in the refined calculation.
* Contour run: Python 3.12.2, NumPy 1.26.4 and SciPy 1.12.0. Its two settings (eta, outer tortoise coordinate) are (7.5, 55) and (10, 70).
* Figures: Matplotlib 3.9.2 (decay-scale figure) and 3.11.2 (six-panel figure).
* Independent algebra and data checks: SymPy 1.13.2 and mpmath 1.3.0.

## Data

* `rapid_spin.csv`: ln(reflected energy fraction), numerical settings, the absolute change under refinement, the absolute difference from the horizon-flux evaluation, and the angular eigenvalue cross-check.
* `rapid_spin_contour.csv`: both displaced contours compared with the same real-axis nodes. The contours use the optical depth for numerical conditioning; the real-axis calculation does not.
* `mp_benchmark.csv`: earlier arbitrary-precision physical fluxes. The other archived CSV files come from the same earlier project. Files named `kerr_far_tail*` contain scaled logarithms; `new_real*` contain unscaled logarithms for the j = 0.8 multipoles. `compare_modes.py` regenerates `mode_ratios.csv` from these outputs.
* `verify.py` treats the seven new measurements separately from the archived complex-window data reaching x = 1000.

The fitted rates are deterministic finite-window estimates. Their dependence on the triplet tests unresolved higher-order terms. Agreement of numerical integrations and local symbolic checks does not control the global matching error; that is the subject of the Supplemental Material.

## Earlier integration drivers

```
python calculations/run_mp_benchmark.py 4
python calculations/run_kerr_far_tail.py
python calculations/run_kerr_window_check.py
python calculations/run_modes.py real
python calculations/run_modes.py real_refined
python calculations/run_modes.py contour
python calculations/run_modes.py window
python calculations/compare_modes.py
```

The benchmark driver places its intermediate results in `calculations/out`. The two broad-grid drivers also need pandas.

## Proof software

`calculations/local_checks/` holds the Lean sources for the temperature ordering, the local algebra, and the Letter's rate elimination and damped-amplitude identities. The saved transcripts list each theorem's axioms. To replay, point `KERR_LEAN_BIN` at Lean 4.24.0 and `KERR_MATHLIB_LAKE` at the built `.lake` directory for mathlib v4.24.0:

```
python calculations/local_checks/check_lean.py
```

`weber.py` is the SymPy fixed-spin local expansion and formal first-correction calculation. `whittaker_ball.py` checks the local (2,2) Whittaker continuation with python-flint 0.8.0 / FLINT 3.3.1. Their saved output accompanies the scripts. The physical first-correction error is open. The propagation of the three boundary-normalized waves to the local basis is proved in the Supplemental Material (Secs. 2-4), giving R_22 / R_22^(0) = 1 + O_j((M omega)^(-1/3)).

## Independent checks

`calculations/independent_checks/` was written separately from the main calculation:

* `Matching.lean` (Lean 4/mathlib): Wronskian stability bound, 11 theorems, standard axioms. A later version that also checks the chord and transfer inequalities (14 theorems) is not included, and the Letter does not credit Lean for those inequalities.
* `whittaker_ball.py`: FLINT ball arithmetic for the local coefficients alpha and beta.
* `radial_algebra.py`: SymPy path-derivative and local-operator identities.
* `check_estimates.jl`, `radial_solver.py`, `physical_test.py`: double-precision radial solver using the pybhpt angular operator; individual-wave and phase tests at j = 0.7, 0.9, 0.998.
* `horizon_test.py`: tests the full complex horizon Cauchy vector with the horizon scalar fixed by the Frobenius series.
* `fluxes.csv`: that solver's j = 0.998 fluxes up to x = 1000. `results/` holds the saved outputs (pybhpt 1.0.0; rerun with pybhpt 1.1.1).

Run the Python checks with `PYTHONPATH` set to that folder.

## AI use disclosure

The original idea of this work belongs solely to the author. Two AI tools, the large language models GPT-6 Astra (OpenAI) and Claude Fable 5.2 (Anthropic), assisted with the literature review, the derivations, the writing and running of the code in this repository, the numerical checks, the plotting scripts for the figures, and the drafting and editing of the text. The author directed each step and verified the output. The calculations were derived with the two tools independently of each other, cross-checked against the numerical calculations, which use separately implemented solvers, and checked by the author. The author takes full responsibility for the content.

## License

See `LICENSE`.

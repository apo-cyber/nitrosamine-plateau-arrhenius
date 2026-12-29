#!/usr/bin/env bash
# Reproduce every table, figure and quoted number of the paper. The closed forms take seconds; coverage.py, misspec.py,
# slow_plateau.py (4000 replicates per cell) and closed_form_nitrite.py take most of the time.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
$PY gonogo_c_break.py      > gonogo_c_break.output.txt      # §2.2 (one-rate pseudo-truth), §3.3 (truncated grids, calendar-grid breakdowns), delta method vs Monte Carlo
$PY closed_form.py         > closed_form.output.txt         # §3.1–3.2: Stage 1 constants (Table 2), closed forms vs exact Fisher, Table 1 (temperature)
$PY closed_form_rh.py      > closed_form_rh.output.txt      # §3.2: humidity axis, Table 3 (five designs), Table 1 (humidity columns)
$PY theorem_T2.py          > theorem_T2.output.txt          # Proposition 1(i), (iii): chain rule, proportional Stage 1 information, efficiency of the separate regressions
$PY stacked_gls.py         > stacked_gls.output.txt         # Proposition 1(ii): minimum-distance second stage vs full model on every grid
$PY coverage.py            > coverage.output.txt            # §3.4, Table 4: coverage, size and power (4000 replicates); time-to-plateau sweep
$PY weights_noise_model.py > weights_noise_model.output.txt # supporting check: coverage under relative, mixed and absolute error
$PY n0_error.py           > n0_error.output.txt           # §3.1: elasticity of the bound to an error in N0 (minimum-distance second stage, no random numbers)
$PY misspec.py            > misspec.output.txt            # §3.4, Table S1: coverage when the data depart from the fitted model
$PY slow_plateau.py       > slow_plateau.output.txt       # §3.4, Table S2: plateau reached late; bound on the 36-month level vs bound on the plateau
$PY closed_form_nitrite.py > closed_form_nitrite.output.txt # §3.5: nitrite followed as well; Stage 1 constants and SE(ΔEa), closed form vs Monte Carlo (400 replicates)
$PY closed_form_n0.py      > closed_form_n0.output.txt      # §4.1–4.2: unknown initial nitrite, closed forms (b)(c), curvature bias and its closed form
$PY lemma_T1.py            > lemma_T1.output.txt            # §4.2: Lemma 1, Theorem 1 (random systems and designs), counterexamples, humidity plane
$PY golob_apply.py         > golob_apply.output.txt         # §5: Golob et al. (2023), afatinib tablets
$PY moser_apply.py         > moser_apply.output.txt         # §5: Moser et al. (2023), Table 4; Stage 1, Stage 2, design counterfactuals
$PY carloni_apply.py     > carloni_apply.output.txt     # §5: Carloni et al. (2023), SI Tables 9–12; nitrosamine only, with nitrite (α = 1, α estimated)
$PY shakleya_apply.py     > shakleya_apply.output.txt     # §1, §5, §6: Shakleya et al. (2023), SI Figs. 4S and 8S; control plateaus at two conditions, inhibitor formulations
$PY moser_bootstrap.py     > moser_bootstrap.output.txt     # §5: parametric, double and iterated bootstrap of the Moser analysis
$PY moser_sensitivity.py  > moser_sensitivity.output.txt  # §5, Table S3: the Moser analysis with the error fixed and the 40 °C plateau from the 4-week values
$PY supplement_tables.py  > /dev/null                     # Tables S1–S3 of the Supplementary Material -> supplement_tables.md
$PY figures.py             > figures.output.txt             # Figure 1 and Figure S1 (PNG, PDF and 1200 dpi TIFF; directory: $PAPERD_FIG_DIR or figures/)
echo "done: *.output.txt, supplement_tables.md and the figures"

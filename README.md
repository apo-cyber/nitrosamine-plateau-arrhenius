# Nitrosamine plateaus from accelerated stability data — code

Code for the paper *Nitrosamine plateaus from accelerated stability data: identifiability, a one-sided bound at storage and
the conditions for a conservative extrapolation* (Y. Arai). Twenty-one Python scripts (NumPy + SciPy;
Matplotlib for the figures) produce every table, figure and quoted number of the paper. Sections 2–4 use no measured data:
they run on the competing-consumption model, in which nitrite is consumed by nitrosation ($k_1$) and by competing losses
($k_2$), both first order with Arrhenius and humidity dependence, so that the plateau fraction $\phi = k_1/(k_1+k_2)$ follows
an Arrhenius law on the logit scale. Section 5 re-analyses three published series, transcribed in `moser_apply.py`, `golob_apply.py` and `carloni_apply.py`, and describes a fourth, transcribed in `shakleya_apply.py`.

| Script | Paper | What it does |
|---|---|---|
| `gonogo_c_break.py` | §2.2, §3.3 | The generating model with temperature only (rates, truth, isoconversion and calendar grids, exact Fisher information); the one-rate pseudo-truth of the working assumption; one-at-a-time variation of the defaults; grids truncated before the plateau; delta method vs Monte Carlo, including the calendar-grid breakdowns and the remedy of an early point |
| `closed_form.py` | §3.1–3.2, Tables 1 and 2 | Stage 1 design constants $c_L$, $c_\kappa$ (Table 2); closed-form standard errors of $\Delta E_a$ and $\ln Q$ against the exact Fisher information; equal-weight approximations (§3.2); the borrowing factor (Table 1, temperature) |
| `closed_form_rh.py` | §3.2–3.3, Tables 1 and 3 | The same with a humidity axis: five designs × five $(\Delta E_a, \Delta B)$ and the four-temperature design at a single humidity, in which $\Delta E_a$ is identified and $\Delta B$ is not (Table 3), the borrowing factor with humidity (Table 1), Monte Carlo check |
| `theorem_T2.py` | Proposition 1(i), (iii) | Chain-rule identity for the full-model information, proportionality of the per-condition information on the isoconversion grid, efficiency of the separate regressions |
| `stacked_gls.py` | Proposition 1(ii) | Separate regressions, stacked GLS and the minimum-distance second stage against the full model, on isoconversion and calendar grids, at $\Delta E_a$ up to 100 kJ/mol |
| `coverage.py` | §3.4, Table 4 | Coverage, width, size and power of the two-stage estimator (4000 replicates per cell) on five designs and six $(\Delta E_a, \Delta B)$; the sweep of the time to plateau at 25 °C |
| `weights_noise_model.py` | §3.4 (supporting) | Coverage when the measurement error is relative, mixed or absolute (uses `coverage.run`) |
| `n0_error.py` | §3.1 (error in $N_0$) | Elasticity of the 36-month estimate and of the one-sided bound to the $N_0$ used, with the minimum-distance second stage on the designs and truths of Table 4 (uses `coverage.fit_l2`; noise-free, no random numbers), and the widening of $\mathrm{SE}(\ln\hat Q)$ by an independent error in $\ln N_0$ |
| `misspec.py` | §3.4, Table S1 | Coverage of the bound (uses `coverage.run`) when the data are generated with another error shape, an error that differs between conditions, a slow decline of the nitrosamine, or two loss or two formation pathways, the fitted model unchanged |
| `slow_plateau.py` | §3.1, §3.4, Table S2 | The time to the plateau at 25 °C from 12 to 120 months: the bound on the 36-month level, its second-order version, the bound on the plateau and a rule choosing between them from the data |
| `closed_form_nitrite.py` | §3.3, §3.5, Table 5 | The nitrite followed as well as the nitrosamine: Stage 1 constants and $\mathrm{SE}(\widehat{\Delta E_a})$ with the available fraction $\alpha$ taken as one or estimated, closed form against Monte Carlo (400 replicates per cell) on isoconversion, truncated and calendar grids |
| `closed_form_n0.py` | §4.1–4.2 | Unknown initial nitrite: estimability of $\Delta E_a$ and $\ln Q$ (pseudo-inverse of the singular information), closed forms (labelled (b) and (c) in the output), the curvature bias of the linear extrapolation and its second-order closed form |
| `lemma_T1.py` | §4.2, Lemma 1, Theorem 1 | Concavity of $\ln\phi$ in random systems with one formation and one to five loss pathways; counterexample with two formation pathways; Theorem 1 on random concave functions, designs and weights; the plane in $(x, h)$ and its second-order sign criterion |
| `golob_apply.py` | §5 | Golob et al. (2023), afatinib tablets at 40 °C / 75 % RH and room temperature: one-sided and two-sided readings of $\Delta E_a$, and their sensitivity to the nitrite taken as $N_0$ |
| `moser_apply.py` | §5 | Moser et al. (2023), Table 4: Stage 1 at 30 and 40 °C, the joint second stage, model-free lower bound, design counterfactuals, and the sensitivity to the calculated nitrite $N_0$ (halved and doubled) |
| `carloni_apply.py` | §5 | Carloni et al. (2023), SI Tables 9–12 (metformin hydrochloride–microcrystalline cellulose blends at 30–60 °C and 11–50 % RH): Stage 1 per condition, and the joint six-parameter fit from the nitrosamine alone, with the nitrite (α = 1) and with α estimated, under four error models |
| `shakleya_apply.py` | §1, §5, §6 | Shakleya et al. (2023), SI Figures 4S and 8S (bumetanide tablets with nitrite added, 25 °C / 60 % RH and 40 °C / 75 % RH, 0–6 months): basis of the ppm, the control's plateaus at the two conditions and their ratio over four choices of plateau points, the nitrite they account for, and the formulations with an inhibitor relative to the control |
| `moser_bootstrap.py` | §5 | Parametric, double and iterated bootstrap of the whole Moser analysis; calibrated bound on the plateau at 25 °C / 60 % RH |
| `moser_sensitivity.py` | §5, Table S3 | The Moser analysis and its calibrated bound with the relative error fixed at 0.10 or 0.20 and with the 40 °C plateaus from the 4-week values (uses `moser_bootstrap.main`) |
| `supplement_tables.py` | Tables S1–S3 | Assembles Tables S1–S3 of the Supplementary Material from the outputs above into `supplement_tables.md` |
| `figures.py` | Figure 1, Figure S1 | Figure 1 (borrowing factor vs $\Delta E_a$), Figure S1 of the Supplementary Material (in-pack humidity paths and the level formed along each) |

## Run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_all.sh        # about 20 min on a laptop; rewrites *.output.txt and the figures (PNG and PDF)
```

The `*.output.txt` files beside the scripts are the runs used for the paper; the random seeds are fixed in the scripts, and
re-running reproduces them (Python 3.12.8, NumPy 2.4.4, SciPy 1.17.1, Matplotlib 3.10.9) except for the elapsed times
printed by `gonogo_c_break.py`, `misspec.py`, `slow_plateau.py` and `moser_sensitivity.py`. Set `PAPERD_FIG_DIR` to write the
figures elsewhere (default `figures/`). Script docstrings and most printed headers are in Japanese, the working language of
the project; the table above gives the correspondence with the paper. "paper-D" in the comments is
this paper; "paper-C" is the companion study at github.com/apo-cyber/humidity-arrhenius-shelf-life-bounds. "Proposition 2" in the
comments of `coverage.py`, `moser_apply.py` and `moser_bootstrap.py` is the second-order bound of an earlier draft; the paper has
one proposition and gives the second-order bound in S2 of the Supplementary Material. The simulated failures of Stage 1 are excluded
from the coverages; their number is printed as `fail` in the outputs.

## Data

- `moser_apply.py` holds the ten values of Table 4 of Moser, Ashworth, Harris, Hillier, Nanda & Scrivens (2023)
  *J. Pharm. Sci.* 112(5):1255–1267, https://doi.org/10.1016/j.xphs.2023.01.027 (10 % 4-phenylpiperidine hydrochloride,
  wet granulation, % conversion of the nitrite at 4 and 13 weeks); the same values are tabulated in Table 2 of
  Ashworth (2026) *J. Pharm. Sci.* 115(2):104067, https://doi.org/10.1016/j.xphs.2025.104067.
- `golob_apply.py` holds the dimethylnitrosamine levels read from Figure 3 of Golob, Peterlin, Grahek & Roškar (2023)
  *J. Pharm. Sci.* 112(5):1277–1286, https://doi.org/10.1016/j.xphs.2023.03.007 (open access, CC BY), with the nitrite of Figure 3 and the tablet-to-tablet variation
  reported in the text. The nitrite was measured six months after the end of the study, in tablets kept at room temperature,
  not at manufacture; it is used as the common denominator of the plateau fractions, and the script checks that halving or
  doubling it leaves the reading of $\Delta E_a$ unchanged.
- `carloni_apply.py` holds the values of Tables 9–12 of the supplementary material of Carloni, Lochner, Sterckx &
  Van Daele (2023) *J. Pharm. Sci.* 112(5):1324–1332, https://doi.org/10.1016/j.xphs.2023.02.014 (NDMA as % conversion of the
  nitrite in the blends, with the authors' QL/DL flags; nitrite in neat microcrystalline cellulose). The nitrite was measured in
  the excipient alone, not in the blend.
- `shakleya_apply.py` holds the values embedded in the charts of Figures 4S and 8S of the supplementary material of Shakleya,
  Asmelash, Alayoubi et al. (2023) *J. Pharm. Sci.* 112(12):3075–3087, https://doi.org/10.1016/j.xphs.2023.06.013
  (N-nitrosobumetanide in ppm of the drug substance, read from the Word charts and rounded to 0.1). The nitrite at release (16 µg/g)
  and its limit of detection (10 µg/g) are from the text. With two conditions the series does not identify $\Delta E_a$, and no fit is made.

The articles themselves are not redistributed.

## Licence and citation

MIT licence (see `LICENSE`). Please cite the paper and the Zenodo archive of this repository (`CITATION.cff`).

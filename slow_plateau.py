"""A product that has not reached its plateau at 25 °C by 36 months.

Three one-sided 95 % upper bounds on the 36-month level at 25 °C / 60 % RH, from the same replicates (coverage.run, minimum-distance
second stage, residual scale estimated, N0 known):
  Q bound        ln Q̂ + t SE(ln Q̂), the bound of Section 3 (first order; "2nd order" is the second-order bound UB2 of coverage.py);
  plateau bound  ln φ̂25 + t SE(ln φ̂25), a bound on the plateau, which the 36-month level cannot exceed whatever the rate at 25 °C;
  rule           the Q bound if the one-sided 95 % lower bound on u = 36 κ25 (from ln κ̂25 and its first-order SE) is at least
                 u_rule, otherwise the plateau bound; u_rule = 4.5 (95 % of the plateau by 24 months) and 3.0 (by 36 months).
The time to 95 % of the plateau at 25 °C / 60 % RH runs from 12 to 120 months (u = 108/τ95 from 9 to 0.9); the price of the
plateau bound, 1/(1 − e^{−u}) in the level, is printed beside it. Designs: 2 × 2 and 4 × 2 of Table 4, ΔB = 0, ΔEa = 0, ±20 kJ/mol,
isoconversion grid at every condition, 4000 replicates per cell; both thresholds use the same seed.
"""
import time
import numpy as np
import coverage as C
from closed_form_rh import DES

DESIGNS = [('2 × 2', 'ICH-2x2 40/60 40/75 60/60 60/75'), ('4 × 2', '4x2 40/50/60/70 × 40/75')]
TAUS = (12.0, 24.0, 36.0, 48.0, 72.0, 120.0)

if __name__ == "__main__":
    t0 = time.time(); np.seterr(all='ignore')
    print(__doc__.split("\n")[0])
    print("columns: coverage (median bound/level) of the Q bound, its second-order version, the plateau bound and the rule at u_rule 4.5 and 3.0"
          " | share of replicates in which the rule used the Q bound | median ln Q̂ − ln Q")
    seed = 700; rows = []
    for dlab, dname in DESIGNS:
        print(f"\n-- {dlab}")
        for tau in TAUS:
            u = 108.0 / tau; price = 1 / -np.expm1(-u)
            for dEa in (0, 20, -20):
                seed += 1
                r = C.run(DES[dname], dEa, 0.0, 'iso', seed, tau95=tau, u_rule=4.5)
                r3 = C.run(DES[dname], dEa, 0.0, 'iso', seed, tau95=tau, u_rule=3.0)
                print(f"τ95 {tau:5.0f} u {u:4.2f} (price {price:5.3f}) ΔEa {dEa:+3d} | fail {r['fail']:4d}"
                      f" | Q {r['l2_cov']:.3f} ({r['l2_ub_ratio']:.2f}) | 2nd {r['l2_cov_so']:.3f} ({r['l2_so_ratio']:.2f})"
                      f" | plateau {r['l2p_cov']:.3f} ({r['l2p_ratio']:.2f})"
                      f" | rule 4.5 {r['rule_cov']:.3f} ({r['rule_ratio']:.2f}) uses Q {r['rule_useq']:.2f}"
                      f" | rule 3.0 {r3['rule_cov']:.3f} ({r3['rule_ratio']:.2f}) uses Q {r3['rule_useq']:.2f} | bias {r['l2_bias']:+.3f}")
                rows.append((dlab, tau, dEa, r['l2_cov'], r['l2_cov_so'], r['l2p_cov'], r['rule_cov'], r3['rule_cov'], r['l2p_ratio'], r['l2_ub_ratio']))
    print("\nRange over the designs and ΔEa, by τ95: coverage of Q bound | 2nd order | plateau bound | rule 4.5 | rule 3.0 | median bound/level, plateau bound vs Q bound")
    for tau in TAUS:
        v = np.array([x[3:] for x in rows if x[1] == tau])
        print(f"   τ95 {tau:5.0f} | {v[:, 0].min():.3f}–{v[:, 0].max():.3f} | {v[:, 1].min():.3f}–{v[:, 1].max():.3f} | {v[:, 2].min():.3f}–{v[:, 2].max():.3f}"
              f" | {v[:, 3].min():.3f}–{v[:, 3].max():.3f} | {v[:, 4].min():.3f}–{v[:, 4].max():.3f} | {v[:, 5].min():.2f}–{v[:, 5].max():.2f} vs {v[:, 6].min():.2f}–{v[:, 6].max():.2f}")
    print(f"\nMonte Carlo SE of a coverage near 0.95 with {C.NREP} replicates: 0.0034. Elapsed {time.time() - t0:.0f} s")

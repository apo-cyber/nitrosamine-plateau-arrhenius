"""Moser et al. (2023): sensitivity of the second stage and of the calibrated bound to the measurement error and to the 40 °C plateau.

The analysis of Section 5 takes the relative error from the three 40 °C pairs (cv 0.137 on 3 df) and the 40 °C plateau as the geometric
mean of the 4- and 13-week values, although two of the three pairs fall by 15–21 % between them. Here the same analysis
(moser_bootstrap.analyse, the iterated parametric bootstrap of moser_bootstrap.main) is repeated
  (1) as in Section 5;
  (2), (3) with the relative error fixed at 0.10 and 0.20 instead of estimated from the pairs;
  (4), (5) with the 40 °C plateau taken as the 4-week value alone (the fall to 13 weeks read as a decline of the product, which the model
       does not contain), the relative error then necessarily fixed, at 0.10 and 0.20.
For each: ΔEa ± SE, ΔB, the plateau at 25 °C / 60 % RH, the first-order bound (t on 3 df when the error is estimated, z when it is fixed),
the calibrated bound on the plateau and on ΔEa for κ(40 °C)·4 weeks = 3, 6 and 10, and the calibrated bound relative to the plateau
that the working assumption would borrow (40 °C at the storage humidity, on the fitted line). R = 1000 outer × 2000 inner datasets.
"""
import contextlib, io, time
import numpy as np
import moser_bootstrap as MB
from moser_apply import xT

CASES = [("(1) as in Section 5: cv from the 40 °C pairs, 40 °C plateau = mean", dict()),
         ("(2) cv fixed 0.10, 40 °C plateau = mean", dict(cv_fixed=0.10)),
         ("(3) cv fixed 0.20, 40 °C plateau = mean", dict(cv_fixed=0.20)),
         ("(4) cv fixed 0.10, 40 °C plateau = 4-week value", dict(cv_fixed=0.10, hot_first=True)),
         ("(5) cv fixed 0.20, 40 °C plateau = 4-week value", dict(cv_fixed=0.20, hot_first=True))]

if __name__ == "__main__":
    t0 = time.time()
    print(__doc__.split("\n")[0]); print()
    z40 = np.array([1.0, xT(40) - xT(25), 0.0])
    for lab, o in CASES:
        print(f"-- {lab}")
        for m4 in (3.0, 6.0, 10.0):
            with contextlib.redirect_stdout(io.StringIO()):
                r = MB.main(40, m4, B=20000, R=1000, Bin=2000, **o)
            if m4 == 3.0:
                q1 = MB.T3 if 'cv_fixed' not in o else MB.Z95
                borrow = MB.sigma(r['beta'] @ z40)
                print(f"   ΔEa {r['dEa']:+.1f} ± {r['se_dEa']:.1f} kJ/mol, ΔB {r['dB']:+.4f} per % RH, cv {r['cv']:.3f}; plateau at 25/60 {MB.sigma(r['ell']):.3f};"
                      f" first-order bound ({'t3' if 'cv_fixed' not in o else 'z'}) {MB.sigma(r['ell'] + q1 * r['se']):.3f}; borrowed plateau (40 °C / 60 % RH, fitted) {borrow:.3f}")
            ub = MB.sigma(r['ell'] + r['q_lam'] * r['se'])
            print(f"   m4 {m4:4.0f} | coverage of the first-order bound t3 {r['cov_t3']:.3f} z {r['cov_z']:.3f}, bootstrap-t {r['cov_bt']:.3f}"
                  f" | calibrated bound on φ(25/60) {ub:.3f} (split-half check {r['split']:.3f}), {ub / borrow:.2f} × borrowed"
                  f" | calibrated upper limit on ΔEa {r['dEa'] + r['q_lamD'] * r['se_dEa']:+.1f} kJ/mol | outer failures {r['nfail']}")
        print()
    print(f"Elapsed {time.time() - t0:.0f} s")

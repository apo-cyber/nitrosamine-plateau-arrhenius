"""An error in the initial nitrite N0 and the bound on the 36-month level.

The estimator of Section 3 takes N0 as known. If the N0 used is c times the true one, the Stage 1 plateaus L̂_i are unchanged
(they are fitted to the measured levels), the fractions become φ̂_i = L̂_i/(c N0), and the level at storage is
Q̂ = c N0 φ̂_25 (1 − e^{−u}). On the logit scale a factor on N0 is nearly a shift of the intercept, and the factor cancels
exactly when the plateau fractions are equal (ΔEa = ΔB = 0). This script measures the elasticity d ln Q̂ / d ln c at c = 1
with the minimum-distance second stage of Proposition 1(ii) (coverage.fit_l2), its weights Ω_i⁻¹ from the Stage 1 information
(coverage.stage1_cov) evaluated at the noise-free expected values, on the designs and truths of Table 4 (coverage.py), and
what an independent error of SD s in ln N0 adds to SE(ln Q̂) in quadrature: SE_tot = (SE² + (e s)²)^½.
Central differences with c = e^{±0.01}; no random numbers. The extrapolation of ln L̂ in Section 4.2 does not use N0 at all.
"""
import numpy as np
from closed_form_rh import rates, model, phi, truth, design, xT, T0, RH0, TREF, RHREF, MONTHS_Q, DES
from coverage import stage1_cov, fit_l2, g_terms, CV, FLOOR, PHI0, SCEN

DESIGNS = ['ICH-2x2 40/60 40/75 60/60 60/75', 'ASAP-5 50/75 60/40 70/5 70/75 80/40', 'ASAP-5 + 40/75',
           '3x2 40/50/60 × 40/75', '4x2 40/50/60/70 × 40/75']
LABEL = {'ICH-2x2 40/60 40/75 60/60 60/75': '2 × 2', 'ASAP-5 50/75 60/40 70/5 70/75 80/40': 'ASAP-5', 'ASAP-5 + 40/75': 'ASAP-5 + 40/75',
         '3x2 40/50/60 × 40/75': '3 × 2', '4x2 40/50/60/70 × 40/75': '4 × 2'}
D = 0.01


def lnQ_abs(conds, a, b, vL, vk, cLk, lnc):
    """ln Q̂ in units of the true N0 and its first-order variance (σ known), with the N0 used = e^{lnc} × true."""
    X = np.array([[1.0, xT(T) - xT(TREF), rh - RHREF] for T, rh in conds]); x0 = np.array([1.0, xT(T0) - xT(TREF), RH0 - RHREF])
    ap = a - lnc; ph = np.exp(ap); ylog = ap - np.log1p(-ph); Dv = 1 / (1 - ph)
    n = len(conds); Om = np.empty((1, n, 2, 2))
    Om[0, :, 0, 0] = vL * Dv ** 2; Om[0, :, 0, 1] = Om[0, :, 1, 0] = cLk * Dv; Om[0, :, 1, 1] = vk
    eta = np.stack([ylog, b], -1)[None]
    lk1 = np.log(ph) + b; lk2 = np.log1p(-ph) + b; XtX_inv = np.linalg.inv(X.T @ X)
    th0 = np.concatenate([lk1 @ X @ XtX_inv, lk2 @ X @ XtX_inv])[None]
    th2, C2, fmin = fit_l2(X, eta, Om, th0, iters=80)
    l1_0 = th2[:, 0:3] @ x0; l2_0 = th2[:, 3:6] @ x0; f25 = 1 / (1 + np.exp(-(l1_0 - l2_0))); u = np.exp(np.logaddexp(l1_0, l2_0)) * MONTHS_Q
    g, _ = g_terms(u)
    grad = np.concatenate([((1 - f25)[:, None] + (g * f25)[:, None]) * x0[None], (-(1 - f25)[:, None] + (g * (1 - f25))[:, None]) * x0[None]], 1)
    var = np.einsum('rk,rkl,rl->r', grad, C2, grad)
    return (lnc + np.log(f25) + np.log(-np.expm1(-u)))[0], var[0], fmin[0]


def cell(name, dEa, dB, tau95):
    conds = DES[name]; th = truth(PHI0, tau95, 80, 0.04, dEa, dB); pts = design(th, conds, 'iso'); sfloor = FLOOR * PHI0
    a, b, vL, vk, cLk = (np.empty(len(conds)) for _ in range(5))
    for i, (T, rh) in enumerate(conds):
        t = np.array([tt for TT, rr, tt in pts if (TT, rr) == (T, rh)]); k1, k2 = rates(th, T, rh)
        a[i] = np.log(k1 / (k1 + k2)); b[i] = np.log(k1 + k2)
        v = stage1_cov(a[i:i + 1], b[i:i + 1], t, sfloor); vL[i], vk[i], cLk[i] = v[0][0], v[1][0], v[2][0]
    q0, v0, f0 = lnQ_abs(conds, a, b, vL, vk, cLk, 0.0)
    qp, vp, _ = lnQ_abs(conds, a, b, vL, vk, cLk, D); qm, vm, _ = lnQ_abs(conds, a, b, vL, vk, cLk, -D)
    true = np.log(model(th, T0, RH0, MONTHS_Q))
    return dict(e=(qp - qm) / (2 * D), dlnse=(0.5 * np.log(vp) - 0.5 * np.log(vm)) / (2 * D), se=np.sqrt(v0), err=q0 - true, fmin=f0)


if __name__ == "__main__":
    np.seterr(all='ignore')
    print(f"=== Elasticity of the 36-month estimate to the N0 used, minimum-distance second stage, noise-free expected values; "
          f"cv {CV}, floor {FLOOR}·φ(25/60), φ(25/60) {PHI0}, Ea1 80, B1 0.04, isoconversion grid 0.5–6 τ ===")
    print("e = d ln Q̂ / d ln c (c = N0 used / true N0); dlnSE = d ln SE(ln Q̂) / d ln c; SE = first-order SE(ln Q̂) with σ known;")
    print("e_UB = d(ln Q̂ + z SE)/d ln c, z = 1.645, the shift of the one-sided bound;")
    print("SE_tot/SE = sqrt(SE² + (e s)²)/SE for an independent SD s of ln N0; check: ln Q̂ − ln Q at c = 1 and the minimum of the objective")
    for tau95 in (12.0, 36.0):
        print(f"\n--- 95 % of the plateau at 25 °C / 60 % RH in {tau95:.0f} months ---")
        allr = []
        for name in DESIGNS:
            rows = [(dEa, dB, cell(name, dEa, dB, tau95)) for dEa, dB in SCEN]
            for dEa, dB, r in rows:
                r1 = np.sqrt(r['se'] ** 2 + (r['e'] * 0.1) ** 2) / r['se']; r2 = np.sqrt(r['se'] ** 2 + (r['e'] * 0.2) ** 2) / r['se']
                eub = r['e'] + 1.645 * r['se'] * r['dlnse']
                print(f"  {LABEL[name]:15s} dEa {dEa:+3d} dB {dB:+.2f} | e {r['e']:+.4f}  dlnSE {r['dlnse']:+.3f}  SE {r['se']:.3f}  e_UB {eub:+.4f} | "
                      f"SE_tot/SE at s 0.1 {r1:.4f}, s 0.2 {r2:.4f} | check {r['err']:+.1e} {r['fmin']:.1e}")
                allr.append((r['e'], r1, r2, eub))
            es = [abs(r['e']) for _, _, r in rows]; eu = [abs(x[3]) for x in allr[-len(rows):]]
            print(f"  {LABEL[name]:15s} |e| {min(es):.3f}–{max(es):.3f}, |e_UB| {min(eu):.3f}–{max(eu):.3f}")
        e = np.array(allr)
        print(f"  all designs: |e| {np.abs(e[:, 0]).min():.3f}–{np.abs(e[:, 0]).max():.3f}; SE_tot/SE at s 0.1 up to {e[:, 1].max():.4f}, at s 0.2 up to {e[:, 2].max():.4f}; |e_UB| up to {np.abs(e[:, 3]).max():.3f}")

"""亜硝酸も測る経路(§3.5): 段階 1 に亜硝酸の観測を足したときの SE(ΔEa) の閉形式と、モンテカルロによる確認(2026-10-26)。

モデル(条件 i、N0 = 1 は既知、時間は月):
  P(t) = α φ (1 - e^{-κt})          ニトロソアミン(N0 単位)
  N(t) = 1 - α + α e^{-κt}          亜硝酸(N0 単位)。α は反応に使える割合、残り 1 - α は動かない(§2.3)
  モデルの中では P(t) = φ (使われた亜硝酸) = φ {α - α e^{-κt}} がどの時点でも成り立つので、頭打ちを待たずに φ が決まる。
段階 1 のパラメータ: (ln φ, ln κ)[α = 1 と置く]、または (ln φ, ln κ, logit α)[α も推定する]。
段階 2: logit φ_i を x_i = -1/(RT_i) に重み付き回帰(重み = 1/Var(logit φ_i))、傾き = -ΔEa。
誤差: σ_P = cv_P P + 0.02 φ25(§3.2 の既定)、σ_N = cv_N N + 0.02(N0 単位)。σ は既知として扱う(§3.1 と同じ)。

A. 段階 1 の設計定数: SE(ln φ)/cv_P(床なし、相対誤差、φ = 0.3)。ニトロソアミンだけの値は Table 2 の c_L と同じ。
B. 4 温度(40/50/60/70 °C)の SE(ΔEa): 閉形式とモンテカルロ(各 400 反復)の比、偏り、95 % 区間の被覆。
"""
import sys
import zlib
import numpy as np
from scipy.optimize import least_squares
from gonogo_c_break import rates, phi, truth, xT

TEMPS = (40, 50, 60, 70)
CV_P, FLOOR_P, FLOOR_N = 0.10, 0.02, 0.02
GRIDS = {'iso 0.5–6τ': ('iso', 6.0), 'iso ≤3τ': ('iso', 3.0), 'iso ≤2τ': ('iso', 2.0), 'iso ≤1τ': ('iso', 1.0), '暦月 0.5,1,2,3,6': ('fixed', 6.0)}
ROUTES = [('P のみ', 'p', False, 0.10), ('P+N α=1 cvN .10', 'p', True, 0.10), ('P+N α=1 cvN .20', 'p', True, 0.20),
          ('P+N α推定 cvN .10', 'alpha', True, 0.10), ('P+N α推定 cvN .20', 'alpha', True, 0.20)]


def times(th, T, kind, tmax_tau=6.0, fixed=(0.5, 1, 2, 3, 6)):
    if kind == 'iso':
        k1, k2 = rates(th, T); tau = 1 / (k1 + k2)
        return np.array([m * tau for m in (0.5, 1, 2, 3, 4, 6) if m <= tmax_tau + 1e-9])
    return np.array(fixed, float)


def means(p, t, route):
    f = np.exp(p[0]); k = np.exp(p[1]); al = 1.0 if route != 'alpha' else 1 / (1 + np.exp(-p[2]))
    e = np.exp(-k * t)
    return al * f * (1 - e), 1 - al + al * e


def info(p, t, route, sP_fun, sN_fun, use_N):
    """重み付き最小二乗の情報量 J'WJ(数値微分)。σ は p での平均から。"""
    P0, N0 = means(p, t, route); sP, sN = sP_fun(P0), sN_fun(N0)
    k = len(p); JP = np.zeros((len(t), k)); JN = np.zeros((len(t), k))
    for j in range(k):
        d = np.zeros(k); d[j] = 1e-6
        Pp, Np = means(p + d, t, route); Pm, Nm = means(p - d, t, route)
        JP[:, j] = (Pp - Pm) / 2e-6; JN[:, j] = (Np - Nm) / 2e-6
    I = (JP / sP[:, None]).T @ (JP / sP[:, None])
    if use_N: I += (JN / sN[:, None]).T @ (JN / sN[:, None])
    return I


def var_lnphi(I):
    """Var(ln φ) = 1/(I_00 - I_0r I_rr^+ I_r0)。速度が識別されない条件(全点が頭打ち)では I_rr → 0 で 1/I_00。"""
    Irr = I[1:, 1:]; I0r = I[0, 1:]
    lam, U = np.linalg.eigh(Irr); keep = lam > 1e-9 * I[0, 0]
    proj = U[:, keep].T @ I0r
    return 1.0 / (I[0, 0] - np.sum(proj ** 2 / lam[keep]))


def var_lnphi_exact(I):
    """閉形式(closed_se)用: Var(ln φ) = (I^{-1})_00。
    var_lnphi は I_rr の固有値が 1e-9·I_00 より小さい方向を捨てるが、頭打ちに近い条件では I_rr → 0 でも
    I_0r I_rr^{-1} I_r0 は有限に残る(Cauchy–Schwarz)ので、捨てると分散を過小に出す。表 5 では暦の格子・ΔEa = +20・
    ニトロソアミンだけの 1 セルが 3.55 → 3.72 になり(closed_form.py の別々の回帰の閉形式と一致)、ほかのセルは不変。
    モンテカルロ(simulate)の段階 2 の重みは、当てはめ値で行列がほぼ特異になる反復があるので、従来の var_lnphi のまま。"""
    try:
        return float(np.linalg.inv(I)[0, 0])
    except np.linalg.LinAlgError:
        return var_lnphi(I)


def p_true(f, kap, alpha, route):
    return np.array([np.log(f), np.log(kap)] + ([np.log(alpha / (1 - alpha))] if route == 'alpha' else []))


def closed_se(th, kind, tmax, route, use_N, cvN, alpha):
    phi25 = phi(th, 25); x, v = [], []
    for T in TEMPS:
        f = phi(th, T); k1, k2 = rates(th, T); t = times(th, T, kind, tmax)
        I = info(p_true(f, k1 + k2, alpha, route), t, route, lambda P: CV_P * P + FLOOR_P * phi25, lambda N: cvN * N + FLOOR_N, use_N)
        x.append(xT(T)); v.append(var_lnphi_exact(I) / (1 - f) ** 2)
    x, v = np.array(x), np.array(v); w = 1 / v; xb = (w * x).sum() / w.sum()
    return 1 / np.sqrt((w * (x - xb) ** 2).sum())


def simulate(th, kind, tmax, route, use_N, cvN, alpha_true, nrep, seed):
    rng = np.random.default_rng(seed); phi25 = phi(th, 25); dEa = th[3] - th[1]
    setup = []
    for T in TEMPS:
        f = phi(th, T); k1, k2 = rates(th, T); t = times(th, T, kind, tmax)
        al = alpha_true; pt = np.array([np.log(f), np.log(k1 + k2), np.log(al / (1 - al)) if al < 1 else 30.0])
        P0, N0 = means(pt, t, 'alpha'); sP = CV_P * P0 + FLOOR_P * phi25; sN = cvN * N0 + FLOOR_N
        setup.append((T, f, t, pt, P0, N0, sP, sN))
    est, ses, nfail = [], [], 0
    for _ in range(nrep):
        x, y, v, ok = [], [], [], True
        for (T, f, t, pt, P0, N0, sP, sN) in setup:
            Pd = P0 + sP * rng.standard_normal(len(t)); Nd = N0 + sN * rng.standard_normal(len(t))
            start = pt[:2] if route != 'alpha' else np.array([pt[0], pt[1], min(pt[2], 5.0)])
            lo = [-12, -12] + ([-8] if route == 'alpha' else []); hi = [0, 8] + ([8] if route == 'alpha' else [])

            def res(p):
                Pm, Nm = means(p, t, route); rP = (Pd - Pm) / sP
                return np.concatenate([rP, (Nd - Nm) / sN]) if use_N else rP
            fit = least_squares(res, np.clip(start, np.array(lo) + 1e-6, np.array(hi) - 1e-6), bounds=(lo, hi), max_nfev=2000)
            fh = np.exp(fit.x[0])
            if not fit.success or not (0 < fh < 1): ok = False; break
            I = info(fit.x, t, route, lambda P: sP, lambda N: sN, use_N)
            x.append(xT(T)); y.append(np.log(fh / (1 - fh))); v.append(var_lnphi(I) / (1 - fh) ** 2)
        if not ok: nfail += 1; continue
        x, y, v = map(np.array, (x, y, v)); w = 1 / v; xb = (w * x).sum() / w.sum()
        Sxx = (w * (x - xb) ** 2).sum(); est.append(-(w * (x - xb) * y).sum() / Sxx); ses.append(1 / np.sqrt(Sxx))
    est, ses = np.array(est), np.array(ses)
    return dict(sd=est.std(ddof=1), bias=est.mean() - dEa, cover=np.mean(np.abs(est - dEa) <= 1.96 * ses), nfail=nfail)


def header(s): print("\n" + "=" * 110 + "\n" + s + "\n" + "=" * 110)


if __name__ == '__main__':
    NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    header("A. 段階 1 の設計定数 SE(ln φ)/cv_P(相対誤差・床なし、φ = 0.3、亜硝酸は cv_N = r·cv_P)")
    print(f"  {'格子 m':<28s} {'P のみ':>8s} | {'α=1, r=1':>9s} {'α=1, r=2':>9s} | {'α推定 r=1':>10s} {'α推定 r=2':>10s}(α = 0.6)")
    for grid in ((0.5, 1, 2, 3, 4, 6), (0.5, 1, 2, 3), (0.5, 1, 2), (0.5, 1), (2, 3, 4, 6)):
        m = np.array(grid, float); row = []
        for route, useN, r, al in (('p', False, 1, 1.0), ('p', True, 1, 1.0), ('p', True, 2, 1.0), ('alpha', True, 1, 0.6), ('alpha', True, 2, 0.6)):
            I = info(p_true(0.3, 1.0, al, route), m, route, lambda P: 1.0 * P, lambda N, r=r: r * 1.0 * N, useN)
            row.append(np.sqrt(var_lnphi(I)))
        print(f"  {str(grid):<28s} {row[0]:8.2f} | {row[1]:9.2f} {row[2]:9.2f} | {row[3]:10.2f} {row[4]:10.2f}")
    print("  (P のみの列は Table 2 の c_L。α 推定の列は真の α = 0.6 での値で、ニトロソアミンの床がない理想化)")

    header(f"B. SE(ΔEa) の閉形式とモンテカルロ(40/50/60/70 °C、φ25 0.30、τ95 12 か月、Ea1 80、cv_P 0.10 + 床、反復 {NREP})")
    print("列: 閉形式 | MC の SD | 比 | 偏り | 被覆 | 失敗数(kJ/mol)")
    for alpha_true in (1.0, 0.6):
        for dEa in (0, 20, -20):
            th = truth(0.30, 12.0, 80.0, dEa)
            print(f"\n=== 真の α = {alpha_true}、ΔEa = {dEa:+d} ===")
            for gname, (kind, tm) in GRIDS.items():
                for rname, route, useN, cvN in ROUTES:
                    if route == 'alpha' and alpha_true == 1.0: continue   # α = 1 は境界で推定の対象外
                    cs = closed_se(th, kind, tm, route, useN, cvN, alpha_true if route == 'alpha' else 1.0)
                    seed = zlib.crc32(f"{gname}|{rname}|{dEa}|{alpha_true}".encode())
                    s = simulate(th, kind, tm, route, useN, cvN, alpha_true, NREP, seed)
                    print(f"  {gname:<18s} {rname:<18s} {cs:8.2f} | {s['sd']:9.2f} | {cs / s['sd']:5.2f} | {s['bias']:+7.2f} | {s['cover']:.3f} | {s['nfail']:3d}")

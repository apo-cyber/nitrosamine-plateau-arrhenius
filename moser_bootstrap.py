"""Moser 2023 / Ashworth 2026 Table 2 のパラメトリック・ブートストラップ較正(2026-09-24)。

moser_apply.py F 節で、30 °C の 2 点当てはめのせいで Proposition 2 の推定共分散の項が範囲外になった(q²Cov_Ω̂ / SE = 0.85–1.7)。
小さな摂動の展開に頼らず、解析全体(cv の推定、40 °C の頭打ち平均、30 °C の 2 点当てはめ、Ω̂、logit の一括 WLS)を
当てはめたモデルから再標本化して、ℓ25 = logit φ(25 °C / 60 % RH) と ΔEa の片側 95 % 上側限界の分位点を較正する(bootstrap-t)。

生成モデル(当てはめたもの): y_ij = P_ij − P0 = L_i (1 − e^{−κ_i t_j}) (1 + cv ε_ij)、t = 4, 13 週、
  L_i = N0 σ(z_iᵀβ̂)(一括 WLS の当てはめ値)、κ(30 °C) = 2 点当てはめの κ̂、κ(40 °C) は識別されないので κ·4 週 = m4(既定 6、感度 3 と 10)、cv = ĉv。
解析(moser_apply.py F 節と同じ): cv = sqrt(mean(d²)/2)、d = ln y13 − ln y4(40 °C の 3 対)、40 °C は L = 幾何平均・Var(ln L) = cv²/2、
  30 °C は 2 点のちょうど解(比 y13/y4 ≤ 1 なら頭打ち扱い、L ≥ N0 なら破綻)と相対雑音の Fisher、logit の WLS。
限界: ℓ̂ + q·SE、q は (ℓ̂ − ℓ̂*)/SE* の 95 % 点(bootstrap-t)。比較: t₃ = 2.353(C 既知の 2 次限界 = 変換限界)、z = 1.645、パーセンタイル。
検証: 二重ブートストラップ — 当てはめたモデルから外側のデータセットを発生させ、それぞれに内側のブートストラップで較正した限界を作り、
  真の ℓ25 の被覆を数える(t₃ と z の限界の被覆も同じデータセットで)。
反復ブートストラップ(Beran 1987 の prepivoting、Hall & Martin 1988): 外側 j ごとに u_j = P*_j(T* ≤ T_j)、T_j = (ℓ_true − ℓ̂_j)/SE_j を求め、
  名目水準 λ を u_j の 95 % 点に取り直す。観測データの限界は ℓ̂ + Q*(λ)·SE(Q* は内側の bootstrap-t 分布の分位点)。
  λ は当てはめたモデルの下で被覆 0.95 になるように決めたもの。その被覆の検証には三重のブートストラップが要るので、外側を 2 分割して
  片方で λ を決め、もう片方で被覆を数える(同じ真値の下での転用の確認にとどまる)。"""
import numpy as np
from scipy import stats
from moser_apply import DATA, P0, T_WK, xT

N0 = 100 - P0
CONDS = list(DATA.keys())                       # (30,10), (30,75), (40,10), (40,40), (40,75)
HOT_IDX = [i for i, k in enumerate(CONDS) if k[0] == 40]
COLD_IDX = [i for i, k in enumerate(CONDS) if k[0] == 30]
T3, Z95 = stats.t.ppf(0.95, 3), stats.norm.ppf(0.95)


def design(hot):
    x25 = xT(25)
    return np.array([[1.0, (xT(hot) if T == 40 else xT(T)) - x25, rh - 60.0] for T, rh in CONDS])


def solve_kappa(r):
    """(1 − e^{−13k})/(1 − e^{−4k}) = r を ln k の二分法で(ベクトル)。r は (1, 13/4) の内側。"""
    lo = np.full(r.shape, -12.0); hi = np.full(r.shape, 5.0)
    for _ in range(70):
        mid = 0.5 * (lo + hi); k = np.exp(mid)
        g = -np.expm1(-13 * k) / -np.expm1(-4 * k)                  # k について減少(13/4 → 1)
        up = g > r; lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    return np.exp(0.5 * (lo + hi))


def fisher_vL(L, kap, cv):
    m = kap[..., None] * T_WK; a = -np.expm1(-m); b = m * np.exp(-m); w = 1 / (cv[..., None] * a) ** 2
    ILL = (w * a * a).sum(-1); Ikk = (w * b * b).sum(-1); ILk = (w * a * b).sum(-1)
    return Ikk / (ILL * Ikk - ILk ** 2)


def analyse(y, Z, cv_fixed=None, hot_first=False):
    """y: (N, 5, 2) = P − P0 at 4 and 13 weeks. 返り値: ℓ̂25, SE(ℓ̂25), ΔÊa, SE, cv, ok、段階 1 の分類。
    感度(moser_sensitivity.py、表 S3): cv_fixed は cv を 40 °C の対から推定せずに固定、
    hot_first は 40 °C の頭打ちを 4 週の値だけで取る(13 週の低下を減少とみなす。Var(ln L) = cv²、cv は固定が要る)。"""
    N = y.shape[0]; ly = np.log(np.clip(y, 1e-9, None))
    if cv_fixed is None:
        d = ly[:, HOT_IDX, 1] - ly[:, HOT_IDX, 0]; cv = np.sqrt(np.mean(d ** 2, 1) / 2)
    else:
        cv = np.full(N, float(cv_fixed))
    L = np.empty((N, 5)); vL = np.empty((N, 5)); ok = np.all(y > 0, (1, 2)); kind = np.zeros((N, 2), int)
    for i in HOT_IDX:
        if hot_first:
            L[:, i] = y[:, i, 0]; vL[:, i] = cv ** 2
        else:
            L[:, i] = np.exp(ly[:, i].mean(1)); vL[:, i] = cv ** 2 / 2
    for c, i in enumerate(COLD_IDX):
        r = y[:, i, 1] / y[:, i, 0]
        plateau = r <= 1 + 1e-9; linear = r >= 13 / 4 - 1e-6
        rr = np.clip(r, 1 + 1e-9, 13 / 4 - 1e-6); kap = solve_kappa(rr)
        Lc = y[:, i, 0] / -np.expm1(-4 * kap); vc = fisher_vL(Lc, kap, cv)
        L[:, i] = np.where(plateau, np.exp(ly[:, i].mean(1)), Lc); vL[:, i] = np.where(plateau, cv ** 2 / 2, vc)
        kind[:, c] = np.where(plateau, 1, np.where(linear, 2, 0)); ok &= ~linear
    f = L / N0; ok &= np.all(f < 1, 1) & np.isfinite(vL).all(1) & (cv > 0)
    f = np.clip(f, 1e-9, 1 - 1e-9); ylog = np.log(f / (1 - f)); Vl = vL / (1 - f) ** 2; W = 1 / Vl
    A = np.einsum('ri,ij,ik->rjk', W, Z, Z); ok &= np.isfinite(A).all((1, 2))
    A = np.where(ok[:, None, None], A, np.eye(3)[None]); C = np.linalg.inv(A)
    beta = np.einsum('rjk,rk->rj', C, np.einsum('ri,ij,ri->rj', W, Z, np.where(ok[:, None], ylog, 0)))
    return dict(ell=beta[:, 0], se=np.sqrt(C[:, 0, 0]), dEa=-beta[:, 1], se_dEa=np.sqrt(C[:, 1, 1]), dB=-beta[:, 2], cv=cv, ok=ok, kind=kind)


def generate(beta, kap30, m4, cv, Z, N, rng):
    """当てはめたモデルから y (N, 5, 2)。beta: (3,)、kap30: (2,)、cv: スカラー。"""
    L = N0 / (1 + np.exp(-(Z @ beta)))
    kap = np.empty(5); kap[COLD_IDX] = kap30; kap[HOT_IDX] = m4 / 4.0
    f = L[:, None] * -np.expm1(-kap[:, None] * T_WK[None])                # (5, 2)
    return f[None] * (1 + cv * rng.standard_normal((N, 5, 2)))


def fitted_truth(y1, Z, cv_fixed=None, hot_first=False):
    """1 つのデータセットの当てはめ(β̂, 30 °C の κ̂, cv̂)。y1: (5, 2)。"""
    r = analyse(y1[None], Z, cv_fixed, hot_first)
    ly = np.log(y1); d = ly[HOT_IDX, 1] - ly[HOT_IDX, 0]; cv = np.sqrt(np.mean(d ** 2) / 2) if cv_fixed is None else float(cv_fixed)
    kap30 = np.array([solve_kappa(np.array([min(max(y1[i, 1] / y1[i, 0], 1 + 1e-6), 13 / 4 - 1e-6)]))[0] for i in COLD_IDX])
    beta = np.array([r['ell'][0], -r['dEa'][0], -r['dB'][0]])
    return beta, kap30, cv, r


def calibrate(beta, kap30, m4, cv, Z, B, rng, cv_fixed=None, hot_first=False):
    """内側のブートストラップ: bootstrap-t の分位点(ℓ25 と ΔEa)、パーセンタイル、破綻率、段階 1 の分類。"""
    yb = generate(beta, kap30, m4, cv, Z, B, rng); rb = analyse(yb, Z, cv_fixed, hot_first); ok = rb['ok']
    t_ell = (beta[0] - rb['ell'][ok]) / rb['se'][ok]; t_dEa = (-beta[1] - rb['dEa'][ok]) / rb['se_dEa'][ok]
    return dict(q_ell=np.quantile(t_ell, 0.95), q_dEa=np.quantile(t_dEa, 0.95), ell_star=rb['ell'][ok], dEa_star=rb['dEa'][ok], t_ell=t_ell, t_dEa=t_dEa,
                fail=1 - ok.mean(), plateau30=(rb['kind'][ok] == 1).mean(), cv_star=rb['cv'][ok])


def sigma(v): return 1 / (1 + np.exp(-v))


def main(hot=40, m4=6.0, B=20000, R=1000, Bin=1000, seed=20260924, cv_fixed=None, hot_first=False):
    rng = np.random.default_rng(seed); Z = design(hot); o = dict(cv_fixed=cv_fixed, hot_first=hot_first)
    y_obs = np.array([[DATA[k][0] - P0, DATA[k][1] - P0] for k in CONDS])
    beta, kap30, cv, r0 = fitted_truth(y_obs, Z, **o)
    ell, se, dEa, se_dEa = r0['ell'][0], r0['se'][0], r0['dEa'][0], r0['se_dEa'][0]
    print(f"=== hot temperature {hot} °C, κ(40 °C)·4 wk = m4 = {m4:g} (not identified; generating value) ===")
    print(f"observed: cv {cv:.3f}, ℓ̂25 {ell:+.3f} ± {se:.3f} (φ̂25 {sigma(ell):.3f}), ΔÊa {dEa:+.1f} ± {se_dEa:.1f}, ΔB̂ {r0['dB'][0]:+.4f}; κ̂(30 °C) {kap30[0]:.3f}, {kap30[1]:.3f} /wk")
    cal = calibrate(beta, kap30, m4, cv, Z, B, rng, **o)
    print(f"bootstrap ({B} datasets from the fitted model): failures {cal['fail']:.3f}; a 30 °C series read as plateau-only in {cal['plateau30']:.3f} of fits;"
          f" cv* median {np.median(cal['cv_star']):.3f} (5–95 % {np.quantile(cal['cv_star'], 0.05):.3f}–{np.quantile(cal['cv_star'], 0.95):.3f})")
    t_e = None
    print(f"  pivot quantile for ℓ25: bootstrap-t q = {cal['q_ell']:.3f} (t₃ {T3:.3f}, z {Z95:.3f})")
    rows = [("bootstrap-t", ell + cal['q_ell'] * se), ("t₃ (transformed first-order bound)", ell + T3 * se), ("z", ell + Z95 * se),
            ("percentile", np.quantile(cal['ell_star'], 0.95)), ("basic", 2 * ell - np.quantile(cal['ell_star'], 0.05))]
    for lab, u in rows:
        print(f"  one-sided 95 % upper bound on φ(25/60), {lab:52s}: {sigma(u):.3f} ({sigma(u) * N0:.1f} % of the nitrite)")
    print(f"  pivot quantile for ΔEa: bootstrap-t q = {cal['q_dEa']:.3f}; upper bound on ΔEa: bootstrap-t {dEa + cal['q_dEa'] * se_dEa:+.1f}, t₃ {dEa + T3 * se_dEa:+.1f},"
          f" z {dEa + Z95 * se_dEa:+.1f}, percentile {np.quantile(cal['dEa_star'], 0.95):+.1f} kJ/mol")
    # 二重ブートストラップ: 較正した限界そのものの被覆
    if R:
        ell_true, dEa_true = beta[0], -beta[1]
        yo = generate(beta, kap30, m4, cv, Z, R, rng); cov = {k: [] for k in ('bt', 't3', 'z', 'pc', 'bt_dEa', 't3_dEa', 'z_dEa')}; nfail = 0; U = []; UD = []
        for j in range(R):
            b_j, k_j, cv_j, r_j = fitted_truth(yo[j], Z, **o)
            if not r_j['ok'][0] or not np.all(np.isfinite(k_j)): nfail += 1; continue
            c_j = calibrate(b_j, k_j, m4, cv_j, Z, Bin, rng, **o)
            e_j, s_j, d_j, sd_j = r_j['ell'][0], r_j['se'][0], r_j['dEa'][0], r_j['se_dEa'][0]
            cov['bt'].append(e_j + c_j['q_ell'] * s_j >= ell_true); cov['t3'].append(e_j + T3 * s_j >= ell_true); cov['z'].append(e_j + Z95 * s_j >= ell_true)
            cov['pc'].append(np.quantile(c_j['ell_star'], 0.95) >= ell_true)
            cov['bt_dEa'].append(d_j + c_j['q_dEa'] * sd_j >= dEa_true); cov['t3_dEa'].append(d_j + T3 * sd_j >= dEa_true); cov['z_dEa'].append(d_j + Z95 * sd_j >= dEa_true)
            U.append(np.mean(c_j['t_ell'] <= (ell_true - e_j) / s_j)); UD.append(np.mean(c_j['t_dEa'] <= (dEa_true - d_j) / sd_j))
        n = R - nfail; mcse = np.sqrt(0.95 * 0.05 / n)
        print(f"  double bootstrap ({R} outer datasets × {Bin} inner; {nfail} outer fits failed; MC SE {mcse:.3f}): coverage of the one-sided 95 % bound on ℓ25 —"
              f" bootstrap-t {np.mean(cov['bt']):.3f}, t₃ {np.mean(cov['t3']):.3f}, z {np.mean(cov['z']):.3f}, percentile {np.mean(cov['pc']):.3f};"
              f" on ΔEa — bootstrap-t {np.mean(cov['bt_dEa']):.3f}, t₃ {np.mean(cov['t3_dEa']):.3f}, z {np.mean(cov['z_dEa']):.3f}")
        U = np.array(U); UD = np.array(UD); lam = np.quantile(U, 0.95); lamD = np.quantile(UD, 0.95)
        q_lam = np.quantile(cal['t_ell'], lam); q_lamD = np.quantile(cal['t_dEa'], lamD)
        h = len(U) // 2; lamA = np.quantile(U[:h], 0.95); lamDA = np.quantile(UD[:h], 0.95)
        print(f"  iterated bootstrap: calibrated nominal level λ = {lam:.4f} for ℓ25 (quantile of the inner pivot q = {q_lam:.3f}), λ = {lamD:.4f} for ΔEa (q = {q_lamD:.3f});"
              f" split-half check, λ from the first half applied to the second: coverage ℓ25 {np.mean(U[h:] <= lamA):.3f}, ΔEa {np.mean(UD[h:] <= lamDA):.3f}")
        print(f"  ⇒ calibrated one-sided 95 % upper bound on φ(25/60): {sigma(ell + q_lam * se):.3f} ({sigma(ell + q_lam * se) * N0:.1f} % of the nitrite);"
              f" on ΔEa: {dEa + q_lamD * se_dEa:+.1f} kJ/mol")
    print()
    out = dict(beta=beta, cv=cv, ell=ell, se=se, dEa=dEa, se_dEa=se_dEa, dB=r0['dB'][0], q_ell=cal['q_ell'], q_dEa=cal['q_dEa'])
    if R:
        out.update(cov_bt=np.mean(cov['bt']), cov_t3=np.mean(cov['t3']), cov_z=np.mean(cov['z']), q_lam=q_lam, q_lamD=q_lamD,
                   split=np.mean(U[h:] <= lamA), nfail=nfail)
    return out


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); print()
    main(40, 6.0, R=2000, Bin=2000)
    print("-- sensitivity: κ(40 °C) (not identified by the data)"); main(40, 3.0, R=1000, Bin=2000); main(40, 10.0, R=1000, Bin=2000)
    print("-- sensitivity: hot temperature 45 °C (the CRCG slide's label)"); main(45, 6.0, R=1000, Bin=2000)

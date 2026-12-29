"""被覆のモンテカルロ(4000 反復)— 本稿の二段階推定量そのものを評価する。

生成モデル: closed_form_rh.py と同じ(並列一次競合、k_i = A_i exp(E_i x + B_i h)、N0 = 1、σ = cv·P + floor·φ(25/60))。
推定量(N0 既知、本文 §3.1):
  段階 1  条件ごとに P = L (1 - e^{-κ t}) を重み付き非線形最小二乗(IRLS、重みは当てはめ値の σ)で当て、
          (ln L, ln κ) と 2×2 共分散(当てはめ値での Fisher の逆)を得る。
  段階 2  logit φ = logit L、ln κ をそれぞれ回帰子 (1, x - x_ref, h - 60) に重み付き回帰し 25 °C / 60 %RH で予測、
          ln Q = ln φ25 + ln(1 - e^{-u})(u = κ25·36)、Var は (7) の 3 項。
  尺度    (a) σ 既知(雑音モデルの値)、(b) σ を段階 1 の併合残差で尺度推定し t 分位(自由度 = 点数 - 2 × 条件数)。
N0 未知の経路(本文 §4.1–4.2): ln L を同じ回帰子に回帰して ln L25 を外挿、傾きで ΔEa = 0 を検定(N0 不要)。
業界慣行: 最も 25/60 に近い加速条件(最低温度、RH が 60 に最も近い)の頭打ち L̂ をそのまま 25/60 の 36 か月値とする(ΔEa = ΔB = 0 の流用)。

上側限界は 2 つ: UB = 1 次(Wald)ln Q̂ + q·SE と、UB2 = 2 次(Proposition 2、so_bound)。UB2 は最小距離推定量 θ̂ とその共分散 C から
  任意の滑らかな目標 f(θ) について U₂ = f̂ + q s − ½tr(HC) + ½(1+q²) cᵀCHCc/(cᵀCc)。L0 では θ = (logit φ25, ln κ25)、C は 2×2(同じ式)。
  36 か月が頭打ち前(u = κ25·36 < 4.5)では ln Q = h(logit φ) + g(ln κ) の凹性で UB が反保守(Jensen)になるが、UB2 はそれを 2 次まで消す。
評価: 片側 95 % 上側限界の被覆 Pr{UB ≥ ln Q}(不純物なので上側が保守側)、UB/Q の中央値、ΔEa・ΔB の両側 95 % Wald 被覆、
ΔEa = 0 の 5 % 両側検定の棄却率(真値 0 なら大きさ、それ以外は検出力)、段階 1 の破綻(非収束・L̂ ≥ 1・L̂ ≤ 0)。
破綻した反復は被覆の分母から除き、件数を別に出す。"""
import numpy as np
from scipy import stats
from closed_form_rh import rates, model, phi, truth, design, xT, T0, RH0, TREF, RHREF, MONTHS_Q, DES

NREP = 4000
BMAX = np.log(1e4)          # κ の上限(/月)。ここに張り付いたら「κ 識別不能」
CV, FLOOR, PHI0 = 0.10, 0.02, 0.30


def fit_stage1(t, Y, sfloor, a0, b0, iters=60):
    """Y: (nrep, m)。ln L = a、ln κ = b を反復ごとに並列で Gauss–Newton(重みは当てはめ値の σ、ステップ半減)。"""
    nrep = Y.shape[0]; a = np.full(nrep, a0); b = np.full(nrep, b0)

    def parts(a, b):
        a = np.clip(a, -20, 5); b = np.clip(b, -20, BMAX)
        L = np.exp(a)[:, None]; k = np.exp(b)[:, None]; e = np.exp(-k * t)
        f = L * (1 - e); Ja = f; Jb = L * k * t * e
        return f, Ja, Jb

    for _ in range(iters):
        f, Ja, Jb = parts(a, b); w = 1 / (CV * np.abs(f) + sfloor) ** 2; r = Y - f
        A11 = (w * Ja * Ja).sum(1); A22 = (w * Jb * Jb).sum(1); A12 = (w * Ja * Jb).sum(1)
        g1 = (w * Ja * r).sum(1); g2 = (w * Jb * r).sum(1); D = A11 * A22 - A12 ** 2
        D = np.where(D > 0, D, np.nan)
        da = np.nan_to_num((A22 * g1 - A12 * g2) / D); db = np.nan_to_num((A11 * g2 - A12 * g1) / D)
        sse0 = (w * r * r).sum(1); step = np.ones(nrep)
        for _h in range(12):
            fn, _, _ = parts(a + step * da, b + step * db); ssen = (w * (Y - fn) ** 2).sum(1)
            bad = ~(ssen <= sse0); step = np.where(bad, step / 2, step)
            if not bad.any(): break
        a = a + step * da; b = b + step * db
        a = np.clip(a, -20, 5); b = np.clip(b, -20, BMAX)
    f, Ja, Jb = parts(a, b); w = 1 / (CV * np.abs(f) + sfloor) ** 2; r = Y - f
    A11 = (w * Ja * Ja).sum(1); A22 = (w * Jb * Jb).sum(1); A12 = (w * Ja * Jb).sum(1); D = A11 * A22 - A12 ** 2
    vL = A22 / D; vk = A11 / D; cLk = -A12 / D; rss = (w * r * r).sum(1)
    grad = np.abs((w * Ja * r).sum(1)) + np.abs((w * Jb * r).sum(1))
    unid = b >= BMAX - 0.5                                            # κ̂ → ∞: 全点が頭打ち、κ の最尤推定値なし
    ok = np.isfinite(a) & np.isfinite(b) & (D > 0) & (grad < 1e-4 * (1 + rss)) & (a > -20) & (b > -20) & ~unid
    return a, b, vL, vk, cLk, rss, ok, unid


def stage1_cov(a, b, t, sfloor):
    """段階 1 の共分散(閉形式、(ln L, ln κ) 座標): 推定値 (a, b) と設計 t だけの関数(fit_stage1 の最終ブロックと同じ式)。a, b: (nrep,)。"""
    L = np.exp(a)[:, None]; k = np.exp(b)[:, None]; e = np.exp(-k * t); f = L * (1 - e); Ja = f; Jb = L * k * t * e
    w = 1 / (CV * np.abs(f) + sfloor) ** 2
    A11 = (w * Ja * Ja).sum(1); A22 = (w * Jb * Jb).sum(1); A12 = (w * Ja * Jb).sum(1); D = A11 * A22 - A12 ** 2
    return A22 / D, A11 / D, -A12 / D


def wls_many(X, Y, V, x0):
    """行ごとの重み付き回帰。Y, V: (nrep, n)。予測・係数・共分散・hat ベクトルを返す。"""
    W = 1 / V; A = np.einsum('ri,ij,ik->rjk', W, X, X); C = np.linalg.inv(A)
    beta = np.einsum('rjk,rk->rj', C, np.einsum('ri,ij,ri->rj', W, X, Y))
    h = np.einsum('ri,ij,rjk,k->ri', W, X, C, x0)
    return beta, C, h, np.einsum('j,rjk,k->r', x0, C, x0)


def l2_jac(X, th):
    """η_i(θ) = (logit φ_i, ln κ_i) とそのヤコビアン J (nrep, n, 2, 6)。"""
    nrep = th.shape[0]
    l1 = th[:, None, 0:3] @ X.T[None]; l2 = th[:, None, 3:6] @ X.T[None]          # (nrep, 1, n) → squeeze
    l1 = l1[:, 0, :]; l2 = l2[:, 0, :]; lg = l1 - l2; lk = np.logaddexp(l1, l2); w1 = 1 / (1 + np.exp(-lg)); w2 = 1 - w1
    E = np.stack([lg, lk], -1)                                                     # (nrep, n, 2)
    J = np.empty((nrep, X.shape[0], 2, 6))
    J[:, :, 0, 0:3] = X[None]; J[:, :, 0, 3:6] = -X[None]
    J[:, :, 1, 0:3] = w1[..., None] * X[None]; J[:, :, 1, 3:6] = w2[..., None] * X[None]
    return E, J


def fit_l2(X, eta, Om, th0, iters=40):
    """最小距離推定(Proposition 1(ii)): θ = (lnA1, E1, B1, lnA2, E2, B2) を、η̂ = (logit φ̂, ln κ̂)(nrep, n, 2)と Ω(nrep, n, 2, 2)から
    Σ_i (η̂_i − η_i(θ))ᵀ Ω_i⁻¹ (η̂_i − η_i(θ)) の最小化で当てる(反復ごとに並列の Gauss–Newton、ステップ半減)。X: (n, 3) = (1, x, h)。"""
    nrep = eta.shape[0]; th = th0.copy(); Oi = np.linalg.inv(Om)
    eta_jac = lambda th: l2_jac(X, th)

    def obj(th):
        E, _ = eta_jac(th); r = eta - E; return np.einsum('rna,rnab,rnb->r', r, Oi, r)

    f0 = obj(th)
    for _ in range(iters):
        E, J = eta_jac(th); r = eta - E
        A = np.einsum('rnak,rnab,rnbl->rkl', J, Oi, J); g = np.einsum('rnak,rnab,rnb->rk', J, Oi, r)
        step = np.linalg.solve(A + 1e-9 * np.eye(6)[None], g[..., None])[..., 0]; lam = np.ones(nrep)
        for _h in range(12):
            f1 = obj(th + lam[:, None] * step); bad = ~(f1 <= f0 + 1e-12); lam = np.where(bad, lam / 2, lam)
            if not bad.any(): break
        th = th + lam[:, None] * step; f0 = obj(th)
    E, J = eta_jac(th); A = np.einsum('rnak,rnab,rnbl->rkl', J, Oi, J); C = np.linalg.inv(A)
    return th, C, f0


def so_bound(f, c, H, C, q):
    """2 次の片側上側限界(Proposition 2)。θ̂ ~ N(θ, C) の滑らかな目標 f(θ) について
         U₂ = f(θ̂) + q·s − ½ tr(H C) + ½ (1 + q²) · cᵀ C H C c / (cᵀ C c),   s² = cᵀ C c,  c = ∇f(θ̂),  H = ∇²f(θ̂)。
       第 3 項は f(θ̂) の 2 次のバイアス(Jensen)、第 4 項は C 計量で勾配方向にある曲率。f が線形なら Wald、
       f が 1 座標の単調関数なら変換した限界 f(θ̂_j + q s_j) の 2 次展開に一致する。配列は反復ごと: f (r,), c (r,p), H (r,p,p), C (r,p,p)。"""
    Cc = np.einsum('rij,rj->ri', C, c); s2 = np.einsum('ri,ri->r', c, Cc)
    trHC = np.einsum('rij,rji->r', H, C); qc = np.einsum('ri,rij,rj->r', Cc, H, Cc) / s2
    return f + q * np.sqrt(s2) - 0.5 * trHC + 0.5 * (1 + q * q) * qc


def g_terms(u):
    """g(v) = ln(1 − e^{−u})、u = e^v: g' と g''(v について)。"""
    e = -np.expm1(-u); b = u * np.exp(-u) / e
    return b, b - u * u * np.exp(-u) / e ** 2


def run(conds, dEa, dB, kind='iso', seed=0, fixed=(0.5, 1, 2, 3, 6), tau95=12.0,
        gen_cv=None, gen_floor=None, gen_sigma_mult=None, gen_model=None, u_rule=4.5):
    """生成側だけを変える引数(当てはめは常に CV・FLOOR の相対誤差 + 床、σ の尺度は推定): gen_cv・gen_floor は生成の誤差の形、
    gen_sigma_mult(T, rh) は条件ごとの σ の倍率、gen_model(T, rh, t) は生成の期待値(N0 単位、真の Q もこれで計算)。
    既定(None)では従来と同じ乱数・同じ計算。設計(isoconversion 格子)と段階 1 の出発値は作業モデル th のまま。
    u_rule: 二段の規則のしきい値(25 °C の u の片側 95 % 下限がこれ以上なら 36 か月値の上限、未満なら頭打ちの上限)。"""
    th = truth(PHI0, tau95, 80, 0.04, dEa, dB); pts = design(th, conds, kind, fixed=fixed)
    rng = np.random.default_rng(seed); sfloor = FLOOR * PHI0
    gcv = CV if gen_cv is None else gen_cv; gsfloor = sfloor if gen_floor is None else gen_floor * PHI0
    gmodel = (lambda T, rh, t: model(th, T, rh, t)) if gen_model is None else gen_model
    X = np.array([[1.0, xT(T) - xT(TREF), rh - RHREF] for T, rh in conds]); x0 = np.array([1.0, xT(T0) - xT(TREF), RH0 - RHREF])
    lnQ = np.log(gmodel(T0, RH0, MONTHS_Q)); n = len(conds)
    cols = {k: [] for k in ('a', 'b', 'vL', 'vk', 'cLk', 'rss', 'ok', 'unid', 'm')}; TS = []
    for T, rh in conds:
        t = np.array([tt for TT, rr, tt in pts if (TT, rr) == (T, rh)]); TS.append(t)
        f = gmodel(T, rh, t); s = gcv * f + gsfloor
        if gen_sigma_mult is not None: s = s * gen_sigma_mult(T, rh)
        Y = f + rng.normal(size=(NREP, len(t))) * s
        k1, k2 = rates(th, T, rh)
        a, b, vL, vk, cLk, rss, ok, unid = fit_stage1(t, Y, sfloor, np.log(k1 / (k1 + k2)), np.log(k1 + k2))
        for k, v in zip(('a', 'b', 'vL', 'vk', 'cLk', 'rss', 'ok', 'unid'), (a, b, vL, vk, cLk, rss, ok, unid)): cols[k].append(v)
        cols['m'].append(len(t))
    a, b, vL, vk, cLk, rss = (np.array(cols[k]).T for k in ('a', 'b', 'vL', 'vk', 'cLk', 'rss'))
    ok = np.array(cols['ok']).all(0) & (a < -1e-9).all(1)            # L̂ < 1(φ̂ < 1)
    unid = np.array(cols['unid']).any(0)
    if ok.sum() < 20:
        return dict(fail=int((~ok).sum()), unid=int(unid.sum()), df=sum(cols['m']) - 2 * n, degenerate=True)
    np.seterr(all='ignore')
    fail, nunid = int((~ok).sum()), int(unid.sum())
    a, b, vL, vk, cLk, rss = (v[ok] for v in (a, b, vL, vk, cLk, rss)); ok = np.ones(len(a), bool)   # 段階 2 は成功した反復だけ
    df = sum(cols['m']) - 2 * n; s2 = rss.sum(1) / df
    ph = np.exp(a)
    # --- N0 既知: logit φ と ln κ の 2 本(本文 §3.1)
    ylog = a - np.log1p(-np.clip(ph, 0, 1 - 1e-12)); Vlog = vL / (1 - ph) ** 2
    bl, Cl, hl, vlog0 = wls_many(X, ylog, Vlog, x0)
    bk, Ck, hk, vk0 = wls_many(X, b, vk, x0)
    eta0 = bl @ x0; f25 = 1 / (1 + np.exp(-eta0)); lnphi25 = np.log(f25)
    u = np.exp(bk @ x0) * MONTHS_Q; g, gpp = g_terms(u)
    cov_lv = (hl * hk * cLk / (1 - ph)).sum(1); cov0 = (1 - f25) * cov_lv          # Cov(logit φ̂25, ln κ̂25) と (7) の交差項
    var_lnQ = (1 - f25) ** 2 * vlog0 + g * g * vk0 + 2 * g * cov0
    lnQh = lnphi25 + np.log(-np.expm1(-u))
    dEa_h = -bl[:, 1]; dB_h = -bl[:, 2]; se_dEa = np.sqrt(Cl[:, 1, 1]); se_dB = np.sqrt(Cl[:, 2, 2])
    z = stats.norm.ppf(0.95); tq = stats.t.ppf(0.95, df); z2 = stats.norm.ppf(0.975); t2 = stats.t.ppf(0.975, df)
    ub_known = lnQh + z * np.sqrt(var_lnQ); ub_est = lnQh + tq * np.sqrt(s2 * var_lnQ)
    # --- 2 次の限界(Proposition 2)、L0 では θ = (logit φ25, ln κ25)、C は 2×2、H = diag(−φ(1−φ), g'')
    c0 = np.stack([1 - f25, g], 1); H0 = np.zeros((len(a), 2, 2)); H0[:, 0, 0] = -f25 * (1 - f25); H0[:, 1, 1] = gpp
    C0 = np.empty((len(a), 2, 2)); C0[:, 0, 0] = vlog0; C0[:, 0, 1] = C0[:, 1, 0] = cov_lv; C0[:, 1, 1] = vk0
    ub_so_known = so_bound(lnQh, c0, H0, C0, z); ub_so = so_bound(lnQh, c0, H0, s2[:, None, None] * C0, tq)
    # --- 推定した共分散の項(Proposition 2 の拡張): Cov_Ω̂(ln ŝ, ln Q̂) = Σ_ik (∂ln s/∂η̂_ik via Ω̂_i)·Cov(η̂_ik, cᵀδθ)。c は固定、微分は (ln L̂, ln κ̂) 座標で中心差分
    s_l0 = np.sqrt(var_lnQ); cov_om0 = np.zeros(len(a)); EPS = 1e-3
    for i in range(n):
        cov_a = c0[:, 0] * hl[:, i] * vL[:, i] / (1 - ph[:, i]) + c0[:, 1] * hk[:, i] * cLk[:, i]     # Cov(â_i, cᵀδθ₀)
        cov_b = c0[:, 0] * hl[:, i] * cLk[:, i] / (1 - ph[:, i]) + c0[:, 1] * hk[:, i] * vk[:, i]      # Cov(b̂_i, cᵀδθ₀)
        for k, covk in ((0, cov_a), (1, cov_b)):
            ls = []
            for sign in (1, -1):
                ap = a.copy(); bp = b.copy(); (ap if k == 0 else bp)[:, i] += sign * EPS
                vLp, vkp, cLkp = vL.copy(), vk.copy(), cLk.copy(); vLp[:, i], vkp[:, i], cLkp[:, i] = stage1_cov(ap[:, i], bp[:, i], TS[i], sfloor)
                php = np.exp(ap)
                _, _, hlp, vlog0p = wls_many(X, ylog, vLp / (1 - php) ** 2, x0); _, _, hkp, vk0p = wls_many(X, b, vkp, x0)
                covp = (hlp * hkp * cLkp / (1 - php)).sum(1)
                ls.append(0.5 * np.log(c0[:, 0] ** 2 * vlog0p + c0[:, 1] ** 2 * vk0p + 2 * c0[:, 0] * c0[:, 1] * covp))
            cov_om0 += (ls[0] - ls[1]) / (2 * EPS) * covk
    ub_so3_known = ub_so_known + z * z * cov_om0; ub_so3 = ub_so + tq * tq * s2 * cov_om0
    # --- L2: 最小距離推定(Proposition 1(ii))。入力は段階 1 の (logit φ̂, ln κ̂) と 2×2 共分散だけ
    eta = np.stack([ylog, b], -1)
    Dv = 1 / (1 - ph); Om = np.empty((len(a), n, 2, 2))
    Om[..., 0, 0] = vL * Dv ** 2; Om[..., 0, 1] = Om[..., 1, 0] = cLk * Dv; Om[..., 1, 1] = vk
    # 出発値: 条件ごとの ln k1 = ln(φ̂ κ̂)、ln k2 = ln((1−φ̂) κ̂) を (1, x, h) に回帰
    lk1 = np.log(ph) + b; lk2 = np.log1p(-ph) + b
    XtX_inv = np.linalg.inv(X.T @ X); th0 = np.concatenate([lk1 @ X @ XtX_inv, lk2 @ X @ XtX_inv], 1)
    th2, C2, fmin = fit_l2(X, eta, Om, th0)
    l1_0 = th2[:, 0:3] @ x0; l2_0 = th2[:, 3:6] @ x0; f25_2 = 1 / (1 + np.exp(-(l1_0 - l2_0))); u2 = np.exp(np.logaddexp(l1_0, l2_0)) * MONTHS_Q
    g2, gpp2 = g_terms(u2); lnQ2 = np.log(f25_2) + np.log(-np.expm1(-u2))
    grad2 = np.concatenate([((1 - f25_2)[:, None] + (g2 * f25_2)[:, None]) * x0[None], (-(1 - f25_2)[:, None] + (g2 * (1 - f25_2))[:, None]) * x0[None]], 1)
    var2 = np.einsum('rk,rkl,rl->r', grad2, C2, grad2)
    dEa2 = th2[:, 4] - th2[:, 1]; gE = np.array([0, -1, 0, 0, 1, 0.]); se_dEa2 = np.sqrt(np.einsum('k,rkl,l->r', gE, C2, gE))
    dB2 = th2[:, 5] - th2[:, 2]; gB = np.array([0, 0, -1, 0, 0, 1.]); se_dB2 = np.sqrt(np.einsum('k,rkl,l->r', gB, C2, gB))
    ub2 = lnQ2 + tq * np.sqrt(s2 * var2)
    # 頭打ちの上限(本文 §3.1、§3.4): ln φ̂25 + t·SE(ln φ̂25)。Q = φ25 (1 − e^{−u}) ≤ φ25 なので、頭打ちの条件によらず保守側
    gradp = np.concatenate([(1 - f25_2)[:, None] * x0[None], -(1 - f25_2)[:, None] * x0[None]], 1)
    ubp = np.log(f25_2) + tq * np.sqrt(s2 * np.einsum('rk,rkl,rl->r', gradp, C2, gradp))
    # 二段の規則: u25 の片側 95 % 下限(ln κ̂25 の 1 次の SE)が u_rule 以上なら 36 か月値の上限、未満なら頭打ちの上限
    gradk = np.concatenate([f25_2[:, None] * x0[None], (1 - f25_2)[:, None] * x0[None]], 1)
    u_lo = u2 * np.exp(-tq * np.sqrt(s2 * np.einsum('rk,rkl,rl->r', gradk, C2, gradk)))
    use_q = u_lo >= u_rule; ubr = np.where(use_q, ub2, ubp)
    # 2 次の限界: θ 空間(6 次元)の Hessian。ln Q = h(ℓ) + g(v)、ℓ = (θ₁ − θ₂)ᵀx0(線形)、v = logaddexp(θ₁ᵀx0, θ₂ᵀx0) + ln 36(凸、曲率 φ(1−φ))
    Jl = np.concatenate([x0, -x0]); xx = np.outer(x0, x0); M = np.block([[xx, -xx], [-xx, xx]])
    Jv = np.concatenate([f25_2[:, None] * x0[None], (1 - f25_2)[:, None] * x0[None]], 1)
    H2 = (-f25_2 * (1 - f25_2))[:, None, None] * np.outer(Jl, Jl)[None] + gpp2[:, None, None] * np.einsum('ri,rj->rij', Jv, Jv) \
        + (g2 * f25_2 * (1 - f25_2))[:, None, None] * M[None]
    ub2_so = so_bound(lnQ2, grad2, H2, s2[:, None, None] * C2, tq)
    # 推定した共分散の項(L2): J, c は θ̂ で固定、Ω̂_i だけを (ln L̂_i, ln κ̂_i) の摂動で動かす。Cov(η̂_i, cᵀδθ) = J_i C₂ c
    _, J2 = l2_jac(X, th2); JCc = np.einsum('rnak,rk->rna', J2, np.einsum('rkl,rl->rk', C2, grad2))     # (nrep, n, 2)、(logit, ln κ) 座標
    cov_om2 = np.zeros(len(a))
    for i in range(n):
        for k in range(2):
            covk = JCc[:, i, k] * ((1 - ph[:, i]) if k == 0 else 1.0)                                       # (ln L, ln κ) 座標へ
            ls = []
            for sign in (1, -1):
                ap = a[:, i] + (sign * EPS if k == 0 else 0); bp = b[:, i] + (sign * EPS if k == 1 else 0)
                vLp, vkp, cLkp = stage1_cov(ap, bp, TS[i], sfloor); Dp = 1 / (1 - np.exp(ap))
                Omp = Om.copy(); Omp[:, i, 0, 0] = vLp * Dp ** 2; Omp[:, i, 0, 1] = Omp[:, i, 1, 0] = cLkp * Dp; Omp[:, i, 1, 1] = vkp
                C2p = np.linalg.inv(np.einsum('rnak,rnab,rnbl->rkl', J2, np.linalg.inv(Omp), J2))
                ls.append(0.5 * np.log(np.einsum('rk,rkl,rl->r', grad2, C2p, grad2)))
            cov_om2 += (ls[0] - ls[1]) / (2 * EPS) * covk
    ub2_so3 = ub2_so + tq * tq * s2 * cov_om2
    ok2 = np.isfinite(lnQ2) & np.isfinite(var2) & (var2 > 0)
    # --- L2 with fitted-value weights (paper-C Proposition 1 の処方): Ω_i を段階 1 の推定値 η̂_i ではなく当てはめ値 η_i(θ̂) で評価し、
    #     θ̂ → Ω(θ̂) → θ̂ を 3 回反復。Ω は段階 1 の閉形式 Fisher(stage1_cov)を当てはめ値の (ln L, ln κ) で評価して logit 尺度へ
    def omega_fitted(th):
        E, _ = l2_jac(X, th); ellf = E[..., 0]; lkf = E[..., 1]; af = -np.log1p(np.exp(-ellf)); Omf = np.empty((len(th), n, 2, 2))
        for i in range(n):
            vLf, vkf, cLkf = stage1_cov(af[:, i], lkf[:, i], TS[i], sfloor); Df = 1 / (1 - np.exp(af[:, i]))
            Omf[:, i, 0, 0] = vLf * Df ** 2; Omf[:, i, 0, 1] = Omf[:, i, 1, 0] = cLkf * Df; Omf[:, i, 1, 1] = vkf
        return Omf
    th4 = th2.copy()
    for _it in range(3):
        Om4 = omega_fitted(th4); th4, C4, _ = fit_l2(X, eta, Om4, th4, iters=20)
    l1_4 = th4[:, 0:3] @ x0; l2_4 = th4[:, 3:6] @ x0; f25_4 = 1 / (1 + np.exp(-(l1_4 - l2_4))); u4 = np.exp(np.logaddexp(l1_4, l2_4)) * MONTHS_Q
    g4, _ = g_terms(u4); lnQ4 = np.log(f25_4) + np.log(-np.expm1(-u4))
    grad4 = np.concatenate([((1 - f25_4) + g4 * f25_4)[:, None] * x0[None], (-(1 - f25_4) + g4 * (1 - f25_4))[:, None] * x0[None]], 1)
    var4 = np.einsum('rk,rkl,rl->r', grad4, C4, grad4); ub4 = lnQ4 + tq * np.sqrt(s2 * var4)
    dEa4 = th4[:, 4] - th4[:, 1]; se_dEa4 = np.sqrt(np.einsum('k,rkl,l->r', gE, C4, gE))
    dB4 = th4[:, 5] - th4[:, 2]; se_dB4 = np.sqrt(np.einsum('k,rkl,l->r', gB, C4, gB))
    ok4 = np.isfinite(lnQ4) & np.isfinite(var4) & (var4 > 0)
    # --- N0 未知: ln L の外挿(§4.2)と傾きの検定(§4.1)
    bL, CL, hL, vL0 = wls_many(X, a, vL, x0)
    lnL25 = bL @ x0; ub_n0 = lnL25 + tq * np.sqrt(s2 * vL0)     # §4.2: the bound on the plateau (rate left out), which the 36-month level cannot exceed
    rej_n0 = np.abs(bL[:, 1]) > t2 * np.sqrt(s2 * CL[:, 1, 1])
    # --- 業界慣行: 25/60 に最も近い条件の頭打ちを流用
    j = min(range(n), key=lambda i: (conds[i][0], abs(conds[i][1] - RH0)))
    borrowed = a[:, j]
    m = ok
    return dict(
        fail=fail, unid=nunid, df=df, degenerate=False,
        cov_known=np.mean(ub_known[m] >= lnQ), cov_est=np.mean(ub_est[m] >= lnQ), cov_n0=np.mean(ub_n0[m] >= lnQ),
        cov_so_known=np.mean(ub_so_known[m] >= lnQ), cov_so=np.mean(ub_so[m] >= lnQ), so_ratio=np.exp(np.median(ub_so[m] - lnQ)),
        so_shift=np.median(ub_so[m] - ub_est[m]),
        cov_so3_known=np.mean(ub_so3_known[m] >= lnQ), cov_so3=np.mean(ub_so3[m] >= lnQ), so3_ratio=np.exp(np.median(ub_so3[m] - lnQ)),
        so3_shift=np.median(ub_so3[m] - ub_so[m]), cov_om=np.median(cov_om0[m]),
        ub_ratio=np.exp(np.median(ub_est[m] - lnQ)), med_bias=np.median(lnQh[m] - lnQ),
        sd_lnQ=np.std(lnQh[m], ddof=1), se_lnQ=np.median(np.sqrt(var_lnQ[m])),
        cov_dEa=np.mean(np.abs(dEa_h[m] - dEa) <= t2 * np.sqrt(s2[m]) * se_dEa[m]),
        cov_dB=np.mean(np.abs(dB_h[m] - dB) <= t2 * np.sqrt(s2[m]) * se_dB[m]),
        rej=np.mean(np.abs(dEa_h[m]) > t2 * np.sqrt(s2[m]) * se_dEa[m]), rej_n0=np.mean(rej_n0[m]),
        sd_dEa=np.std(dEa_h[m], ddof=1), se_dEa=np.median(se_dEa[m]),
        n0_bias=np.median(lnL25[m] + np.log(-np.expm1(-u[m])) - lnQ),
        borrow_bias=np.median(borrowed[m] - lnQ), borrow_cons=np.mean(borrowed[m] >= lnQ), borrow_cond=conds[j],
        l2_fail=int((~ok2).sum()), l2_cov=np.mean(ub2[ok2] >= lnQ), l2_bias=np.median(lnQ2[ok2] - lnQ), l2_sd=np.std(lnQ2[ok2], ddof=1),
        l2_cov_so=np.mean(ub2_so[ok2] >= lnQ), l2_so_ratio=np.exp(np.median(ub2_so[ok2] - lnQ)), l2_so_shift=np.median(ub2_so[ok2] - ub2[ok2]),
        l4_fail=int((~ok4).sum()), l4_cov=np.mean(ub4[ok4] >= lnQ), l4_ratio=np.exp(np.median(ub4[ok4] - lnQ)), l4_bias=np.median(lnQ4[ok4] - lnQ),
        l4_sd=np.std(lnQ4[ok4], ddof=1), l4_se=np.median(np.sqrt(var4[ok4])),
        l4_cov_dEa=np.mean(np.abs(dEa4[ok4] - dEa) <= t2 * np.sqrt(s2[ok4]) * se_dEa4[ok4]), l4_cov_dB=np.mean(np.abs(dB4[ok4] - dB) <= t2 * np.sqrt(s2[ok4]) * se_dB4[ok4]),
        l4_sd_dEa=np.std(dEa4[ok4], ddof=1), l4_se_dEa=np.median(se_dEa4[ok4]), l4_rej=np.mean(np.abs(dEa4[ok4]) > t2 * np.sqrt(s2[ok4]) * se_dEa4[ok4]),
        l4_corr=np.corrcoef(np.log(var4[ok4]), lnQ4[ok4])[0, 1], l2_corr=np.corrcoef(np.log(var2[ok2]), lnQ2[ok2])[0, 1],
        l2_cov_so3=np.mean(ub2_so3[ok2] >= lnQ), l2_so3_ratio=np.exp(np.median(ub2_so3[ok2] - lnQ)), l2_so3_shift=np.median(ub2_so3[ok2] - ub2_so[ok2]), l2_cov_om=np.median(cov_om2[ok2]),
        l2_se=np.median(np.sqrt(var2[ok2])), l2_cov_dEa=np.mean(np.abs(dEa2[ok2] - dEa) <= t2 * np.sqrt(s2[ok2]) * se_dEa2[ok2]),
        l2_cov_dB=np.mean(np.abs(dB2[ok2] - dB) <= t2 * np.sqrt(s2[ok2]) * se_dB2[ok2]),
        l2_rej=np.mean(np.abs(dEa2[ok2]) > t2 * np.sqrt(s2[ok2]) * se_dEa2[ok2]), l2_sd_dEa=np.std(dEa2[ok2], ddof=1), l2_se_dEa=np.median(se_dEa2[ok2]),
        l2_ub_ratio=np.exp(np.median(ub2[ok2] - lnQ)),
        l2p_cov=np.mean(ubp[ok2] >= lnQ), l2p_ratio=np.exp(np.median(ubp[ok2] - lnQ)),
        rule_cov=np.mean(ubr[ok2] >= lnQ), rule_ratio=np.exp(np.median(ubr[ok2] - lnQ)), rule_useq=np.mean(use_q[ok2]))


SCEN = ((0, 0), (20, 0), (-20, 0), (0, -0.01), (20, 0.02), (20, -0.02))
DESIGNS = [('ICH-2x2 40/60 40/75 60/60 60/75', 'iso'), ('ASAP-5 50/75 60/40 70/5 70/75 80/40', 'iso'), ('ASAP-5 + 40/75', 'iso'),
           ('3x2 40/50/60 × 40/75', 'iso'), ('4x2 40/50/60/70 × 40/75', 'iso'), ('ICH-2x2 40/60 40/75 60/60 60/75', 'fixed')]
DESIGNS = [(d, k, 12.0) for d, k in DESIGNS] + [('ICH-2x2 40/60 40/75 60/60 60/75', 'iso', 36.0), ('ICH-2x2 40/60 40/75 60/60 60/75', 'fixed', 36.0)]

if __name__ == "__main__":
    print(f"=== Coverage of the two-stage estimator, {NREP} replicates per cell; cv {CV}, floor {FLOOR}·φ(25/60), φ(25/60) {PHI0}, "
          f"τ95(25/60) 12 mo, Ea1 80, B1 0.04; target ln Q = ln P(25 °C/60 %RH, 36 mo)/N0 ===")
    print("iso = 0.5/1/2/3/4/6 τ at each condition; fixed = 0.5/1/2/3/6 months at every condition")
    print("UB = one-sided 95 % upper bound on ln Q (known σ: normal; estimated σ: pooled Stage 1 residual scale, t on df)")
    print("Each cell: first line = separate-regression second stage (L0, Sections 3.1–3.2); second line = minimum-distance second stage (L2, Proposition 1(ii)) on the same replicates")
    print("UB = first-order (Wald) bound ln Q̂ + q·SE; UB2 = second-order bound with C taken as known, ln Q̂ + q·SE − ½tr(HC) + ½(1+q²)·cᵀCHCc/(cᵀCc) (same q, same C)")
    print("L2 fitted-value weights: Ω_i evaluated at the fitted η_i(θ̂) instead of the Stage 1 estimates η̂_i, iterated 3 times (the remedy of paper-C Proposition 1); first-order bound UB")
    print("UB3 = UB2 + q²·Cov_Ω̂(ln ŝ, ln Q̂): the term for a covariance estimated from the Stage 1 estimates (estimated C); Cov_Ω̂ = Σ (∂ln ŝ/∂η̂ via Ω̂)·Cov(η̂, cᵀδθ), closed form")
    print("cover UB: N0 known (known σ / est σ), N0 unknown (ln L extrapolation, est σ) | cover UB2 (known σ / est σ), UB2/Q median, median(UB2 − UB) | UB/Q median | bias = median(ln Q̂ − ln Q), SD vs median SE |"
          " ΔEa, ΔB 95 % Wald cover | reject ΔEa=0 at 5 % (N0 known / unknown) | borrowed plateau: median bias, P(≥ Q)")
    seed = 11
    for name, kind, tau in DESIGNS:
        conds = DES[name]; print(f"\n-- {name} [{kind}]" + ("" if tau == 12 else f"  (sensitivity: τ95(25/60) = {tau:.0f} mo)"))
        for dEa, dB in SCEN:
            seed += 1
            r = run(conds, dEa, dB, kind, seed, tau95=tau)
            if r['degenerate']:
                print(f"dEa {dEa:+3d} dB {dB:+.2f} | fail {r['fail']:4d} (κ unidentified {r['unid']}) — Stage 1 fails in almost every replicate; no coverage"); continue
            print(f"dEa {dEa:+3d} dB {dB:+.2f} | fail {r['fail']:4d} (κ unid {r['unid']:4d}) df {r['df']:2d} | cover UB {r['cov_known']:.3f}/{r['cov_est']:.3f}  N0-unk {r['cov_n0']:.3f}"
                  f" | UB2 {r['cov_so_known']:.3f}/{r['cov_so']:.3f} UB2/Q {r['so_ratio']:.2f} shift {r['so_shift']:+.3f}"
                  f" | UB3 {r['cov_so3_known']:.3f}/{r['cov_so3']:.3f} UB3/Q {r['so3_ratio']:.2f} shift {r['so3_shift']:+.3f} (Cov_Ω̂ {r['cov_om']:+.4f})"
                  f" | UB/Q {r['ub_ratio']:.2f} | bias {r['med_bias']:+.3f} SD {r['sd_lnQ']:.3f} SE {r['se_lnQ']:.3f}"
                  f" | ΔEa cov {r['cov_dEa']:.3f} (SD {r['sd_dEa']:4.1f} SE {r['se_dEa']:4.1f}) ΔB cov {r['cov_dB']:.3f}"
                  f" | reject {r['rej']:.3f}/{r['rej_n0']:.3f} | N0-unk bias {r['n0_bias']:+.3f}"
                  f" | borrow {r['borrow_cond'][0]}/{r['borrow_cond'][1]} bias {r['borrow_bias']:+.2f} P(≥Q) {r['borrow_cons']:.2f}")
            print(f"        L2 minimum-distance | fail {r['l2_fail']:4d} | cover UB {r['l2_cov']:.3f} | UB2 {r['l2_cov_so']:.3f} UB2/Q {r['l2_so_ratio']:.2f} shift {r['l2_so_shift']:+.3f}"
                  f" | UB3 {r['l2_cov_so3']:.3f} UB3/Q {r['l2_so3_ratio']:.2f} shift {r['l2_so3_shift']:+.3f} (Cov_Ω̂ {r['l2_cov_om']:+.4f})"
                  f" | UB/Q {r['l2_ub_ratio']:.2f} | bias {r['l2_bias']:+.3f} SD {r['l2_sd']:.3f} SE {r['l2_se']:.3f}"
                  f" | ΔEa cov {r['l2_cov_dEa']:.3f} (SD {r['l2_sd_dEa']:4.1f} SE {r['l2_se_dEa']:4.1f}) ΔB cov {r['l2_cov_dB']:.3f} | reject {r['l2_rej']:.3f}")
            print(f"        L2 fitted-value weights | fail {r['l4_fail']:4d} | cover UB {r['l4_cov']:.3f} | UB/Q {r['l4_ratio']:.2f} | bias {r['l4_bias']:+.3f} SD {r['l4_sd']:.3f} SE {r['l4_se']:.3f}"
                  f" | ΔEa cov {r['l4_cov_dEa']:.3f} (SD {r['l4_sd_dEa']:4.1f} SE {r['l4_se_dEa']:4.1f}) ΔB cov {r['l4_cov_dB']:.3f} | reject {r['l4_rej']:.3f}"
                  f" | corr(ln SE², ln Q̂): observed weights {r['l2_corr']:+.3f}, fitted {r['l4_corr']:+.3f}")
    print("\n-- sweep: ICH-2x2 [iso], τ95(25/60) = 12–48 mo, u = κ25·36 = 108/τ95 (36 months at plateau ⇔ u large)")
    for tau in (12.0, 18.0, 24.0, 30.0, 36.0, 48.0):
        for dEa, dB in ((0, 0), (20, 0), (-20, 0)):
            seed += 1
            r = run(DES['ICH-2x2 40/60 40/75 60/60 60/75'], dEa, dB, 'iso', seed, tau95=tau)
            print(f"τ95 {tau:4.0f} u {108 / tau:4.1f} dEa {dEa:+3d} | fail {r['fail']:4d} | cover UB {r['cov_known']:.3f}/{r['cov_est']:.3f}  UB2 {r['cov_so_known']:.3f}/{r['cov_so']:.3f} (shift {r['so_shift']:+.3f})"
                  f"  UB3 {r['cov_so3_known']:.3f}/{r['cov_so3']:.3f} (shift {r['so3_shift']:+.3f})  N0-unk {r['cov_n0']:.3f}"
                  f" | bias {r['med_bias']:+.3f} SD {r['sd_lnQ']:.3f} SE {r['se_lnQ']:.3f}"
                  f" | L2: cover UB {r['l2_cov']:.3f} UB2 {r['l2_cov_so']:.3f} (shift {r['l2_so_shift']:+.3f}) UB3 {r['l2_cov_so3']:.3f} (shift {r['l2_so3_shift']:+.3f}) bias {r['l2_bias']:+.3f} SD {r['l2_sd']:.3f} SE {r['l2_se']:.3f}"
                  f" | L2 fitted weights: cover UB {r['l4_cov']:.3f} bias {r['l4_bias']:+.3f} SD {r['l4_sd']:.3f} SE {r['l4_se']:.3f}")
    print("\nMonte Carlo SE of a coverage near 0.95 with 4000 replicates: 0.0034")

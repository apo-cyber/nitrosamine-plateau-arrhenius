"""Moser et al. 2023 の 2 温度データ(Ashworth 2026 Table 2、4-フェニルピペリジン塩酸塩 10 % 担持、湿式造粒)に閉形式を当てる。

データは「亜硝酸を制限反応物とした % ニトロソ化」= P/N0 × 100(N0 は既知として扱える)。t = 0 は造粒中の 0.9 %(同表の脚注)。
モデル: P(t) = P0 + L (1 - e^{-κ t})、φ = L / (100 - P0)(保存開始時に残る亜硝酸に対する割合)。時間は週。
雑音: 相対 cv(P - P0 について)。40 °C の 4 週と 13 週がともに頭打ちなら差は雑音 → cv を 3 対から推定(自由度 3)。
0.1 % 担持(C6–C10)は保存中の生成が造粒時の 0.9 % と区別できない(0.7–2.2 %)ので使わない。
温度の表記: Ashworth 2026(Table 1・2、Fig. 2)は 40 °C、CRCG 2023-11 スライドは 45 °C → §E で 45 °C の感度を出す。
**10-09 一次資料 Moser 2023 Table 4・Methods で 40 °C と確定**(数値 5 条件 × 2 時点も一致、各値は 2 試料の平均)。45 °C の節は参考に残す。
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy import stats

R = 8.314e-3
def xT(T): return -1.0 / (R * (T + 273.15))
P0 = 0.9
T_WK = np.array([4.0, 13.0])
DATA = {(30, 10): (9.6, 18.5), (30, 75): (14.1, 23.7), (40, 10): (24.1, 19.1), (40, 40): (26.7, 22.6), (40, 75): (32.5, 37.7)}
Z = stats.norm.ppf(0.95)


def logit(p): return np.log(p / (1 - p))


def noise_cv(data, hot=40):
    d = [np.log(data[k][1] - P0) - np.log(data[k][0] - P0) for k in data if k[0] == hot]
    return np.sqrt(np.mean(np.square(d)) / 2), np.array(d)


def two_point(y):
    """y = (P(4) - P0, P(13) - P0)。2 点 2 パラメータのちょうど解。"""
    r = y[1] / y[0]
    kap = brentq(lambda k: (1 - np.exp(-13 * k)) / (1 - np.exp(-4 * k)) - r, 1e-6, 20)
    return y[0] / (1 - np.exp(-4 * kap)), kap


def fisher_full(L, kap, cv):
    """(ln L, ln κ) の 2×2 Fisher(相対雑音、σ = cv·f)の逆: Var(ln L), Var(ln κ), Cov。本文 §3.1、床なし。"""
    m = kap * T_WK; a = 1 - np.exp(-m); b = m * np.exp(-m); w = 1 / (cv * a) ** 2   # f = L a なので σ/f = cv
    ILL = np.sum(w * a * a); Ikk = np.sum(w * b * b); ILk = np.sum(w * a * b); D = ILL * Ikk - ILk ** 2
    return Ikk / D, ILL / D, -ILk / D


def fisher_lnL(L, kap, cv):
    vL, vk, cLk = fisher_full(L, kap, cv); return vL, None


def profile_lnL(y, cv, Lgrid):
    """ln L を固定して κ を最適化した偏差(相対雑音、σ = cv × 当てはめ値)。"""
    out = []
    for L in Lgrid:
        def dev(lk):
            f = L * (1 - np.exp(-np.exp(lk) * T_WK)); return np.sum(((y - f) / (cv * f)) ** 2)
        res = minimize_scalar(dev, bounds=(-12, 4), method='bounded'); out.append(res.fun)
    return np.array(out)


UPPER = {}
ST1 = {}


def section_f(cv, hot, label=""):
    """F. §3 に揃えた解析: 最小距離の段階 2 と Proposition 2 の 2 次限界(推定共分散の項つき)。
    識別: logit φ = a − ΔEa x − ΔB h の 3 係数は 5 条件から出る。ln κ は 30 °C の 2 条件だけなので ln κ + ln φ = ln A₁ + E₁x + B₁h の
    E₁ は識別されず、速度部分は飽和して(2 観測・2 パラメータ)プロファイルすると周辺分散の重み付き回帰に帰着する(Zellner 型)。
    目標: ln φ(25 °C / 60 % RH)。36 か月値は N₀ φ₂₅ (1 − e^{−u}) ≤ N₀ φ₂₅ なので、速度が識別できなくても上側限界になる。"""
    conds = list(DATA.keys()); n = len(conds); N0 = 100 - P0
    x25 = xT(25); Zm = np.array([[1.0, (xT(hot) if T == 40 else xT(T)) - x25, rh - 60.0] for T, rh in conds])
    # 段階 1 → logit 尺度(Ω̂_i は推定値の関数: 30 °C は κ̂ を通して、全条件は (1 − φ̂)² を通して)
    def omega(st, scale=1.0):
        """条件ごとの (Var(logit φ̂), Cov(logit φ̂, ln κ̂)) と φ̂。scale は 30 °C の SE(ln L) の倍率(感度用)。"""
        L, kap, vL, vk, cLk = st; f = L / N0; D = 1 / (1 - f)
        if kap is None: return f, vL * D ** 2, 0.0
        return f, vL * scale ** 2 * D ** 2, cLk * scale * D
    def fit(states, scale30=1.0):
        fs, Vl, Cl = zip(*[omega(states[k], scale30 if k[0] == 30 else 1.0) for k in conds])
        fs = np.array(fs); Vl = np.array(Vl); Cl = np.array(Cl); y = logit(fs); W = 1 / Vl
        C = np.linalg.inv(Zm.T @ (W[:, None] * Zm)); beta = C @ Zm.T @ (W * y); hvec = W * (Zm @ C[:, 0])   # hat vector of ℓ̂25
        rss = np.sum(W * (y - Zm @ beta) ** 2)
        return beta, C, hvec, fs, Vl, Cl, rss
    beta, C, hvec, fs, Vl, Cl, rss = fit(ST1)
    dEa, se_dEa = -beta[1], np.sqrt(C[1, 1]); dB, se_dB = -beta[2], np.sqrt(C[2, 2])
    ell25 = beta[0]; se25 = np.sqrt(C[0, 0]); f25 = 1 / (1 + np.exp(-ell25))
    print(f"\nF. Aligned with Section 3{label}: minimum-distance second stage (reduces to the weighted regression of the five logits; the rate line is saturated"
          f" at 30 °C and its temperature slope is not identified) and the second-order bound")
    print(f"  ΔEa = {dEa:+.1f} ± {se_dEa:.1f} kJ/mol, ΔB = {dB:+.4f} ± {se_dB:.4f} per %RH (joint fit, 2 residual df, weighted RSS {rss:.2f} vs χ²₂);"
          f" logit φ(25/60) = {ell25:+.3f} ± {se25:.3f} → φ̂(25/60) = {f25:.3f} = {f25 * N0:.1f} % of the nitrite (plateau at storage)")
    # Proposition 2: θ = β (3), f = ln φ25 = h(β₀) — 1 座標の凹関数。C 既知の項 + 推定共分散の項
    def bound(q, beta, C, hvec, fs, Vl, Cl, states, scale30=1.0):
        e0 = np.array([1.0, 0, 0]); f25 = 1 / (1 + np.exp(-beta[0])); c = (1 - f25) * e0; H = -f25 * (1 - f25) * np.outer(e0, e0)
        Cc = C @ c; s2 = c @ Cc; s = np.sqrt(s2); q_c = Cc @ H @ Cc / s2; trHC = np.trace(H @ C)
        U1 = np.log(f25) + q * s; U2 = U1 - 0.5 * trHC + 0.5 * (1 + q * q) * q_c
        Uexact = -np.log1p(np.exp(-(beta[0] + q * np.sqrt(C[0, 0]))))            # h(ℓ̂ + q SE): 1 座標なら厳密な変換限界
        # 推定共分散の項: Cov_Ω̂ = Σ_i (∂ln ŝ/∂η̂_i via Ω̂_i)·Cov(η̂_i, cᵀδθ)、η̂_i = (ln L̂_i, ln κ̂_i)(ln L 座標)、c・Z 固定
        cov_om = 0.0; eps = 1e-3
        for i, k in enumerate(conds):
            L, kap, vL, vk, cLk = states[k]; fi = L / N0
            cov_a = (1 - f25) * hvec[i] * Vl[i] * (1 - fi)                     # Cov(ln L̂_i, ℓ̂25): Cov(ln L̂, logit) = Var(ln L)/(1−φ) = Vl (1−φ)
            cov_b = (1 - f25) * hvec[i] * Cl[i] if kap is not None else 0.0   # Cov(ln κ̂_i, ℓ̂25)
            for which, covk in (('a', cov_a), ('b', cov_b)):
                if which == 'b' and kap is None: continue
                ls = []
                for sign in (1, -1):
                    st = dict(states)
                    if which == 'a':
                        Lp = L * np.exp(sign * eps); st[k] = (Lp, kap, vL, vk, cLk)
                    else:
                        kp = kap * np.exp(sign * eps); vLp, vkp, cLkp = fisher_full(L, kp, cv); st[k] = (L, kp, vLp, vkp, cLkp)
                    _, Cp, _, _, _, _, _ = fit(st, scale30)
                    ls.append(0.5 * np.log((1 - f25) ** 2 * Cp[0, 0]))
                cov_om += (ls[0] - ls[1]) / (2 * eps) * covk
        U3 = U2 + q * q * cov_om
        return U1, U2, Uexact, U3, cov_om, s
    print(f"  Stage 1 at 30 °C: SE(ln κ̂) = {np.sqrt(ST1[(30, 10)][3]):.2f} (RH 10), {np.sqrt(ST1[(30, 75)][3]):.2f} (RH 75); corr(ln L̂, ln κ̂) = "
          f"{ST1[(30, 10)][4] / np.sqrt(ST1[(30, 10)][2] * ST1[(30, 10)][3]):+.2f}, {ST1[(30, 75)][4] / np.sqrt(ST1[(30, 75)][2] * ST1[(30, 75)][3]):+.2f}; hat weights of ℓ̂25: "
          + ", ".join(f"{T}/{rh} {h:+.2f}" for (T, rh), h in zip(conds, hvec)))
    for qname, q in (("t on the 3 df of cv", stats.t.ppf(0.95, 3)), ("z", Z)):
        U1, U2, Uex, U3, cov_om, s = bound(q, beta, C, hvec, fs, Vl, Cl, ST1)
        valid = q * q * abs(cov_om) < 0.5 * s
        print(f"  one-sided 95 % upper bound on φ(25/60), {qname} = {q:.3f}: SE(ln φ̂25) {s:.3f} | first-order {np.exp(U1):.3f} ({np.exp(U1) * N0:.1f} %) |"
              f" second-order, C taken as known {np.exp(U2):.3f} ({np.exp(U2) * N0:.1f} %; transformed bound h(ℓ̂ + q SE) {np.exp(Uex):.3f}) |"
              f" estimated-covariance term q²·Cov_Ω̂ = {q * q * cov_om:+.3f} in ln φ (Cov_Ω̂ {cov_om:+.4f}) → {np.exp(U3):.3f} ({np.exp(U3) * N0:.1f} %)"
              + ("" if valid else " — NOT USABLE: the term exceeds half the standard error, the first-order expansion in the errors of Ω̂ does not hold"))
    print(f"  reading: the 36-month level at 25 °C / 60 % RH is at most this fraction of the initial nitrite whatever the rate; borrowed plateaus for comparison:"
          f" 40/75 {ST1[(40, 75)][0]:.1f} %, 30/75 (two-point, short of its plateau) {ST1[(30, 75)][0]:.1f} %")
    # 感度: 30 °C の段階 1 は正規近似が悪い(プロファイル上限 59 / 44.7 %)。SE(ln L) をプロファイル上限から逆算した値に置き換える
    sc = {}
    for k in ((30, 10), (30, 75)):
        L = ST1[k][0]; se_prof = (np.log(UPPER[k]) - np.log(L)) / Z; sc[k] = se_prof / np.sqrt(ST1[k][2])
    scale = max(sc.values())
    beta2, C2, hvec2, fs2, Vl2, Cl2, rss2 = fit(ST1, scale)
    q = stats.t.ppf(0.95, 3); U1, U2, Uex, U3, cov_om, s = bound(q, beta2, C2, hvec2, fs2, Vl2, Cl2, ST1, scale)
    print(f"  sensitivity, 30 °C SE(ln L) inflated to match the profile upper limits (×{sc[(30, 10)]:.2f} at RH 10, ×{sc[(30, 75)]:.2f} at RH 75; both ×{scale:.2f}):"
          f" ΔEa = {-beta2[1]:+.1f} ± {np.sqrt(C2[1, 1]):.1f}, φ̂(25/60) = {1 / (1 + np.exp(-beta2[0])):.3f}, second-order bound with C taken as known {np.exp(U2):.3f} ({np.exp(U2) * N0:.1f} %)")
    print("  reading: the two-point fits at 30 °C determine κ̂ only to SE(ln κ̂) = 0.4–0.5 with corr(ln L̂, ln κ̂) ≈ −0.9, and Var(ln L̂) evaluated at κ̂ moves with it, so the Ω̂ of the 30 °C conditions is not a small perturbation (q²·Cov_Ω̂ exceeds the standard error) and"
          " the estimated-covariance term of the second-order bound is outside its range; what remains is the bound with C taken as known, resting on the normal approximation at 30 °C,"
          " and the upper side of ΔEa bounded only through the model (Section C). A 30 °C series run to its plateau removes both (Section D). This is the design lesson of Section 3.3, not a property of the estimator.")


def main(hot=40):
    cv, d = noise_cv(DATA)
    print(f"=== Moser 2023 / Ashworth 2026 Table 2, 10 % drug load, wet granulation; hot temperature taken as {hot} °C ===")
    print(f"A. noise: ln(P13 - P0) - ln(P4 - P0) at the hot temperature = {np.round(d, 3)} -> cv = {cv:.3f} (df 3)."
          f" NB two of three pairs fall (-0.24, -0.17): noise, or loss of product (model assumes none) -> check in Moser 2023")
    rows = {}
    print("\nB. Stage 1")
    for (T, rh), (p4, p13) in DATA.items():
        y = np.array([p4, p13]) - P0
        if T == 40:
            L = np.exp(np.mean(np.log(y))); vL = cv ** 2 / 2; ST1[(T, rh)] = (L, None, vL, None, None)
            rows[(T, rh)] = (L, vL, 'plateau only: κ not identified (both points on the plateau), L = geometric mean, Var(ln L) = cv²/2')
        else:
            L, kap = two_point(y); vL, vk, cLk = fisher_full(L, kap, cv); ST1[(T, rh)] = (L, kap, vL, vk, cLk)
            Lg = np.exp(np.linspace(np.log(y[1]), np.log(2000), 400)); prof = profile_lnL(y, cv, Lg)
            up = Lg[prof <= stats.chi2.ppf(0.90, 1)]; Lup = up.max() if len(up) else np.nan
            unbounded = prof[-1] <= stats.chi2.ppf(0.90, 1)
            UPPER[(T, rh)] = Lup
            rows[(T, rh)] = (L, vL, f'two-point fit: κ = {kap:.3f}/wk (τ95 {3 / kap:.0f} wk), m = κt = {kap * 4:.2f}, {kap * 13:.2f};'
                                    f' profile one-sided 95 % upper limit on L: {"none (deviance at L = 2000 % is %.2f < 2.71)" % prof[-1] if unbounded else "%.1f %%" % Lup};'
                                    f' hard lower limit L >= P13 - P0 = {y[1]:.1f} %')
        L, vL, note = rows[(T, rh)]
        print(f"  {T}/{rh:2d}: L = {L:5.1f} %, SE(ln L) = {np.sqrt(vL):.3f} | {note}")
    print("\nC. Stage 2: logit φ = a - ΔEa x - ΔB h,  φ = L / (100 - P0)")
    dx = xT(30) - xT(hot)
    ests = []
    for rh in (10, 75):
        (L3, v3, _), (L4, v4, _) = rows[(30, rh)], rows[(40, rh)]   # 表のキーは 40、x には hot を使う
        f3, f4 = L3 / (100 - P0), L4 / (100 - P0)
        dEa = -(logit(f3) - logit(f4)) / dx
        se = np.sqrt(v3 / (1 - f3) ** 2 + v4 / (1 - f4) ** 2) / abs(dx)
        # 片側: 30 °C の 13 週値は頭打ちの下限 -> φ30 の下限 -> ΔEa の下限(ΔEa の上限は 30 °C が頭打ち前なので出ない)
        y13 = DATA[(30, rh)][1] - P0; f3lo = y13 / (100 - P0)
        dEa_lo_pt = -(logit(f3lo) - logit(f4)) / dx
        se_lo = np.sqrt(cv ** 2 / (1 - f3lo) ** 2 + v4 / (1 - f4) ** 2) / abs(dx)
        ests.append((dEa_lo_pt, se_lo, dEa, se))
        # 上限: 30 °C の頭打ちのプロファイル上限(2 点の曲がりとモデル形に依る)と 40 °C の頭打ちの下側(1.645 SE)
        f3hi = UPPER[(30, rh)] / (100 - P0); f4lo = np.exp(np.log(L4) - Z * np.sqrt(v4)) / (100 - P0)
        dEa_hi = -(logit(f3hi) - logit(f4lo)) / dx
        print(f"  RH {rh:2d}: upper bound on ΔEa from the profile upper limit on L(30) and the lower 95 % limit on L({hot}): {dEa_hi:+.0f} kJ/mol"
              " (rests on the curvature between the two 30 °C points and on the model; the lower bound needs only that P rises monotonically)")
        print(f"  RH {rh:2d}: two-point Stage 1 -> ΔEa = {dEa:+6.1f} ± {se:5.1f} kJ/mol (Wald 95 % {dEa - 1.96 * se:+.0f} to {dEa + 1.96 * se:+.0f})"
              f" | from the 13-week lower limit: ΔEa >= {dEa_lo_pt:+.1f} (SE {se_lo:.1f}), one-sided 95 % lower bound {dEa_lo_pt - Z * se_lo:+.1f}")
    w = np.array([1 / e[1] ** 2 for e in ests]); m = np.sum(w * np.array([e[0] for e in ests])) / w.sum(); s = 1 / np.sqrt(w.sum())
    print(f"  pooled over RH (common ΔEa): lower-limit route ΔEa >= {m:+.1f} (SE {s:.1f}), one-sided 95 % lower bound {m - Z * s:+.1f} kJ/mol;"
          " the upper side (the direction in which the accelerated plateau understates the long-term one) is bounded only through the model, see the lines above")
    wv = np.array([1 / e[3] ** 2 for e in ests]); mv = np.sum(wv * np.array([e[2] for e in ests])) / wv.sum(); sv = 1 / np.sqrt(wv.sum())
    print(f"  pooled two-point route: ΔEa = {mv:+.1f} ± {sv:.1f} (Wald; resting on two-point fits with m = 0.5-2.4, see B)")
    # ΔB at the hot temperature (three humidities, plateau)
    hs = np.array([10, 40, 75.]); lg = np.array([logit(rows[(40, h)][0] / (100 - P0)) for h in (10, 40, 75)])
    vg = np.array([rows[(40, h)][1] / (1 - rows[(40, h)][0] / (100 - P0)) ** 2 for h in (10, 40, 75)])
    W = 1 / vg; hb = np.sum(W * hs) / W.sum(); Shh = np.sum(W * (hs - hb) ** 2); slope = np.sum(W * (hs - hb) * lg) / Shh
    print(f"  ΔB from the three {hot} °C plateaus: logit slope {slope:+.4f} per %RH -> ΔB = {-slope:+.4f} ± {1 / np.sqrt(Shh):.4f} per %RH")
    print("\nD. The same study run to the plateau at 30 °C (same cv, φ = 0.25):")
    Sx = abs(dx) / np.sqrt(2)
    se2 = np.sqrt(2 * (cv / np.sqrt(2) / 0.75) ** 2) / abs(dx)
    print(f"  same two time points per condition, both on the plateau at 30 °C as at {hot} °C (Var(ln L) = cv²/2): SE(ΔEa) = {se2:.1f} kJ/mol per humidity, {se2 / np.sqrt(2):.1f} pooled")
    print("  isoconversion grid of six points (closed form (8), c_L = 0.626):")
    for n_rh, lab in ((1, 'one humidity'), (2, 'two humidities pooled')):
        print(f"  30 + {hot} °C, {lab}: SE(ΔEa) = {0.626 * cv / (0.75 * Sx) / np.sqrt(n_rh):.1f} kJ/mol")
    x3 = np.array([xT(30), xT(hot), xT(hot + 10)]); Sx3 = np.sqrt(np.sum((x3 - x3.mean()) ** 2))
    print(f"  30 / {hot} / {hot + 10} °C, two humidities pooled: SE(ΔEa) = {0.626 * cv / (0.75 * Sx3) / np.sqrt(2):.1f} kJ/mol")
    section_f(cv, hot, "" if hot == 40 else f" (hot temperature {hot} °C)")
    return cv


def sensitivity_n0(hot=40):
    """G. N₀ は実測でなく Lhasa データベースの平均から計算した値(Moser 2023 Table 4 の注)。N₀ を s 倍すると % 変換は 1/s 倍。
    段階 1・2 を F と同じ形(30 °C は 2 点のちょうど解、40 °C は幾何平均、logit の重み付き回帰)で計算し直す。"""
    print(f"\nG. sensitivity: the nitrite N0, calculated from database averages, halved or doubled (hot temperature {hot} °C; s = 1 reproduces F)")
    for s in (0.5, 1.0, 2.0):
        data = {k: (v[0] / s, v[1] / s) for k, v in DATA.items()}; p0 = P0 / s; N0 = 100 - p0
        d = [np.log(data[k][1] - p0) - np.log(data[k][0] - p0) for k in data if k[0] == 40]; cv = np.sqrt(np.mean(np.square(d)) / 2)
        conds = list(data); x25 = xT(25)
        Zm = np.array([[1.0, (xT(hot) if T == 40 else xT(T)) - x25, rh - 60.0] for T, rh in conds])
        y, V = [], []
        for T, rh in conds:
            yy = np.array(data[(T, rh)]) - p0
            if T == 40:
                L = np.exp(np.mean(np.log(yy))); vL = cv ** 2 / 2
            else:
                L, kap = two_point(yy); vL, _, _ = fisher_full(L, kap, cv)
            f = L / N0; y.append(logit(f)); V.append(vL / (1 - f) ** 2)
        y = np.array(y); W = 1 / np.array(V); C = np.linalg.inv(Zm.T @ (W[:, None] * Zm)); beta = C @ Zm.T @ (W * y)
        f25 = 1 / (1 + np.exp(-beta[0]))
        print(f"  N0 x{s:.1f}: ΔEa = {-beta[1]:+.1f} ± {np.sqrt(C[1, 1]):.1f} kJ/mol, ΔB = {-beta[2]:+.4f} ± {np.sqrt(C[2, 2]):.4f} per %RH"
              f" ({abs(beta[2]) / np.sqrt(C[2, 2]):.1f} SE from zero); φ̂(25/60) = {f25:.3f}; plateau at storage = {f25 * N0 * s:.1f} % of the calculated nitrite")


if __name__ == "__main__":
    main(40)
    print("\n" + "-" * 100 + "\nE. sensitivity: hot temperature 45 °C (the CRCG slide's label)")
    main(45)
    sensitivity_n0(40)

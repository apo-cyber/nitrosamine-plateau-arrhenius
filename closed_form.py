"""SE の閉形式(二段階)と、厳密な 4 パラメータ Fisher(gonogo_c_break.ses)との突き合わせ。
段階 1: 温度 i ごとに P = L_i (1 - e^{-κ_i t}) を当てる 2×2 Fisher(m_j = κ_i t_j、σ_j / L_i = cv (1 - e^{-m_j}) + s0_i)
段階 2: logit φ_i = a - ΔEa x_i、ln κ_i = b + E_κ x_i を x_i = -1/(R T_i) に重み付き回帰し、x_25 で予測。N0 は既知(亜硝酸を測る)。"""
import numpy as np
from gonogo_c_break import rates, model, phi, truth, design, ses, xT, T0, MONTHS_Q, BASE

def stage1(m, cv, s0):
    a = 1 - np.exp(-m); b = m * np.exp(-m); w = 1 / (cv * a + s0) ** 2
    ILL = np.sum(w * a * a); Ikk = np.sum(w * b * b); ILk = np.sum(w * a * b); D = ILL * Ikk - ILk ** 2
    return Ikk / D, ILL / D, -ILk / D          # Var(ln L), Var(ln κ), Cov

def wls_pred(x, var_y, x0):
    w = 1 / var_y; W = w.sum(); xb = (w * x).sum() / W; Sxx = (w * (x - xb) ** 2).sum()
    h = w / W + w * (x - xb) * (x0 - xb) / Sxx       # 予測 = Σ h_i y_i
    return 1 / Sxx, h, (h * h / w).sum(), dict(W=W, xb=xb, Sxx=Sxx, lever=x0 - xb)

def closed(th, temps, pts_by_T, cv, floor, phi25, t_q=MONTHS_Q):
    x = np.array([xT(T) for T in temps]); x0 = xT(T0)
    vL, vk, cLk, ph = [], [], [], []
    for T in temps:
        k1, k2 = rates(th, T); kap = k1 + k2; f = k1 / kap; m = kap * np.asarray(pts_by_T[T], float)
        a, b, c = stage1(m, cv, floor * phi25 / f); vL.append(a); vk.append(b); cLk.append(c); ph.append(f)
    vL, vk, cLk, ph = map(np.array, (vL, vk, cLk, ph))
    var_dEa, hphi, var_logit25, info = wls_pred(x, vL / (1 - ph) ** 2, x0)
    f25 = phi(th, T0); var_lnphi25 = (1 - f25) ** 2 * var_logit25
    _, hk, var_lnk25, _ = wls_pred(x, vk, x0)
    cov25 = (1 - f25) * np.sum(hphi * hk * cLk / (1 - ph))
    u = sum(rates(th, T0)) * t_q; g = u * np.exp(-u) / (1 - np.exp(-u))
    var_lnQ = var_lnphi25 + g * g * var_lnk25 + 2 * g * cov25
    return np.sqrt(var_dEa), np.sqrt(var_lnQ), dict(g=g, se_lnphi25=np.sqrt(var_lnphi25), se_lnk25=np.sqrt(var_lnk25), cov25=cov25, vL=vL, vk=vk, ph=ph, **info)

def by_T(pts):
    d = {}
    for T, t in pts: d.setdefault(T, []).append(t)
    return d

def compare(label, th, temps, kind, cv, floor, phi25, tmax=6.0, fixed=(1, 2, 3, 6)):
    pts = design(th, temps, kind, tmax, fixed)
    sd_ex, sq_ex = ses(th, pts, cv, floor, phi25)
    sd_cl, sq_cl, info = closed(th, temps, by_T(pts), cv, floor, phi25)
    print(f"{label:<40s} SE(dEa) 閉形式 {sd_cl:6.2f} / 厳密 {sd_ex:6.2f} (比 {sd_cl/sd_ex:4.2f}) | SE(lnQ) {sq_cl:6.3f} / {sq_ex:6.3f} (比 {sq_cl/sq_ex:4.2f}) | g={info['g']:.3f} lever={info['lever']:.4f}")
    return sd_cl, sq_cl, info

def header(s): print("\n" + "=" * 110 + "\n" + s + "\n" + "=" * 110)
if __name__ == "__main__":
    B = BASE
    header("A. 段階 1 の設計定数(格子 m = 0.5,1,2,3,4,6、床なし): SE(ln L) = c_L·cv、SE(ln κ) = c_κ·cv、相関")
    for grid, name in (((0.5, 1, 2, 3, 4, 6), "iso 6 点"), ((0.5, 1, 2, 3), "iso 4 点(3τ まで)"), ((0.5, 1, 2), "2τ まで"), ((0.5, 1), "1τ まで"), ((1, 2, 3, 6), "1,2,3,6τ"), ((2, 3, 4, 6), "頭打ち点のみ(≥2τ)"), ((0.25, 0.5, 1, 2, 3, 4, 6), "+0.25τ")):
        a, b, c = stage1(np.array(grid, float), 1.0, 0.0)
        print(f"  {name:<22s} c_L = {np.sqrt(a):6.3f}  c_κ = {np.sqrt(b):7.3f}  corr = {c/np.sqrt(a*b):+.3f}")
    header("B. 突き合わせ: 設計 × ΔEa(既定: φ25 0.30、τ95 12、Ea1 80、cv 0.10、床 0.02)")
    for name, temps, kind, fixed in (("iso4 40/50/60/70", (40, 50, 60, 70), 'iso', None), ("iso3 50/60/70", (50, 60, 70), 'iso', None),
                                     ("fixed4 ×0.5/1/2/3/6", (40, 50, 60, 70), 'fixed', (0.5, 1, 2, 3, 6)), ("ich3 25/30/40 ×1/2/3/6", (25, 30, 40), 'fixed', (1, 2, 3, 6))):
        for dEa in (-20, 0, 20):
            th = truth(B['phi25'], B['tau95'], B['Ea1'], dEa)
            compare(f"{name} dEa={dEa:+d}", th, temps, kind, B['cv'], B['floor'], B['phi25'], fixed=fixed or (1, 2, 3, 6))
    header("C. 突き合わせ: 崩しの各軸(iso4、ΔEa = +20)")
    for p25 in (0.05, 0.10, 0.30, 0.50, 0.80):
        compare(f"φ25={p25:.2f}", truth(p25, B['tau95'], B['Ea1'], 20), (40, 50, 60, 70), 'iso', B['cv'], B['floor'], p25)
    for cv, fl in ((0.05, 0.0), (0.05, 0.02), (0.10, 0.0), (0.20, 0.05)):
        compare(f"cv={cv:.2f} floor={fl:.2f}", truth(B['phi25'], B['tau95'], B['Ea1'], 20), (40, 50, 60, 70), 'iso', cv, fl, B['phi25'])
    for tmax in (1, 2, 3):
        compare(f"tmax={tmax}τ", truth(B['phi25'], B['tau95'], B['Ea1'], 20), (40, 50, 60, 70), 'iso', B['cv'], B['floor'], B['phi25'], tmax=tmax)
    for tau in (36, 72):
        th = truth(B['phi25'], tau, B['Ea1'], 20)
        compare(f"τ95={tau} iso4(36 か月は頭打ち未達)", th, (40, 50, 60, 70), 'iso', B['cv'], B['floor'], B['phi25'])
        compare(f"τ95={tau} fixed4", th, (40, 50, 60, 70), 'fixed', B['cv'], B['floor'], B['phi25'], fixed=(0.5, 1, 2, 3, 6))
    header("D. 等重み近似のノモグラム(床なし、φ_i ≈ φ): SE(ΔEa) ≈ c_L cv / ((1-φ) S_x)、SE(ln Q) ≈ c_L cv sqrt(1/n + L²/S_x²)(頭打ち時)")
    for temps in ((40, 50, 60, 70), (50, 60, 70), (40, 50, 60), (25, 30, 40), (40, 60, 80)):
        x = np.array([xT(T) for T in temps]); Sx = np.sqrt(np.sum((x - x.mean()) ** 2)); L = xT(T0) - x.mean(); n = len(x)
        cL = np.sqrt(stage1(np.array([0.5, 1, 2, 3, 4, 6]), 1.0, 0.0)[0])
        th = truth(0.30, 12, 80, 0); pts = design(th, temps, 'iso'); sd_ex, sq_ex = ses(th, pts, 0.10, 0.0, 0.30)
        print(f"  {str(temps):<18s} S_x = {Sx:.4f} mol/kJ  L = {L:.4f}  L²/S_x² = {L*L/Sx**2:5.2f} | ノモグラム SE(ΔEa) = {cL*0.10/(0.7*Sx):5.2f}(厳密 {sd_ex:5.2f}) SE(lnQ) = {cL*0.10*np.sqrt(1/n+L*L/Sx**2):.3f}(厳密 {sq_ex:.3f}) | 最小検出 |ΔEa|(80 %, α=0.05) = {2.80*cL*0.10/(0.7*Sx):4.1f}")
    header("E. 流用バイアスの閉形式 φ(T_b)/φ(25) = (1 + r)/(1 + r e^{ΔEa Δx}), r = (1-φ25)/φ25, Δx = x_b - x_25 — 数値と一致するか")
    for dEa in (-20, 20):
        th = truth(0.30, 12, 80, dEa); r = 0.7 / 0.3
        for Tb in (40, 60):
            dx = xT(Tb) - xT(T0); print(f"  dEa={dEa:+d} Tb={Tb}: 閉形式 {(1+r)/(1+r*np.exp(dEa*dx)):.3f}  数値 {phi(th,Tb)/phi(th,T0):.3f}")

"""段階 2 を「別々の重み付き回帰」から「積み上げ GLS」に替えると、H0 以外でも・暦月固定格子でも最尤と同等になるか(2026-09-23)。

3 段階を比べる(温度 1 軸、θ = (ln A1, E1, ln A2, E2)、雑音 cv + 床、既存の gonogo_c_break / closed_form の部品):
  L0  別々の WLS(現行、closed_form.closed): logit φ̂_i と ln κ̂_i をそれぞれ (1, x_i) に回帰。2×2 の非対角を捨てる。
  L1  積み上げ線形 GLS: η̂_i = (logit φ̂_i, ln κ̂_i)、Ω_i = D_i Σ_i D_i(Σ_i = 段階 1 の 2×2 共分散、D_i = diag(1/(1−φ_i), 1))、
      回帰子 Z_i = I_2 ⊗ (1, x_i)、β = (a, s, b, t)、β̂ = (Σ Z_iᵀ Ω_i⁻¹ Z_i)⁻¹ Σ Z_iᵀ Ω_i⁻¹ η̂_i。閉形式(4×4 の逆行列 1 つ)。
      残る近似は ln κ を x の直線とみなすことだけ。
  L2  最小距離(minimum-distance)推定: η_i(θ) の写像を厳密に使い Σ (η̂_i − η_i(θ))ᵀ Ω_i⁻¹ (η̂_i − η_i(θ)) を最小化。
      情報行列は Σ J_iᵀ Ω_i⁻¹ J_i = 連鎖律の恒等式そのもの(theorem_T2 (1))で、構成上、全モデルの Fisher に一致する。
比較の物差し: 全モデルの厳密 Fisher(gonogo_c_break.ses)。SE(ΔEa) と SE(ln Q) の比(1.0000 = 最尤と同等)。"""
import numpy as np
from gonogo_c_break import rates, truth, design, ses, xT, T0, TREF, MONTHS_Q, phi
from closed_form import stage1, closed, by_T


def blocks(th, temps, pts_by_T, cv, floor, phi25):
    """条件ごとの (φ_i, Ω_i) — Ω_i は (logit φ, ln κ) の 2×2 共分散。"""
    out = []
    for T in temps:
        k1, k2 = rates(th, T); kap = k1 + k2; f = k1 / kap; m = kap * np.asarray(pts_by_T[T], float)
        vL, vk, c = stage1(m, cv, floor * phi25 / f)
        D = np.diag([1 / (1 - f), 1.0]); out.append((f, D @ np.array([[vL, c], [c, vk]]) @ D))
    return out


def level1(th, temps, pts_by_T, cv, floor, phi25):
    """積み上げ線形 GLS の共分散から SE(ΔEa)、SE(ln Q)。"""
    x0 = xT(T0) - xT(TREF); A = np.zeros((4, 4))
    for T, (f, Om) in zip(temps, blocks(th, temps, pts_by_T, cv, floor, phi25)):
        z = np.array([1.0, xT(T) - xT(TREF)]); Z = np.kron(np.eye(2), z[None, :])     # 2×4: 行 1 = logit φ、行 2 = ln κ
        A += Z.T @ np.linalg.inv(Om) @ Z
    C = np.linalg.inv(A)
    f25 = phi(th, T0); u = sum(rates(th, T0)) * MONTHS_Q; g = u * np.exp(-u) / (1 - np.exp(-u))
    grad = np.array([(1 - f25), (1 - f25) * x0, g, g * x0])          # ln Q = ln φ25 + ln(1 − e^{−u}) の β = (a, s, b, t) 微分
    return np.sqrt(C[1, 1]), np.sqrt(grad @ C @ grad)


def level2(th, temps, pts_by_T, cv, floor, phi25):
    """最小距離推定の情報行列 Σ J_iᵀ Ω_i⁻¹ J_i(J_i = ∂(logit φ_i, ln κ_i)/∂θ、数値微分)から SE。"""
    def eta(t_, T):
        k1, k2 = rates(t_, T); return np.array([np.log(k1 / k2), np.log(k1 + k2)])
    I = np.zeros((4, 4))
    for T, (f, Om) in zip(temps, blocks(th, temps, pts_by_T, cv, floor, phi25)):
        J = np.zeros((2, 4))
        for i in range(4):
            d = np.zeros(4); d[i] = 1e-6 * max(1, abs(th[i])); J[:, i] = (eta(th + d, T) - eta(th - d, T)) / (2 * d[i])
        I += J.T @ np.linalg.inv(Om) @ J
    C = np.linalg.inv(I); gE = np.array([0, -1, 0, 1.0])
    def lnQ(t_):
        k1, k2 = rates(t_, T0); kap = k1 + k2; return np.log(k1 / kap * (1 - np.exp(-kap * MONTHS_Q)))
    gq = np.zeros(4)
    for i in range(4):
        d = np.zeros(4); d[i] = 1e-6 * max(1, abs(th[i])); gq[i] = (lnQ(th + d) - lnQ(th - d)) / (2 * d[i])
    return np.sqrt(gE @ C @ gE), np.sqrt(gq @ C @ gq)


if __name__ == "__main__":
    cv, phi25 = 0.10, 0.30
    print("SE 比 = 二段階 / 全モデルの厳密 Fisher(1.0000 が最尤と同等)。各セル: SE(ΔEa) の比 / SE(ln Q) の比")
    print(f"{'設計':10s} {'床':>5s} {'ΔEa':>5s} | {'L0 別々の WLS':>18s} | {'L1 積み上げ GLS':>18s} | {'L2 最小距離':>18s}")
    for fl in (0.0, 0.02):
        for name, temps, kind, fixed in (("iso4", (40, 50, 60, 70), 'iso', None), ("iso3", (50, 60, 70), 'iso', None),
                                         ("fixed4", (40, 50, 60, 70), 'fixed', (0.5, 1, 2, 3, 6)), ("ich3", (25, 30, 40), 'fixed', (1, 2, 3, 6))):
            for dEa in (0, 20, 60, 100):
                th = truth(phi25, 12, 80, dEa); pts = design(th, temps, kind, 6.0, fixed or (1, 2, 3, 6)); by = by_T(pts)
                ex = ses(th, pts, cv, fl, phi25)
                l0 = closed(th, temps, by, cv, fl, phi25)[:2]
                l1 = level1(th, temps, by, cv, fl, phi25)
                l2 = level2(th, temps, by, cv, fl, phi25)
                fmt = lambda a: f"{a[0] / ex[0]:.4f} / {a[1] / ex[1]:.4f}" if np.all(np.isfinite(ex)) else "   n/a"
                print(f"{name:10s} {fl:5.2f} {dEa:5d} | {fmt(l0):>18s} | {fmt(l1):>18s} | {fmt(l2):>18s}")
    print("\n読み: L1 は logit 式については厳密な GLS なので、ΔEa・床・格子に依らず SE(ΔEa) は最尤と一致するはず(残る差は ln κ の直線近似 = 曲率 φ(1−φ)ΔEa² の情報を捨てる分)。"
          "L2 は写像を厳密に使うので構成上 1.0000。")

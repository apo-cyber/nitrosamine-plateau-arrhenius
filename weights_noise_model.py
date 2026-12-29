"""重みの評価点(段階 1 の推定値 / 当てはめ値)が被覆に効くかを、誤差の型を変えて確かめる(2026-09-24)。

paper-C Proposition 1(i): 観測値の重みによる偏りは各条件で 2 v_i (1 − h_ii)(v_i = 段階 1 の log 尺度の分散)。偏りは v_i に比例する。
paper-D では、誤差を相対誤差から絶対誤差に変えても v_i が小さいままなら効かないはず、を確かめる。
誤差: σ = cv·f + floor·φ(25/60)。頭打ちでの精度がどれも約 10 % になるように、相対(cv 0.10、floor 0.02)、混合(0.05、0.05)、絶対(0、0.10)。
設計: ICH-2×2 と 4×2(isoconversion 格子、τ95(25/60) 12 か月)、ΔEa 0 と +20、ΔB 0、4000 反復。coverage.run をそのまま使う(乱数の種 201 + ΔEa)。"""
import coverage as C
from closed_form_rh import DES

if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print("design  noise model                       ΔEa | weights at the Stage 1 estimates: cover UB, bias, SD/SE | weights at the fitted values: cover UB, bias, SD/SE"
          " | corr(ln SE², ln Q̂) estimates / fitted | median SE(ln Q̂) | Stage 1 failures")
    for name in ('ICH-2x2 40/60 40/75 60/60 60/75', '4x2 40/50/60/70 × 40/75'):
        for lab, cv, fl in (("relative: cv 0.10, floor 0.02", 0.10, 0.02), ("mixed: cv 0.05, floor 0.05", 0.05, 0.05), ("absolute: cv 0, floor 0.10", 0.0, 0.10)):
            C.CV, C.FLOOR = cv, fl
            for dEa in (0, 20):
                r = C.run(DES[name], dEa, 0.0, 'iso', 201 + dEa, tau95=12.0)
                print(f"{name[:7]:7s} {lab:32s} {dEa:+3d} | {r['l2_cov']:.3f} {r['l2_bias']:+.3f} {r['l2_sd'] / r['l2_se']:.2f} | {r['l4_cov']:.3f} {r['l4_bias']:+.3f} {r['l4_sd'] / r['l4_se']:.2f}"
                      f" | {r['l2_corr']:+.2f} / {r['l4_corr']:+.2f} | {r['l2_se']:.3f} | {r['fail']}")
    # 段階 1 の log 尺度の分散(閉形式、isoconversion 格子 0.5/1/2/3/4/6、相対誤差 cv 0.10、φ 0.3): paper-C Proposition 1 の v_i に当たる量
    cL, ck, phi = 0.626, 1.488, 0.30
    print(f"\nStage 1 variances on the log scale (relative error cv 0.10, isoconversion grid): Var(logit φ̂) = (c_L cv / (1 − φ))² = {(cL * 0.10 / (1 - phi)) ** 2:.4f},"
          f" Var(ln κ̂) = (c_κ cv)² = {(ck * 0.10) ** 2:.4f}; paper-C's observed-weight term 2 v (1 − h) is then at most {2 * (ck * 0.10) ** 2:.3f}")

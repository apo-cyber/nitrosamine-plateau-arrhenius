"""Golob et al. 2023(アファチニブ錠の NDMA、alu-alu ブリスター)の 40 °C / 室温 2 系列から ΔEa を読む(2026-10-09)。

数値は論文の Fig. 3 から読んだ値(ppb)。
- 40 °C / 75 % RH: 0.5・1・3・6 か月。著者: 1 か月以降は有意な変化なし(FCT 1)、FCT 2 は 14 日で完了。→ 1・3・6 か月を頭打ちとして平均。
- 室温(温度は論文に記載なし): 12・18 か月。著者: FCT 1 は 12 か月で未到達、18 か月でさらに増加(= 頭打ちの下限)。
  FCT 2 は 12 か月で 40 °C の最終値と同程度(= 頭打ち)。
- 生成量 L = P − P0(P0 = 試験開始時の値、両系列で共通)。雑音は錠剤間 12.9 % RSD(6 錠)を各値の相対 SD とみなす。
  1 時点の錠数は論文に書かれていないので、各値 1 錠相当とする(保守的)。
- φ = L / N0(モル比)、N0 = Fig. 3 の時点 0 の亜硝酸(FCT 1 429 ppb、FCT 2 71 ppb、NO2−)。φ ≈ 0.05–0.07 なので logit ≈ ln。
  亜硝酸と DMA は試験終了の 6 か月後に測られ、時点 0 の試料は室温に 12 か月置いたもの(Golob の Results)。
  したがって 429・71 ppb は製造時の初期値ではない。N0 は 2 温度に共通の分母なので D はほとんど動かない → 末尾で N0 を ×0.5・×2 にして確認。
- logit φ = a − ΔEa x、x = −1/(RT)。40 °C と室温の差 D = logit φ40 − logit φRT = −ΔEa (x40 − xRT)。
- 湿度: alu-alu の包装内湿度は錠剤の水分で決まり、40 °C / 75 % RH の外気では決まらない。2 系列の包装内湿度の差は測られていない
  → ΔB·Δh は ΔEa の推定に交絡する(本文で明記)。
"""
import numpy as np
from scipy import stats

R = 8.314e-3
Z = stats.norm.ppf(0.95)
RSD = 0.129
MW_NDMA, MW_NO2 = 74.08, 46.01


def dx(T_rt):
    return (1 / (T_rt + 273.15) - 1 / (40 + 273.15)) / R   # x40 − xRT > 0 (per kJ/mol)


def plateau(vals, P0):
    """頭打ちの点の平均から L = mean − P0 と、ln L の分散(各値 RSD、P0 の誤差は別に返す)。"""
    v = np.asarray(vals, float); m = v.mean(); L = m - P0
    var_lnL = (RSD * v) @ (RSD * v) / len(v) ** 2 / L ** 2
    return L, var_lnL, m


def analyse(name, P0, hot, rt, rt_at_plateau, N0_ppb):
    L40, v40, m40 = plateau(hot, P0)
    Lrt, vrt, mrt = plateau(rt, P0)
    sP0 = RSD * P0
    # P0 は両方の L に入る: d ln L / d P0 = −1/L → D の P0 についての感度は −1/L40 + 1/Lrt
    vD = v40 + vrt + (sP0 * (1 / Lrt - 1 / L40)) ** 2
    N0 = N0_ppb / MW_NO2
    f40, frt = (L40 / MW_NDMA) / N0, (Lrt / MW_NDMA) / N0
    D = np.log(f40 / (1 - f40)) - np.log(frt / (1 - frt))
    sD = np.sqrt(vD) / (1 - max(f40, frt))      # logit の分散 ≈ Var(ln L)/(1 − φ)²
    print(f"--- {name}: P0 {P0} ppb; 40 °C plateau mean {m40:.1f} (L {L40:.1f}); room temperature {'plateau' if rt_at_plateau else 'last value, rising'} "
          f"{mrt:.1f} (L {Lrt:.1f}); φ40 {f40:.3f}, φRT {frt:.3f} of {N0_ppb} ppb nitrite; D = logit φ40 − logit φRT = {D:+.3f} ± {sD:.3f}")
    for T in (25, 20):
        d = dx(T)
        if rt_at_plateau:
            e, s = -D / d, sD / d
            print(f"    room temperature {T} °C (Δx {d:.4f}): ΔEa = {e:+.1f} ± {s:.1f} kJ/mol, two-sided 95 % {e - 1.96 * s:+.0f} to {e + 1.96 * s:+.0f}")
        else:
            lo = -(D + Z * sD) / d
            print(f"    room temperature {T} °C (Δx {d:.4f}): φRT ≥ last value → ΔEa ≥ {-D / d:+.1f} (point), one-sided 95 % lower bound {lo:+.1f} kJ/mol;"
                  f" no upper bound (the room-temperature series has not reached its plateau)")
    # 頭打ち点の実測のばらつき(RSD 仮定の確認)
    print(f"    observed relative SD of the 40 °C plateau points: {np.std(hot, ddof=1) / m40:.3f} (assumed {RSD})")


print("Golob 2023, afatinib film-coated tablets in alu-alu blisters; NDMA in ppb (read from Fig. 3)")
analyse("FCT 1 (crospovidone with 9.0 ppm nitrite)", 10.9, [43.8, 41.5, 49.4], [40.5], False, 429)
analyse("FCT 1, 12 months as the room-temperature value (check)", 10.9, [43.8, 41.5, 49.4], [34.2], False, 429)
analyse("FCT 2 (crospovidone < 0.2 ppm nitrite; P0 below the 5 ppb LOQ, values near it)", 3.2, [9.3, 6.6, 9.3], [8.7, 6.9], True, 71)
analyse("FCT 2 without subtracting P0 (P0 = 0, sensitivity)", 0.0, [9.3, 6.6, 9.3], [8.7, 6.9], True, 71)
print("--- N0 sensitivity (the nitrite of Fig. 3 was measured after the study, not at manufacture): N0 halved and doubled")
for s_ in (0.5, 2.0):
    analyse(f"FCT 1, N0 x{s_}", 10.9, [43.8, 41.5, 49.4], [40.5], False, 429 * s_)
    analyse(f"FCT 2, N0 x{s_}", 3.2, [9.3, 6.6, 9.3], [8.7, 6.9], True, 71 * s_)
RSD = 0.186   # FCT 2 自身の頭打ち点のばらつき(LOQ 近傍)を各値の相対 SD に使う
analyse("FCT 2 with its own plateau scatter as the relative SD (0.186)", 3.2, [9.3, 6.6, 9.3], [8.7, 6.9], True, 71)

"""Carloni et al. 2023(J Pharm Sci 112:1324–1332、SI 表 9–12)の再解析(§5、2026-10-26)。

系: メトホルミン塩酸塩(DMA 30 µg/g)と MCC 102(亜硝酸 1.9 / 1.4 µg/g、主に NH4NO2)の 1:1 粉末混合物、密閉バイアル。
NDMA は混合物で、亜硝酸は MCC 単独で測られている(SI 表 12)。60 °C は 1/2/5/7 日、30・40 °C は 7/19/26 日。
数値は SI(mmc1.docx)の表 9–12 を、表のまま転記した(2026-10-26、docx から表を機械的に読み出して照合)。

モデル(paper-D の記法: k1 = ニトロソ化、k2 = 亜硝酸の損失、ΔEa = E2 - E1、ΔB = B2 - B1):
  k_j = exp(l_j + E_j (x - x_ref) + B_j (h - h_ref))、x = -1/(RT)、x_ref は 40 °C、h_ref は 35 % RH、時間は日
  P(t)/N0 = α φ (1 - e^{-κt})、N(t)/N0 = 1 - α + α e^{-κt}、κ = k1 + k2、φ = k1/κ
  時点 0 の NDMA は 0 と置く(SI に 0 日の行がない)。2 つのロットは同じパラメータの反復として扱う(転化率は亜硝酸の量に依らない: 60 °C 7 日で 1.53 と 1.54 %)。
3 通りの経路:
  (1) NDMA だけ(α は識別されないので 1)
  (2) NDMA + 亜硝酸、α = 1(Carloni の当てはめと同じ形)
  (3) NDMA + 亜硝酸、α も推定: logit α = a0 + a1 (x - x_ref) + a2 (h - h_ref)(30 °C の亜硝酸は 1 週で減って横ばい、60 °C はほぼ使い切る)
誤差モデル(感度): σ_P = cv_P P + 床_P(転化率 %)、σ_N = cv_N N + 床_N(N0 単位)。QL 未満の NDMA を除く版も。
SE は重み付き最小二乗の情報量から。残差の RSS/df が 1 を超えるときは √(RSS/df) を掛けた値も並べる。
"""
import numpy as np
from scipy.optimize import least_squares

R = 8.3145e-3
def xT(T): return -1.0 / (R * (T + 273.15))
X_REF, H_REF = xT(40), 35.0

# SI 表 9–11: (T, RH) -> (日, [(高ロットの転化率 %, 印), ...], [(低ロット, 印), ...])。印: '' = QL 以上、'q' = <QL、'd' = DL または <DL
NDMA = {
    (60, 11): ([1, 2, 5, 7], [(0.35, ''), (0.70, ''), (1.26, ''), (1.53, '')], [(0.38, 'q'), (0.63, ''), (1.14, ''), (1.54, '')]),
    (60, 35): ([1, 2, 5, 7], [(0.36, ''), (0.61, ''), (1.14, ''), (1.26, '')], [(0.33, 'q'), (0.58, ''), (1.13, ''), (1.10, '')]),
    (60, 50): ([1, 2, 5, 7], [(0.08, 'd'), (0.13, 'q'), (0.19, 'q'), (0.24, 'q')], [(0.10, 'd'), (0.15, 'd'), (0.26, 'q'), (0.29, 'q')]),
    (40, 11): ([7, 19, 26], [(0.24, 'q'), (0.49, ''), (0.72, '')], [(0.24, 'q'), (0.48, ''), (0.77, '')]),
    (40, 35): ([7, 19, 26], [(0.31, ''), (0.54, ''), (0.64, '')], [(0.24, 'q'), (0.47, ''), (0.55, '')]),   # n = 3 の平均
    (40, 50): ([7, 19, 26], [(0.16, 'q'), (0.24, 'q'), (0.28, 'q')], [(0.23, 'q'), (0.32, 'q'), (0.30, 'q')]),
    (30, 11): ([7, 19, 26], [(0.09, 'd'), (0.18, 'q'), (0.25, 'q')], [(0.14, 'd'), (0.26, 'q'), (0.30, 'q')]),
    (30, 35): ([7, 19, 26], [(0.15, 'q'), (0.30, 'q'), (0.33, '')], [(0.13, 'd'), (0.19, 'q'), (0.24, 'q')]),
    (30, 50): ([7, 19, 26], [(0.10, 'd'), (0.14, 'q'), (0.15, 'q')], [(0.10, 'd'), (0.12, 'd'), (0.15, 'd')]),
}
# SI 表 12: MCC 単独の亜硝酸 (µg/g)。初期値 1.9 / 1.4
NITRITE = {
    (60, 11): ([1, 5, 7], [1.4, 0.7, 0.3], [1.1, 0.5, 0.2]),
    (60, 50): ([1, 5, 7], [0.6, 0.2, 0.2], [0.4, 0.2, 0.1]),
    (40, 11): ([7, 19, 26], [1.2, 1.0, 1.0], [0.8, 0.7, 0.6]),
    (40, 50): ([7, 19, 26], [0.9, 0.6, 0.5], [0.5, 0.4, 0.3]),
    (30, 11): ([7, 19, 26], [1.4, 1.3, 1.3], [0.9, 0.9, 0.9]),
    (30, 50): ([7, 19, 26], [0.9, 0.9, 0.7], [0.5, 0.6, 0.5]),
}
N0_LOT = (1.9, 1.4)


def rows(exclude_lowq):
    """NDMA と亜硝酸を (種類, T, RH, t, 値) の並びにする。NDMA は転化率 %、亜硝酸は初期値に対する比。"""
    out = []
    for (T, h), (ts, hi, lo) in NDMA.items():
        for lot in (hi, lo):
            for t, (v, flag) in zip(ts, lot):
                if exclude_lowq and flag: continue
                out.append(('P', T, h, t, v))
    for (T, h), (ts, hi, lo) in NITRITE.items():
        for n0, lot in zip(N0_LOT, (hi, lo)):
            for t, v in zip(ts, lot): out.append(('N', T, h, t, v / n0))
    return out


def unpack(p, route):
    l1, E1, B1, l2, E2, B2 = p[:6]
    a = p[6:9] if route == 'alpha' else None
    return l1, E1, B1, l2, E2, B2, a


NITRITE_LOSS_ONLY = False   # True: 亜硝酸は MCC 単独で測られたので、その減り方を損失 k2 だけで書く(E・F 節)


def predict(p, route, kind, T, h, t):
    l1, E1, B1, l2, E2, B2, a = unpack(p, route)
    dx, dh = xT(T) - X_REF, h - H_REF
    k1 = np.exp(l1 + E1 * dx + B1 * dh); k2 = np.exp(l2 + E2 * dx + B2 * dh); kap = k1 + k2
    al = 1.0 if a is None else 1 / (1 + np.exp(-(a[0] + a[1] * dx + a[2] * dh)))
    if kind == 'P':
        return 100 * al * k1 / kap * (1 - np.exp(-kap * t))
    return 1 - al + al * np.exp(-(k2 if NITRITE_LOSS_ONLY else kap) * t)


def fit(route, use_N, em, exclude_lowq):
    cvP, flP, cvN, flN = em
    data = [r for r in rows(exclude_lowq) if use_N or r[0] == 'P']

    def res(p):
        out = []
        for kind, T, h, t, v in data:
            m = predict(p, route, kind, T, h, t)
            s = (cvP * m + flP) if kind == 'P' else (cvN * m + flN)
            out.append((v - m) / s)
        return np.array(out)
    best = None
    starts = []
    a_starts = [[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 0.05, 0.02], [0.5, 0.05, -0.02]] if route == 'alpha' else [[]]
    for E1 in (95.0, 75.0, 110.0):
        for E2 in (75.0, 95.0, 60.0):
            for a0 in a_starts:
                # 40 °C/35 % RH で φ ≈ 0.01、κ ≈ 0.05 /日 あたりから
                starts.append(np.array([np.log(0.0006), E1, 0.0, np.log(0.05), E2, 0.03] + a0))
    for s0 in starts:
        try:
            r = least_squares(res, s0, method='trf', max_nfev=20000, x_scale='jac')
        except Exception:
            continue
        if best is None or r.cost < best.cost: best = r
    J = best.jac; n, k = J.shape
    JTJ = J.T @ J; C = np.linalg.pinv(JTJ); rss = 2 * best.cost; df = n - k; scale = max(1.0, np.sqrt(rss / df))
    return best.x, C, rss / df, scale, n, np.linalg.cond(JTJ)


def report(route, use_N, em, exclude_lowq, label):
    p, C, rdf, scale, n, cond = fit(route, use_N, em, exclude_lowq)
    g = np.zeros(len(p)); g[4], g[1] = 1, -1                 # ΔEa = E2 - E1
    gb = np.zeros(len(p)); gb[5], gb[2] = 1, -1               # ΔB = B2 - B1
    se = np.sqrt(g @ C @ g); seb = np.sqrt(gb @ C @ gb)
    corr = C[1, 4] / np.sqrt(C[1, 1] * C[4, 4])
    line = (f"  {label:<44s} n={n:3d} RSS/df={rdf:5.2f} | ΔEa = {p[4]-p[1]:+7.1f} ± {se:5.1f}(拡大 ±{se*scale:5.1f})"
            f" | E_nit {p[1]:6.1f} E_loss {p[4]:6.1f} corr {corr:+.2f} | ΔB = {p[5]-p[2]:+.4f} ± {seb*scale:.4f}")
    if route == 'alpha':
        al = {(T, h): 1 / (1 + np.exp(-(p[6] + p[7] * (xT(T) - X_REF) + p[8] * (h - H_REF)))) for T, h in ((30, 11), (30, 50), (40, 11), (40, 50), (60, 11), (60, 50))}
        line += "\n" + " " * 48 + "α: " + "  ".join(f"{T}/{h} {al[(T, h)]:.2f}" for (T, h) in al) + f"   cond(J'J) = {cond:.1e}"
    print(line)
    return p[4] - p[1]


def header(s): print("\n" + "=" * 120 + "\n" + s + "\n" + "=" * 120)


if __name__ == '__main__':
    header("A. 段階 1(NDMA だけ、条件ごと、2 ロットを反復として): 頭打ちが識別される条件はどれか(cv 0.11、床 0.03 %)")
    for (T, h), (ts, hi, lo) in NDMA.items():
        t = np.array(ts * 2, float); P = np.array([v for v, _ in hi] + [v for v, _ in lo])

        def r1(q):
            m = q[0] * (1 - np.exp(-np.exp(q[1]) * t)); return (P - m) / (0.11 * m + 0.03)
        best = None
        for L0 in (0.3, 1, 2, 5):
            for k0 in (0.5, 0.1, 0.02, 0.005):
                r = least_squares(r1, [L0, np.log(k0)], bounds=([1e-3, -12], [100, 3]))
                if best is None or r.cost < best.cost: best = r
        J = best.jac; C = np.linalg.pinv(J.T @ J); L, kap = best.x[0], np.exp(best.x[1])
        se_lnL = np.sqrt(C[0, 0]) / L
        nq = sum(1 for _, f in hi + lo if f)
        print(f"  {T} °C / {h:2d} % RH  L = {L:5.2f} %  κ = {kap:6.3f} /日  最終点の κt = {kap*max(ts):5.2f}  SE(ln L) = {se_lnL:6.2f}  QL 未満 {nq}/{len(P)}")
    print("  (κt ≥ 3 なら頭打ち近く、SE(ln L) が 0.3 を超えると頭打ちは事実上識別されない)")

    EMS = [((0.11, 0.03, 0.15, 0.05), False, "cv .11 床 .03 / 亜硝酸 cv .15 床 .05、全点"),
           ((0.11, 0.10, 0.15, 0.05), False, "cv .11 床 .10 / 亜硝酸 cv .15 床 .05、全点"),
           ((0.11, 0.10, 0.15, 0.05), True, "cv .11 床 .10、QL 未満の NDMA を除く"),
           ((0.20, 0.10, 0.20, 0.05), True, "cv .20 床 .10 / 亜硝酸 cv .20、QL 未満を除く")]
    res_ = {}
    for route, use_N, title in (('one', False, "B. NDMA だけ(6 パラメータ)"),
                                ('one', True, "C. NDMA + 亜硝酸、α = 1(6 パラメータ、Carloni の当てはめと同じ形)"),
                                ('alpha', True, "D. NDMA + 亜硝酸、α も推定(9 パラメータ、logit α は x と h に一次)")):
        header(title + "  ΔEa は paper-D の記法(E_loss - E_nit、kJ/mol)。Carloni 表 15: E_nit 93.3 ± 4.9、E_loss 72.8 ± 7.7 → ΔEa ≈ -20.5")
        for em, ex, lab in EMS:
            res_[(route, use_N, lab)] = report(route, use_N, em, ex, lab)

    NITRITE_LOSS_ONLY = True
    for route, title in (('one', "E. C と同じ、ただし MCC 単独の亜硝酸は損失 k2 だけで減る"), ('alpha', "F. D と同じ、ただし MCC 単独の亜硝酸は損失 k2 だけで減る")):
        header(title + "(右端は C・D との差、kJ/mol)")
        for em, ex, lab in EMS:
            d = report(route, True, em, ex, lab)
            print(" " * 48 + f"ΔEa の差(E/F − C/D) = {d - res_[(route, True, lab)]:+.2f}")

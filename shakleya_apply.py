"""Shakleya et al. 2023(ブメタニド錠の N-ニトロソブメタニド、J Pharm Sci 112:3075–3087)の 2 条件の観察(§1・§5・§6、2026-10-27)。

数値は SI(mmc1.docx)の Fig. 4S(25 °C / 60 % RH)と Fig. 8S(40 °C / 75 % RH)の Word グラフに埋め込まれた値を、
docx の chart1.xml・chart2.xml から機械的に読み出して転記した(2026-10-27)。小数第 1 位に丸めた。
対応は本文の F24 の値(25/60 は 23 → 187 ppm、40/75 は 16 → 191 → 216 ppm、3083・3086 頁)で確認。
- 単位: N-ニトロソブメタニド(NBMT)の ppm = µg/g 原薬。本文に明記はないが、錠剤基準だと F2 の 約 10,000 ppm が
  340 mg 錠で 3.4 mg となり原薬 2 mg を超えるので、原薬基準しかありえない(下の A で計算)。
- 系: 湿式造粒、2 mg 錠(340 mg)、亜硝酸 100 ppm(µg/g 錠剤)を造粒時に添加、30 ドラムの褐色バイアル、0・1・2・3・6 か月。
  各値は二重調製、誤差の報告なし。50 °C / 75 % RH(Table 5 の Extreme)の結果は本文にも SI にもない。
- 亜硝酸(本文 3086 頁、IC、LOD 10 µg/g): F2 は時点 0 で 16 µg/g、以後は両条件とも全時点で LOD 未満。
  抗酸化剤の処方はどの時点でも検出されない(検出は F2・F24・F25 だけ)。
- 著者は抗酸化剤 + 亜硝酸の処方の減少を NBMT と原薬の分解とし、対照にない分解ピーク(未同定)を報告。
  「40/75 で 1 % 抗酸化剤は Day-0 比 34–41 % 減」は SI の値では 1 か月比に当たる(C で両方を出す)。
2 条件では温度と湿度が分けられず(§2.2)、減少(モデルの外、§2.3)とも区別できないので、ΔEa は推定しない。
"""
import numpy as np

MONTHS = [0, 1, 2, 3, 6]
# (処方, 説明) -> (25/60 の値, 40/75 の値)、ppm = µg/g 原薬
DATA = {
    'F2':  ('control, nitrite 100 ppm',       [1905.6, 8407.9, 9468.6, 11562.2, 9940.1], [1905.6, 9565.8, 8553.9, 9605.9, 7991.4]),
    'F4':  ('0.1 % ascorbic acid + nitrite',  [742.0, 693.7, 738.9, 678.3, 682.8],       [742.0, 561.0, 559.7, 533.0, 546.2]),
    'F6':  ('0.5 % ascorbic acid + nitrite',  [544.1, 509.8, 582.9, 503.4, 465.0],       [544.1, 370.0, 364.4, 316.6, 269.2]),
    'F8':  ('1 % ascorbic acid + nitrite',    [448.0, 405.8, 430.5, 393.9, 362.0],       [448.0, 262.3, 258.7, 213.6, 154.0]),
    'F10': ('0.1 % caffeic acid + nitrite',   [2088.1, 2406.8, 2428.4, 2287.2, 2079.0],  [2088.1, 1921.5, 1866.5, 1762.8, 1557.7]),
    'F12': ('0.5 % caffeic acid + nitrite',   [2133.9, 2085.6, 2057.6, 1853.1, 1785.4],  [2133.9, 1605.0, 1430.5, 1300.1, 983.0]),
    'F14': ('1 % caffeic acid + nitrite',     [1800.9, 1782.2, 1640.0, 1510.9, 1548.0],  [1800.9, 1348.0, 1157.4, 1063.5, 822.4]),
    'F16': ('0.1 % ferulic acid + nitrite',   [1872.4, 2615.5, 2479.7, 2301.0, 2336.3],  [1872.4, 2272.5, 2017.2, 1814.7, 1896.8]),
    'F18': ('0.5 % ferulic acid + nitrite',   [1913.9, 2135.2, 1979.6, 1741.1, 1682.6],  [1913.9, 1620.0, 1450.3, 1252.2, 1249.0]),
    'F20': ('1 % ferulic acid + nitrite',     [1842.3, 2014.1, 1771.8, 1471.8, 1600.9],  [1842.3, 1515.8, 1286.2, 931.2, 1000.3]),
    'F22': ('0.1 N HCl + nitrite',            [1710.5, 1902.3, 1598.3, 1344.2, 1494.9],  [1710.5, 1179.4, 880.0, 708.7, 673.4]),
    'F24': ('2.75 % NaHCO3 + nitrite',        [16.2, 23.2, 23.3, 25.9, 186.7],            [16.2, 191.1, 209.8, 189.8, 216.2]),
}
TABLET_MG, API_MG = 340.0, 2.0
MW_NBMT, MW_NO2 = 364.4 + 29.0, 46.01      # ブメタニド C17H20N2O5S 364.4、N-ニトロソ体は +NO −H
NITRITE_ADDED, NITRITE_T0, NITRITE_LOD = 100.0, 16.0, 10.0   # µg/g 錠剤


def nitrite_equiv(ppm_api):
    """NBMT ppm(µg/g 原薬)を作るのに要る亜硝酸(µg/g 錠剤)。"""
    return ppm_api * API_MG * 1e-3 / MW_NBMT * MW_NO2 / (TABLET_MG * 1e-3)   # µg NBMT/錠 → µg 亜硝酸/g 錠剤


print("Shakleya 2023, bumetanide 2 mg tablets (340 mg), wet granulation; N-nitrosobumetanide in ppm (values from SI Figs. 4S and 8S)")
print("\nA. Basis of ppm")
f2_25 = DATA['F2'][1]
print(f"    F2 plateau ~10,000 ppm read as µg/g tablet: {10000e-6 * TABLET_MG:.1f} mg per tablet > {API_MG} mg drug substance -> ppm is µg/g drug substance")
print(f"    all {NITRITE_ADDED:.0f} µg/g tablet of added nitrite as NBMT: {NITRITE_ADDED / nitrite_equiv(1.0):,.0f} ppm of the drug substance")

print("\nB. Control F2 (nitrite 100 ppm, no inhibitor)")
c25, c75 = np.array(DATA['F2'][1]), np.array(DATA['F2'][2])
p0 = c25[0]
print(f"    25/60: {c25.tolist()}\n    40/75: {c75.tolist()}")
print(f"    at release {p0:.0f} ppm = {nitrite_equiv(p0):.2f} µg/g tablet of nitrite, "
      f"{100 * nitrite_equiv(p0) / (NITRITE_ADDED - NITRITE_T0):.1f} % of the {NITRITE_ADDED - NITRITE_T0:.0f} µg/g lost by release")
choices = {  # 頭打ちとみなす時点(か月)
    '25/60 at 2-6, 40/75 at 1-6 (main)': ([2, 3, 6], [1, 2, 3, 6]),
    'both at 1-6':                       ([1, 2, 3, 6], [1, 2, 3, 6]),
    'both at 2-6':                       ([2, 3, 6], [2, 3, 6]),
    '25/60 at 2-3, 40/75 at 1-3 (6 months dropped)': ([2, 3], [1, 2, 3]),
}
idx = {m: i for i, m in enumerate(MONTHS)}
ratios = []
for name, (m25, m75) in choices.items():
    a, b = c25[[idx[m] for m in m25]], c75[[idx[m] for m in m75]]
    ma, mb = a.mean(), b.mean()
    r, ri = mb / ma, (mb - p0) / (ma - p0)
    se = np.sqrt(a.var(ddof=1) / len(a) / ma ** 2 + b.var(ddof=1) / len(b) / mb ** 2)   # ln 比の SE(点のばらつきから)
    ratios.append((r, ri))
    print(f"    {name}: means {ma:,.0f} (SD {a.std(ddof=1):,.0f}, n {len(a)}) and {mb:,.0f} (SD {b.std(ddof=1):,.0f}, n {len(b)}); "
          f"40/75 / 25/60 = {r:.3f}, ln ratio {np.log(r):+.3f} ± {se:.3f} ({abs(np.log(r)) / se:.1f} SE); "
          f"formed in storage {mb - p0:,.0f} / {ma - p0:,.0f} = {ri:.3f}")
    print(f"        nitrite used in storage: {nitrite_equiv(ma - p0):.1f} (25/60) and {nitrite_equiv(mb - p0):.1f} (40/75) µg/g tablet, "
          f"of {NITRITE_T0:.0f} left at release; fraction to NBMT in storage {nitrite_equiv(ma - p0) / NITRITE_T0:.2f}-1 and "
          f"{nitrite_equiv(mb - p0) / NITRITE_T0:.2f}-1 (nitrite after release < {NITRITE_LOD:.0f})")
allr = [x for pair in ratios for x in pair]
print(f"    range of the ratio over the choices (levels and amounts formed in storage): {min(allr):.2f}-{max(allr):.2f}")

print("\nC. Formulations with an inhibitor and nitrite (ratio to F2 at the same time and condition; change from release)")
print(f"    {'':5s} {'':32s} {'release/F2':>10s} | {'6 m/F2 25/60':>12s} {'6 m/F2 40/75':>12s} | {'6 m vs 0 25/60':>14s} {'6 m vs 0 40/75':>14s} | {'6 m vs 1 m 40/75':>16s}")
for k, (lab, v25, v75) in DATA.items():
    if k == 'F2':
        continue
    v25, v75 = np.array(v25), np.array(v75)
    print(f"    {k:5s} {lab:32s} {v25[0] / c25[0]:10.3f} | {100 * v25[-1] / c25[-1]:11.1f}% {100 * v75[-1] / c75[-1]:11.1f}% | "
          f"{100 * (v25[-1] / v25[0] - 1):+13.0f}% {100 * (v75[-1] / v75[0] - 1):+13.0f}% | {100 * (v75[-1] / v75[1] - 1):+15.0f}%")
one = ['F8', 'F14', 'F20']
d25 = [100 * (DATA[k][1][-1] / DATA[k][1][0] - 1) for k in one]
d75 = [100 * (DATA[k][2][-1] / DATA[k][2][0] - 1) for k in one]
d75m1 = [100 * (DATA[k][2][-1] / DATA[k][2][1] - 1) for k in one]
print(f"    1 % antioxidants (F8, F14, F20), 6 months vs release: 25/60 {min(d25):+.0f} to {max(d25):+.0f} %, 40/75 {min(d75):+.0f} to {max(d75):+.0f} %; "
      f"40/75 vs 1 month {min(d75m1):+.0f} to {max(d75m1):+.0f} % (the authors' 34-41 % 'compared to Day-0')")
asc = ['F4', 'F6', 'F8']
print(f"    ascorbic acid at release, ratio to F2: {', '.join(f'{DATA[k][1][0] / c25[0]:.2f}' for k in asc)}")

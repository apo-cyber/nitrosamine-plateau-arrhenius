"""paper-D の図(2026-09-23)。出力: ../figures/fig1_borrowing.{png,pdf,tiff}、../figures/fig2_packaging.{png,pdf,tiff}(TIFF は投稿用、1200 dpi)。

図 1(§2.2): 加速条件の頭打ちを 25 °C に借用したときの比 φ_b/φ_0 = (1+r)/(1+r e^{ΔEa (x_b - x_0)})、r = (1-φ_0)/φ_0、湿度は同じ。
図 S1(補足 S4、ファイル名は fig2): 包装内相対湿度の経路 h(t) と、競合消費モデルの厳密な経路積分
    P(t)/N0 = ∫_0^t k1(h(s)) exp(-∫_0^s κ(h(r)) dr) ds
  による 25 °C の生成量。パラメータ: φ(25/60) = 0.30、25/60 で 95 % 頭打ちまで 12 か月(κ = 0.25/月)、
  生成の湿度係数 B1 = 0.04 /%RH(paper-C の真値。Takegawa 2025 の速度の 0.038 と同じ桁)、
  ΔB = -0.0105 /%RH(Moser 2023 / Ashworth 2026 Table 2 の 40 °C の 3 湿度、code/moser_apply.py)、25 °C 一定なので ΔEa は効かない。
  経路は例示: 60 % 一定(安定性試験の保存条件そのもの)、アルミ包装 30 % 一定、ボトル 30 → 60 % へ時定数 6 か月で上昇。
配色: 図 1 は温度が順序量なので青の単色 4 段(ordinal 検査 PASS)、図 2 はカテゴリ 3 色
(青・橙・緑青、CVD PASS、緑青は背景比 2.74:1 の WARN → 線種と直接ラベルで補う)。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
import os
from pathlib import Path
from PIL import Image

OUT = Path(os.environ.get("PAPERD_FIG_DIR", Path(__file__).resolve().parent / "figures"))
OUT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
                     "savefig.dpi": 300, "font.family": "sans-serif", "axes.edgecolor": "#52514e",
                     "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
INK2, GRID = "#52514e", "#d9d8d4"
R = 8.314e-3


def xT(T): return -1.0 / (R * (T + 273.15))


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", facecolor="white"); fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    # 投稿用 TIFF: 線画は T&F の規程 1200 dpi、RGB(アルファなし)、LZW、dpi をヘッダに記録(paper-C の save_tiff と同じ)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=1200, facecolor="white"); buf.seek(0)
    Image.open(buf).convert("RGB").save(OUT / f"{stem}.tiff", compression="tiff_lzw", dpi=(1200, 1200))
    print(f"figure: {stem}.png / .pdf / .tiff")


# ---------------------------------------------------------------- 図 1
def fig1():
    phi0 = 0.30; r = (1 - phi0) / phi0
    dE = np.linspace(-30, 30, 241)
    temps = (40, 50, 60, 70); cols = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.axhspan(0.2, 1.0, color="#f0efec", zorder=0)
    ax.axhline(1.0, color=INK2, lw=0.8, zorder=1)
    ax.axvline(0.0, color=GRID, lw=0.6, zorder=1)
    for T, c in zip(temps, cols):
        ratio = (1 + r) / (1 + r * np.exp(dE * (xT(T) - xT(25))))
        ax.plot(dE, ratio, color=c, lw=2, label=f"{T} °C", zorder=3, solid_capstyle="round")
        ax.text(30.6, ratio[-1], f"{T} °C", color="#0b0b0b", fontsize=7.5, va="center", ha="left")
    for dEa in (-20, 20):
        v = (1 + r) / (1 + r * np.exp(dEa * (xT(60) - xT(25))))
        ax.plot(dEa, v, "o", ms=5, mfc="white", mec="#1c5cab", mew=1.5, zorder=4)
        tx, ty = ((-12, 3.0) if dEa < 0 else (11, 0.33))
        ax.annotate(f"60 °C at {dEa:+d} kJ/mol: {v:.2f}".replace("-", "\u2212"), (dEa, v), xytext=(tx, ty), ha="center", fontsize=7, color="#0b0b0b",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=4))
    ax.set_yscale("log"); ax.set_ylim(0.2, 5); ax.set_xlim(-30, 30)
    ax.set_yticks([0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"]); ax.minorticks_off()
    ax.set_xlabel(r"$\Delta E_a = E_{a,\mathrm{loss}} - E_{a,\mathrm{formation}}$ (kJ/mol)")
    ax.set_ylabel(r"accelerated plateau / plateau at 25 °C")
    ax.text(-29, 0.23, "accelerated study understates the long-term level", fontsize=7, color=INK2, va="bottom")
    ax.text(-29, 4.6, "accelerated study overstates it", fontsize=7, color=INK2, va="top")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", title="accelerated temperature", title_fontsize=7.5)
    fig.tight_layout(); fig.subplots_adjust(right=0.87)
    save(fig, "fig1_borrowing")


# ---------------------------------------------------------------- 図 2
def fig2():
    phi0, kap0, B1, dB = 0.30, 0.25, 0.04, -0.0105
    k10, k20 = phi0 * kap0, (1 - phi0) * kap0; B2 = B1 + dB
    k1 = lambda h: k10 * np.exp(B1 * (h - 60)); k2 = lambda h: k20 * np.exp(B2 * (h - 60))
    t = np.linspace(0, 36, 3601); dt = t[1] - t[0]
    paths = [("60 % RH throughout (storage condition)", np.full_like(t, 60.0), "#2a78d6", "-"),
             ("bottle: 30 % rising to 60 %", 60 - 30 * np.exp(-t / 6.0), "#eb6834", "--"),
             ("blister: 30 % throughout", np.full_like(t, 30.0), "#1baf7a", "-.")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    rows = []
    for lab, h, c, ls in paths:
        kap = k1(h) + k2(h); cum = np.concatenate([[0], np.cumsum(0.5 * (kap[1:] + kap[:-1]) * dt)])
        integrand = k1(h) * np.exp(-cum); P = np.concatenate([[0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dt)])
        a1.plot(t, h, color=c, ls=ls, lw=2, label=lab); a2.plot(t, P, color=c, ls=ls, lw=2, label=lab)
        a2.text(36.6, P[-1], f"{P[-1]:.3f}", fontsize=7.5, va="center", color="#0b0b0b")
        rows.append((lab, P[-1], P[np.searchsorted(t, 12)]))
    for a in (a1, a2):
        a.set_xlim(0, 36); a.set_xticks([0, 6, 12, 18, 24, 30, 36]); a.set_xlabel("months at 25 °C")
        a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)
    a1.set_ylim(0, 70); a1.set_ylabel("relative humidity in the pack (%)"); a1.set_title("(a) humidity path", loc="left")
    a2.set_ylim(0, 0.35); a2.set_ylabel(r"nitrosamine formed, $P/N_0$"); a2.set_title("(b) level formed", loc="left")
    a1.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.subplots_adjust(right=0.94)
    save(fig, "fig2_packaging")
    for lab, p36, p12 in rows:
        print(f"  {lab:40s} P/N0 at 12 mo {p12:.3f}, at 36 mo {p36:.3f}")
    print(f"  plateau fraction at constant h: 60 % {phi0:.3f}, 30 % {1 / (1 + (1 - phi0) / phi0 * np.exp(dB * (30 - 60))):.3f}")


if __name__ == "__main__":
    fig1(); fig2()

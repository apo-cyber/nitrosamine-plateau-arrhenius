"""Tables S1–S3 of the Supplementary Material, assembled from the outputs of misspec.py, slow_plateau.py and moser_sensitivity.py.
Writes supplement_tables.md (pandoc pipe tables), which is pasted into the Supplementary Material; no number is typed by hand."""
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
F = r"([+-]?\d+\.\d+)"


def rng(v, fmt="{:.3f}"):
    lo, hi = min(v), max(v)
    a, b = fmt.format(lo), fmt.format(hi)
    return a if a == b else f"{a}–{b}"


def signed(v, fmt="{:+.3f}"):
    def f(x):
        t = fmt.format(x)
        return t[1:] if float(t) == 0 else t.replace("-", "−")
    lo, hi = min(v), max(v); a, b = f(lo), f(hi)
    return a if a == b else f"{a} to {b}"


LABELS = {
    "control (no misspecification)": "The fitted model (control)",
    "(a1) mixed error cv 0.05 + floor 0.05": "(a1) Error cv 0.05 + floor 0.05",
    "(a1) absolute error floor 0.10": "(a1) Absolute error, floor 0.10",
    "(a2) σ ×1.5 at 75 % RH, ×0.5 otherwise": "(a2) $\\sigma$ × 1.5 at 75 % RH, × 0.5 at the other humidity",
    "(a2) σ ×0.5 at 75 % RH, ×1.5 otherwise": "(a2) $\\sigma$ × 0.5 at 75 % RH, × 1.5 at the other humidity",
    "(a2) σ ×1.5 at ≥ 60 °C, ×0.5 below": "(a2) $\\sigma$ × 1.5 at 60 °C and above, × 0.5 below",
    "(b) decline 10 % over the grid at 60 °C": "(b) Decline, 10 % over the grid at 60 °C",
    "(b) decline 20 % over the grid at 60 °C": "(b) Decline, 20 % over the grid at 60 °C",
    "(c1) two loss pathways, E2 ± 20": "(c1) Two loss pathways, $E_2 \\pm 20$ kJ/mol",
    "(c1) two loss pathways, E2 ± 40": "(c1) Two loss pathways, $E_2 \\pm 40$ kJ/mol",
    "(c2) two formation pathways, E1 ± 20": "(c2) Two formation pathways, $E_1 \\pm 20$ kJ/mol",
    "(c2) two formation pathways, E1 ± 40": "(c2) Two formation pathways, $E_1 \\pm 40$ kJ/mol",
}


def table_s1():
    cur = None; d = defaultdict(lambda: defaultdict(list)); order = []
    for line in (HERE / "misspec.output.txt").read_text().splitlines():
        m = re.match(r"-- (\S+ × \S+), ΔEa", line)
        if m: cur = m.group(1); continue
        m = re.match(r"\s+(\(.*?\) .*?|control .*?)\s+\| fail\s+\d+ \| cover " + F + r" \| UB/Q " + F + r" \| bias " + F
                     + r" .*? N0-unk " + F, line)
        if m and cur:
            lab = m.group(1).strip()
            if lab not in order: order.append(lab)
            d[lab][cur + " cov"].append(float(m.group(2))); d[lab]["ratio"].append(float(m.group(3)))
            d[lab]["bias"].append(float(m.group(4))); d[lab]["n0"].append(float(m.group(5)))
    out = ["| Data generated with | Coverage, 2 × 2 | Coverage, 4 × 2 | Coverage without $N_0$ (Section 4.2) | Median $\\ln\\hat Q - \\ln Q$ | Median bound / level |",
           "|---|---|---|---|---|---|"]
    for lab in order:
        r = d[lab]
        out.append(f"| {LABELS[lab]} | {rng(r['2 × 2 cov'])} | {rng(r['4 × 2 cov'])} | {rng(r['n0'])} | {signed(r['bias'])} | {rng(r['ratio'], '{:.2f}')} |")
    return "\n".join(out)


def table_s2():
    cur = None; d = defaultdict(lambda: defaultdict(list)); taus = []
    for line in (HERE / "slow_plateau.output.txt").read_text().splitlines():
        m = re.match(r"-- (\S+ × \S+)$", line)
        if m: cur = m.group(1); continue
        m = re.match(r"τ95\s+(\d+) u\s+" + F + r" \(price " + F + r"\) ΔEa\s+[+-]\d+ \| fail\s+\d+ \| Q " + F + r" \(" + F + r"\) \| 2nd "
                     + F + r" \(" + F + r"\) \| plateau " + F + r" \(" + F + r"\)", line)
        if m and cur:
            tau = int(m.group(1))
            if tau not in taus: taus.append(tau)
            k = d[(cur, tau)]; k["u"] = m.group(2); k["price"] = m.group(3)
            k["q"].append(float(m.group(4))); k["qr"].append(float(m.group(5))); k["p"].append(float(m.group(8))); k["pr"].append(float(m.group(9)))
    out = ["| Time to 95 % of the plateau at 25 °C (months) | $u$ | $1/(1 - e^{-u})$ | 2 × 2: bound on the 36-month level | 2 × 2: bound on the plateau | 4 × 2: bound on the 36-month level | 4 × 2: bound on the plateau |",
           "|---|---|---|---|---|---|---|"]
    for tau in taus:
        a, b = d[("2 × 2", tau)], d[("4 × 2", tau)]
        cell = lambda k, c, r: f"{rng(k[c])} ({rng(k[r], '{:.2f}')})"
        out.append(f"| {tau} | {float(a['u']):.2f} | {float(a['price']):.3f} | {cell(a, 'q', 'qr')} | {cell(a, 'p', 'pr')} | {cell(b, 'q', 'qr')} | {cell(b, 'p', 'pr')} |")
    return "\n".join(out)


def table_s3():
    rows = []; cur = None
    for line in (HERE / "moser_sensitivity.output.txt").read_text().splitlines():
        m = re.match(r"-- \((\d)\) (.*)$", line)
        if m: cur = dict(lab=m.group(2), ub=[], ratio=[], dEa=[]); rows.append(cur); continue
        m = re.match(r"\s+ΔEa " + F + r" ± " + F + r" kJ/mol, ΔB " + F + r" per % RH, cv " + F + r"; plateau at 25/60 " + F
                     + r"; first-order bound \((t3|z)\) " + F, line)
        if m: cur.update(dEa=float(m.group(1)), se=float(m.group(2)), dB=float(m.group(3)), cv=float(m.group(4)), phi=float(m.group(5)), q=m.group(6),
                         fo=float(m.group(7)), dEa_up=[]); continue
        m = re.match(r"\s+m4\s+\d+ \|.*?calibrated bound on φ\(25/60\) " + F + r" .*?, " + F + r" × borrowed \| calibrated upper limit on ΔEa " + F, line)
        if m: cur["ub"].append(float(m.group(1))); cur["ratio"].append(float(m.group(2))); cur["dEa_up"].append(float(m.group(3)))
    out = ["| Analysis | $\\Delta E_a$ (kJ/mol) | $\\Delta B$ (per % RH) | Plateau at 25 °C / 60 % RH | First-order bound | Calibrated bound | Times the borrowed plateau | Upper limit on $\\Delta E_a$ (kJ/mol) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lab = (r["lab"].replace("as in Section 5: cv from the 40 °C pairs", "Section 5: relative error estimated from the 40 °C pairs (0.137)")
               .replace("cv fixed", "Relative error fixed at").replace("40 °C plateau = mean", "40 °C plateau the geometric mean of 4 and 13 weeks")
               .replace("40 °C plateau = 4-week value", "40 °C plateau the 4-week value"))
        out.append(f"| {lab} | ${r['dEa']:+.1f} \\pm {r['se']:.1f}$ | ${r['dB']:+.4f}$ | {r['phi']:.3f} | {r['fo']:.3f} ({'$t_3$' if r['q'] == 't3' else '$z$'}) |"
                   f" {rng(r['ub'])} | {rng(r['ratio'], '{:.2f}')} | {signed(r['dEa_up'], '{:+.0f}')} |")
    return "\n".join(out)


if __name__ == "__main__":
    text = "\n\n".join(["<!-- Table S1: misspec.output.txt -->", table_s1(), "<!-- Table S2: slow_plateau.output.txt -->", table_s2(),
                        "<!-- Table S3: moser_sensitivity.output.txt -->", table_s3()])
    (HERE / "supplement_tables.md").write_text(text + "\n")
    print(text)

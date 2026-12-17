"""Recompute the published statistics and redraw figures 3 to 6 of the paper from data/.

  python scripts/make_figures.py        writes to results/figures/

Figure 1 of the paper is a drawing and figure 2 is a code listing, so neither is made here.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
    }
)


def panel_letter(ax, letter, dx):
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- statistics
T6 = pd.read_csv(DATA / "timings.csv")
S = json.load(open(DATA / "summary.json"))
L = ["C++", "Rust", "Numba", "Julia", "Go", "NumPy"]
W = T6[T6.kind == "warm"].copy()
W["block"] = W.groupby("code").cumcount() // 3
B = W.groupby(["block", "code"]).total.median().unstack()[L]
rg = np.random.default_rng(1)


def ratio(a, b, M=B):
    r = np.log(M[a] / M[b]).values
    bs = np.exp([np.median(rg.choice(r, len(r))) for _ in range(5000)])
    return np.exp(np.median(r)), *np.percentile(bs, [2.5, 97.5])


print("ratio to C++")
RT = {k: ratio(k, "C++") for k in L[1:]}
[print(k, "%.2f (%.2f-%.2f)" % v) for k, v in RT.items()]
print("NumPy over")
RN = {k: ratio("NumPy", k) for k in L[:-1]}
[print(k, "%.2f (%.2f-%.2f)" % v) for k, v in RN.items()]
print("Rust vs Numba, Julia", ratio("Numba", "Rust"), ratio("Julia", "Rust"), ratio("Julia", "Numba"))
m = W.groupby("code")[["total", "variation", "physics", "selection"]].median().loc[L]
m["other_us"] = W.assign(o=W.total - W.physics).groupby("code").o.median() / 0.1806
m["phys_us"] = m.physics / 0.1806
print(m.round(3))
print(
    "phys ratio to C++",
    (m.physics / m.physics["C++"]).round(2).to_dict(),
    "sel",
    (m.selection / m.selection["C++"]).round(2).to_dict(),
)
two = T6[T6.kind == "two"].groupby("code").total.median()
print("speedup 2", (m.total / two).round(2).to_dict())
cold = T6[T6.kind == "cold"].groupby("code").wall.median()
print(cold.round(2).to_dict())
su = {k: cold[k] - m.total[k] for k in L}
su["Numba cached"] = cold["Numba cached"] - m.total["Numba"]
bld = {
    "C++": np.median(S["build"]["C++"]),
    "Rust": np.median(S["build"]["Rust"]),
    "Go": np.median(S["build"]["Go"]),
}
print("startup", su, "build", bld)
for k in ("Numba", "Julia", "Numba cached"):
    t = m.total[k.split()[0]]
    print("break-even vs NumPy", k, (su[k] - su["NumPy"]) / (m.total["NumPy"] - t))
for k in ("C++", "Rust", "Go"):
    print("break-even vs NumPy", k, (su[k] + bld[k] - su["NumPy"]) / (m.total["NumPy"] - m.total[k]))
print("C++ vs Numba cumulative", (bld["C++"] + su["C++"] - su["Numba"]) / (m.total["Numba"] - m.total["C++"]))
sc = T6[T6.kind == "scale"].groupby(["pop", "code"]).total.median().unstack()[L]
print(sc.round(3))
print((sc.div(sc["C++"], axis=0)).round(2))
print("slopes 400+", {k: round(np.polyfit(np.log(sc.index[3:]), np.log(sc[k].iloc[3:]), 1)[0], 2) for k in L})
fl = T6[T6.kind == "flags"].copy()
fl["block"] = fl.groupby("code").cumcount() // 3
FB = fl.groupby(["block", "code"]).total.median().unstack()
for a, b in (
    ("C++ clang", "C++"),
    ("Rust", "C++ clang"),
    ("Rust", "C++"),
    ("C++ fused multiply-add", "C++"),
    ("C++ fast-math", "C++"),
    ("C++ generic CPU", "C++"),
    ("Rust generic CPU", "Rust"),
    ("Go generic CPU", "Go"),
    ("Julia no bounds checks", "Julia"),
):
    print(a, "/", b, "%.2f (%.2f-%.2f)" % ratio(a, b, FB))

# ---------------------------------------------------------------- figures
COL = {
    "C++": "#222222",
    "Rust": "#C8452B",
    "Numba": "#1F6FB2",
    "Julia": "#7B3FA0",
    "Go": "#00857A",
    "NumPy": "#B07A00",
}
MK = {"C++": "s", "Rust": "D", "Numba": "o", "Julia": "^", "Go": "v", "NumPy": "P"}
Z = np.load(DATA / "agreement.npz")
A = {k: Z[k.replace("+", "p")] for k in L}
for c in T6.columns[5:]:
    T6[c] = T6[c].astype(float)
W = T6[T6.kind == "warm"]
fig, ax = plt.subplots(
    2,
    5,
    figsize=(6.5, 3.3),
    sharex=True,
    sharey="row",
    gridspec_kw=dict(height_ratios=[1.15, 1], wspace=0.1, hspace=0.12),
)
for j, k in enumerate(L[1:]):
    x, y = A["C++"][:, 2], A[k][:, 2]
    r = np.abs(y - x) / x
    rr = np.where(r == 0, 3e-17, r)
    u, v = ax[0, j], ax[1, j]
    u.plot([1.5, 20], [1.5, 20], color="k", lw=0.8, zorder=1)
    u.scatter(x, y, s=4, color=COL[k], marker=MK[k], lw=0, alpha=0.5, zorder=2)
    v.scatter(x, rr, s=4, color=COL[k], marker=MK[k], lw=0, alpha=0.35)
    u.set(xscale="log", yscale="log", xlim=(1.5, 20), ylim=(1.5, 20), title=k)
    v.set(yscale="log", ylim=(1.2e-17, 2e-13))
    v.axhline(np.finfo(float).eps, color="k", lw=0.8, ls="--")
    v.text(
        0.5,
        0.93,
        "%.0f%% identical" % (100 * (r == 0).mean()),
        transform=v.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
for q in ax.flat:
    q.minorticks_off()
for q in ax[0]:
    q.set_yticks([2, 5, 10], ["2", "5", "10"])
for q in ax[1]:
    q.set_yticks(
        [3e-17, 1e-16, 1e-15, 1e-14, 1e-13], ["0", "$10^{-16}$", "$10^{-15}$", "$10^{-14}$", "$10^{-13}$"]
    )
    q.set_xticks([2, 5, 10], ["2", "5", "10"])
ax[0, 0].set_ylabel("O/F error (%)")
ax[1, 0].set_ylabel("Relative difference")
ax[1, 2].set_xlabel("O/F error from C++ (%)")
fig.savefig(OUT / "fig3_agreement.png")
plt.close(fig)

fig, ax = plt.subplots(
    1, 2, figsize=(6.5, 2.6), gridspec_kw=dict(wspace=0.12, width_ratios=[1.15, 1]), sharey=True
)
rg = np.random.default_rng(0)
for i, k in enumerate(L[::-1]):
    h = W[W.code == k]
    ax[0].scatter(
        h.total, i + rg.uniform(-0.16, 0.16, len(h)), s=10, color=COL[k], marker=MK[k], lw=0, alpha=0.65
    )
    md = h.total.median()
    ax[0].plot([md] * 2, [i - 0.3, i + 0.3], color="k", lw=1.6)
    ax[0].annotate(
        "%.2f s" % md, (h.total.max(), i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8
    )
    x0 = 0
    for c, ht in (("physics", ""), ("selection", "////"), ("variation", "xxxx")):
        w = h[c].median()
        ax[1].barh(
            i,
            w,
            left=x0,
            height=0.62,
            color=COL[k] if not ht else "white",
            edgecolor=COL[k],
            hatch=ht,
            lw=0.7,
        )
        x0 += w
ax[0].set(xscale="log", xlim=(0.4, 6.5), xlabel="Search time (s)", title="Total, 30 repeats")
ax[0].set_xticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"])
ax[0].minorticks_off()
ax[0].set_yticks(range(6), L[::-1])
ax[0].set_ylim(-0.6, 5.6)
ax[1].set(xlabel="Median time (s)", title="By step")
ax[1].legend(
    handles=[
        Patch(fc=".4", ec=".4"),
        Patch(fc="white", ec=".4", hatch="////"),
        Patch(fc="white", ec=".4", hatch="xxxx"),
    ],
    labels=["Physics model", "Sorting and selection", "Crossover and mutation"],
    loc="upper right",
)
for q, l in zip(ax, "ab"):
    panel_letter(q, l, dx=-0.06 if l == "b" else -0.15)
fig.savefig(OUT / "fig4_time.png")
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw=dict(wspace=0.5))
n = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200, 500])
tot = m.total
cum = {}
for k in L:
    c = bld.get(k, 0) + su[k] + n * tot[k]
    cum[k] = c
    ax[0].plot(n, c, color=COL[k], marker=MK[k], ms=3.5, lw=1.2)
    s = T6[(T6.kind == "scale") & (T6.code == k)].groupby("pop").total
    md = s.median()
    ax[1].plot(md.index, md, color=COL[k], marker=MK[k], ms=3.5, lw=1.2)
    ax[1].vlines(md.index, s.min(), s.max(), color=COL[k], lw=1)
print({k: v[[0, 4, 7]].round(1) for k, v in cum.items()})


def ends(a, x, vals, gap):
    o = sorted(vals, key=vals.get)
    y = [np.log10(vals[k]) for k in o]
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] + gap)
    sh = np.mean([np.log10(vals[k]) for k in o]) - np.mean(y)
    for k, v in zip(o, y):
        a.annotate(
            k,
            (x, vals[k]),
            xytext=(x * 1.35, 10 ** (v + sh)),
            color=COL[k],
            fontsize=8,
            va="center",
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-", lw=0.4, color=COL[k], shrinkA=0, shrinkB=2),
        )


ends(ax[0], 500, {k: cum[k][-1] for k in L}, 0.21)
ends(ax[1], 1600, {k: sc[k].iloc[-1] for k in L}, 0.21)
ax[0].set(
    xscale="log",
    yscale="log",
    xlabel="Number of searches",
    ylabel="Total time (s)",
    title="From source code to results",
    xlim=(0.9, 560),
)
ax[0].set_xticks([1, 10, 100], ["1", "10", "100"])
ax[0].set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
ax[1].set(
    xscale="log",
    yscale="log",
    xlabel="Population",
    ylabel="Time of one restart (s)",
    title="Scaling",
    xlim=(45, 1800),
)
ax[1].set_xticks([50, 100, 200, 400, 800, 1600], ["50", "100", "200", "400", "800", "1600"])
ax[1].set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
ax[1].tick_params(axis="x", which="minor", length=0)
for q, l in zip(ax, "ab"):
    panel_letter(q, l, dx=-0.2)
fig.savefig(OUT / "fig5_startup.png")
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw=dict(wspace=0.42, width_ratios=[1.1, 1]))
P = [
    ("C++ fast-math", "C++", "C++: relaxed arithmetic"),
    ("C++ generic CPU", "C++", "C++: generic CPU"),
    ("C++ fused multiply-add", "C++", "C++: fused multiply-add"),
    ("C++ clang", "C++", "C++: Clang, not GCC"),
    ("Rust generic CPU", "Rust", "Rust: generic CPU"),
    ("Go generic CPU", "Go", "Go: generic CPU"),
    ("Julia no bounds checks", "Julia", "Julia: no bounds checks"),
]
for i, (a_, b_, l) in enumerate(P[::-1]):
    r, lo_, hi_ = ratio(a_, b_, FB)
    ax[0].plot([lo_, hi_], [i, i], color=COL[b_], lw=1.6)
    ax[0].scatter([r], [i], color=COL[b_], marker=MK[b_], s=26, zorder=3)
ax[0].axvline(1, color="k", lw=0.8, ls="--")
ax[0].set_yticks(range(7), [p[2] for p in P[::-1]])
ax[0].set(
    xlabel="Time relative to standard build", title="Build settings", xlim=(0.62, 1.28), ylim=(-0.6, 6.6)
)
off = {
    "C++": (4, -12),
    "Rust": (6, -3),
    "Numba": (-6, 6),
    "Julia": (-6, -11),
    "Go": (-8, 5),
    "NumPy": (7, -3),
}
for k in L:
    ax[1].scatter(S["loc"][k], tot[k], color=COL[k], marker=MK[k], s=34)
    ax[1].annotate(
        k,
        (S["loc"][k], tot[k]),
        xytext=off[k],
        textcoords="offset points",
        color=COL[k],
        fontsize=8,
        ha="left" if off[k][0] > 0 else "right",
    )
ax[1].set(
    xlabel="Lines of code",
    ylabel="Search time (s)",
    title="Code size and speed",
    xlim=(240, 530),
    ylim=(0, 3.8),
)
for q, l in zip(ax, "ab"):
    panel_letter(q, l, dx=-0.62 if l == "a" else -0.2)
fig.savefig(OUT / "fig6_settings.png")
plt.close(fig)

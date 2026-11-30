"""Figures for the report (static PDF + PNG)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed categorical order: one color per strategy, always the same.
COL = {
    "Two-model uplift": "#257de0",       # blue
    "Conversion": "#f47230",             # orange
    "Interaction uplift": "#00b894",     # aqua
    "GBM two-model (robustness)": "#6a4ce2",  # violet
    "Random": "#8a8a8a",
}
MARK = {"Two-model uplift": "o", "Conversion": "s",
        "Interaction uplift": "^", "GBM two-model (robustness)": "D"}
INK, GRID, AXIS = "#2b2b2b", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.dpi": 300,
    "lines.linewidth": 1.6,
})


def _save(fig, path):
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.png")
    plt.close(fig)


def pp(x):
    return 100 * np.asarray(x)


NICE = {"age_group": "Age", "gender": "Gender", "children_grp": "Children",
        "store": "Store", "freq": "Purchase freq."}
GLAB = {"F": "Female", "M": "Male"}


def forest(subs, path, overall, hetero=None):
    """Subgroup treatment effects (percentage points) with 95% CIs."""
    rows, labels, heads = [], [], []
    for by, s in subs.items():
        lab = NICE[by]
        if hetero is not None:
            pv = hetero[by]["p_value"]
            lab += f" (p={pv:.3f})" if pv >= 0.001 else " (p<0.001)"
        heads.append((len(rows), lab))
        for _, r in s.iterrows():
            rows.append(r)
            labels.append(GLAB.get(str(r[by]), str(r[by])))
    n = len(rows) + len(heads)
    fig, ax = plt.subplots(figsize=(1.75, 0.135 * n + 0.4))
    y, yt, yl = n - 1, [], []
    hi = 0
    for i, r in enumerate(rows):
        for start, h in heads:
            if start == i:
                ax.text(-0.02, y, h, transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontweight="bold", fontsize=7)
                y -= 1
        ax.plot(pp([r["lo"], r["hi"]]), [y, y], color=COL["Two-model uplift"],
                lw=1.4, solid_capstyle="round")
        ax.plot(pp(r["ate"]), y, "o", color=COL["Two-model uplift"], ms=4,
                mec="white", mew=0.8)
        yt.append(y)
        yl.append(f"{labels[i]} ({int(r['n'] / 1000)}k)")
        hi = max(hi, pp(r["hi"]))
        y -= 1
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.axvline(pp(overall), color=INK, lw=0.8, ls="--")
    ax.text(pp(overall), n - 0.3, " overall", fontsize=6.5, va="bottom")
    ax.set_yticks(yt, yl)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.8, n)
    ax.set_xlabel("SMS effect on visit prob. (pp), 95% CI")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def interaction_coefs(tab, path):
    t = tab[tab["term"] != "T"].copy()
    t["name"] = t["term"].str.replace("T:", "", regex=False)
    t = t.sort_values("coef")
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    y = np.arange(len(t))
    sig = t["p_value"] < 0.05
    for yi, (_, r), s in zip(y, t.iterrows(), sig):
        c = COL["Interaction uplift"] if s else "#a8a8a8"
        ax.plot([r["lo"], r["hi"]], [yi, yi], color=c, lw=1.4)
        ax.plot(r["coef"], yi, "o", color=c, ms=4, mec="white", mew=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_yticks(y, t["name"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"Interaction coefficient $\delta_j$ (log-odds), 95% CI")
    _save(fig, path)


def uplift_curves(curves, rnd, ate_test, path):
    fig, ax = plt.subplots(figsize=(2.35, 2.25))
    ax.fill_between(pp(rnd.k), pp(rnd.lo), pp(rnd.hi), color=COL["Random"],
                    alpha=0.18, lw=0)
    ax.plot(pp(rnd.k), pp(rnd["mean"]), color=COL["Random"], lw=1.2,
            ls="--", label="Random")
    for name in ["Two-model uplift", "Interaction uplift", "Conversion",
                 "GBM two-model (robustness)"]:
        c = curves[name]
        ls = ":" if "GBM" in name else "-"
        ax.plot(pp(c.k), pp(c.ate), color=COL[name], ls=ls, marker=MARK[name],
                ms=3, mec="white", mew=0.5,
                label=name.replace(" (robustness)", ""))
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Budget k: % of customers texted")
    ax.set_ylabel("uplift@k (pp)")
    ax.set_xlim(3, 101)
    ax.set_ylim(-0.4, 1.4)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2),
              ncol=2, handlelength=2.0, columnspacing=0.8, fontsize=6.5)
    _save(fig, path)


def deciles(cal, path):
    names = ["Conversion", "Two-model uplift", "Interaction uplift"]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 1.8))
    w = 0.27
    x = np.arange(1, 11)
    for i, n in enumerate(names):
        d = cal[n].sort_values("decile")
        off = (i - 1) * w
        axes[0].bar(x + off, pp(d.observed), width=w - 0.03, color=COL[n],
                    label=n, edgecolor="white", linewidth=0.5)
        axes[0].errorbar(x + off, pp(d.observed),
                         yerr=[pp(d.observed - d.lo), pp(d.hi - d.observed)],
                         fmt="none", ecolor=INK, elinewidth=0.5, capsize=0)
        ls = "--" if n == "Interaction uplift" else "-"
        axes[1].plot(x, pp(d.base_rate), color=COL[n], marker=MARK[n], ms=3.5,
                     mec="white", mew=0.5, label=n, ls=ls)
    axes[0].axhline(0, color=AXIS, lw=0.8)
    axes[0].set_title("(a) Observed SMS effect")
    axes[0].set_ylabel("Effect (pp), 95% CI")
    axes[1].set_title("(b) Visit rate without SMS")
    axes[1].set_ylabel("Control visit rate (%)")
    for a in axes:
        a.set_xticks(x)
        a.set_xlabel("Score decile (1 = top-ranked)")
    axes[0].grid(axis="x", visible=False)
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=2)
    _save(fig, path)

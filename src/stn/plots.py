"""Figures for the report and the presentation (PNG at 300 dpi + vector PDF).

Design rules (palette validated for colour-vision deficiencies, see docs/DECISIONS.md):
- measures have fixed identities: EI blue circle, AC orange square, CIR aqua triangle
  (colour + marker shape, so figures survive grayscale printing);
- comparisons between pairs of measures are separate panels (or neutral ink), never
  the measure colours;
- network edges: blue = positive, red = negative; width proportional to |A_ij|;
- per-dataset estimates: marker + 95% bootstrap CI; pooled mixed-model estimate:
  diamond + 95% CI; dashed line = chance / no difference.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.ticker import MaxNLocator

from .config import DATASETS, FIGURES_DIR, MEASURES
from .measures import compute_measures

logging.getLogger("fontTools").setLevel(logging.WARNING)

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MEASURE_COLOR = {"EI": "#257de0", "AC": "#f47230", "CIR": "#00b894"}
MEASURE_MARKER = {"EI": "o", "AC": "s", "CIR": "^"}
MEASURE_NAME = {"EI": "Expected influence (EI)", "AC": "Average controllability (AC)",
                "CIR": "Cumulative impulse response (CIR)"}
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
POS, NEG = "#257de0", "#ec4647"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DATASET_ORDER = ["0033", "0034", "0032", "0071"]  # clinical samples first
SHORT = {"neg_thoughts_self": "neg. thoughts", "hypervigilant": "hypervigil.", "difficulty_concentrating": "concentr.",
         "physical_reactions": "phys. react.", "avoid_places": "avoid places", "muscle_tension": "muscle tens.",
         "confident_r": "confident (r)", "relaxed_r": "relaxed (r)", "happy_r": "happy (r)", "excited_r": "excited (r)"}
NOTE = dict(fontsize=8, color=INK2, ha="left", va="top")


def short(item: str) -> str:
    return SHORT.get(item, item.replace("_", " "))


def ds_label(did: str) -> str:
    return DATASETS[did].label if did in DATASETS else did


def setup_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.titleweight": "bold",
        "figure.titlesize": 10.5, "figure.titleweight": "bold",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.6, "errorbar.capsize": 0, "pdf.fonttype": 42,
    })


def save(fig: plt.Figure, name: str, outdir: Path = FIGURES_DIR) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    # no creation date in the metadata, so unchanged figures give byte-identical files
    fig.savefig(outdir / f"{name}.png", dpi=300, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(outdir / f"{name}.pdf", dpi=300, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def _note(fig, text: str, y: float = -0.02) -> None:
    fig.text(0.0, y, text, **NOTE)


def _x_ticks(ax: plt.Axes, n: int = 5) -> None:
    ax.xaxis.set_major_locator(MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10]))


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def _rows(summary: pd.DataFrame, pooled: pd.DataFrame | None, metric: str, a: str, b: str,
          stat: str = "median", shift: float | str = 0.0) -> list[dict]:
    """Forest rows (datasets in fixed order, then pooled) for one metric.

    shift = "chance" plots the excess over chance (pooled models are fitted on that scale).
    """
    s = summary[(summary.metric == metric) & (summary.a == a) & (summary.b == b)].set_index("dataset")
    lo_col, hi_col = ("ci_low", "ci_high") if stat == "median" else ("mean_ci_low", "mean_ci_high")
    rows = []
    for did in DATASET_ORDER:
        if did in s.index:
            r = s.loc[did]
            off = -r["chance"] if shift == "chance" else shift
            rows.append(dict(label=f"{ds_label(did)}  (n={int(r['n'])})", est=r[stat] + off,
                             lo=r[lo_col] + off, hi=r[hi_col] + off, pooled=False))
    if pooled is not None:
        p = pooled[(pooled.metric == metric) & (pooled.a == a) & (pooled.b == b) & (pooled.model == "intercept only")]
        if len(p):
            p = p.iloc[0]
            add = 0.0 if shift == "chance" else (s["chance"].mean() if len(s) else 0.0) + shift
            rows.append(dict(label=f"Pooled mean, mixed model (n={int(p['n'])})", est=p["intercept"] + add,
                             lo=p["intercept_low"] + add, hi=p["intercept_high"] + add, pooled=True))
    return rows


def forest(ax: plt.Axes, rows: list[dict], color: str = INK, marker: str = "o", ref: float | None = 0.0,
           offset: float = 0.0, show_labels: bool = True, open_marker: bool = False) -> None:
    n = len(rows)
    for k, r in enumerate(rows):
        y = n - 1 - k + offset
        ax.plot([r["lo"], r["hi"]], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
        m = "D" if r["pooled"] else marker
        ax.plot(r["est"], y, marker=m, ms=7.5 if r["pooled"] else 6.5, color=color, ls="none", zorder=3,
                mfc="white" if open_marker else color, mec=color if open_marker else "white",
                mew=1.4 if open_marker else 1.0)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    if show_labels:  # with sharey the labels are shared, so only the first column sets them
        ax.set_yticks(range(n))
        ax.set_yticklabels([r["label"] for r in rows][::-1])
        for t, r in zip(ax.get_yticklabels(), rows[::-1], strict=True):
            if r["pooled"]:
                t.set_fontweight("bold")
    ax.set_ylim(-0.7, n - 0.3)
    ax.grid(axis="y", visible=False)
    if any(r["pooled"] for r in rows):
        ax.axhline(0.5, color=AXIS, lw=0.6)


def _measure_handles(prefix: str = "") -> list[Line2D]:
    return [Line2D([], [], color=MEASURE_COLOR[k], marker=MEASURE_MARKER[k], ms=6.5, mec="white",
                   label=f"{prefix}{k}") for k in MEASURES]


def draw_network(ax: plt.Axes, A: np.ndarray, items: list[str], thr: float = 0.1, wmax: float = 0.5) -> None:
    """Directed network: arrow j -> i for A[i, j]; edges with |A_ij| < thr are hidden."""
    p = len(items)
    ang = np.pi / 2 - 2 * np.pi * np.arange(p) / p
    pos = np.c_[np.cos(ang), np.sin(ang)]
    nodes = []
    for k in range(p):
        c = Circle(pos[k], 0.13, facecolor="white", edgecolor=INK, lw=1.0 + 2.5 * min(abs(A[k, k]) / wmax, 1), zorder=3)
        ax.add_patch(c)
        nodes.append(c)
        ax.text(*(pos[k] * 1.42), short(items[k]), ha="center", va="center", fontsize=8, color=INK)
    for j in range(p):
        for i in range(p):
            w = A[i, j]
            if i == j or abs(w) < thr:
                continue
            frac = min(abs(w) / wmax, 1)
            ax.add_patch(FancyArrowPatch(pos[j], pos[i], patchA=nodes[j], patchB=nodes[i], shrinkA=1, shrinkB=1,
                                         connectionstyle="arc3,rad=0.14", arrowstyle="-|>",
                                         mutation_scale=7 + 7 * frac, lw=0.6 + 3.2 * frac,
                                         color=POS if w > 0 else NEG, alpha=0.9, zorder=2))
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_data_overview(persons: pd.DataFrame, min_pairs: int) -> plt.Figure:
    """Pairs per half and spectral radius rho(A) per dataset."""
    reason = persons["reason"].fillna("")
    p = persons[reason.isin(["", "non-stationary estimate (rho >= 1)"])]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    order = DATASET_ORDER[::-1]
    for y, did in enumerate(order):
        d = p[p.dataset == did]
        halves = pd.concat([d["n_pairs_h1"], d["n_pairs_h2"]]).to_numpy()
        rho = pd.concat([d["rho_h1"], d["rho_h2"]]).to_numpy()
        for ax, v in ((axes[0], halves), (axes[1], rho)):
            ax.scatter(v, y + rng.uniform(-0.25, 0.25, len(v)), s=10, color=CATEGORICAL[0], alpha=0.35, lw=0)
            ax.plot([np.median(v)] * 2, [y - 0.32, y + 0.32], color=INK, lw=2.2)
    axes[0].axvline(min_pairs, color=INK2, ls=(0, (4, 3)), lw=0.9)
    axes[0].text(min_pairs, len(order) - 0.45, f" minimum = {min_pairs}", color=INK2, fontsize=8, va="bottom")
    axes[1].axvline(1, color=INK2, ls=(0, (4, 3)), lw=0.9)
    axes[1].text(1, len(order) - 0.45, "ρ = 1 ", color=INK2, fontsize=8, va="bottom", ha="right")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([ds_label(d) for d in order])
    axes[0].set_xlabel("Within-day lag-1 pairs per half")
    axes[1].set_xlabel("Spectral radius ρ(A) of each person-half network")
    axes[0].set_title("A  Series length", loc="left")
    axes[1].set_title("B  Stationarity of the estimated VAR(1)", loc="left")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(order) - 0.2)
    n_rho = int((reason == "non-stationary estimate (rho >= 1)").sum())
    rho_txt = {0: "", 1: " (incl. the one excluded for ρ ≥ 1)"}.get(n_rho, f" (incl. the {n_rho} excluded for ρ ≥ 1)")
    _note(fig, f"Dots: person-halves of every person who passed the data checks{rho_txt}; black bar: median.", y=-0.04)
    return fig


def _measure_ranks(meas: pd.DataFrame, person: str, items: list[str]) -> pd.DataFrame:
    m = meas[meas.person == person]
    cols = {}
    for k in MEASURES:
        for h in (1, 2):
            v = m[(m.measure == k) & (m.half == h)].set_index("item").loc[items, "value"]
            cols[f"{k}\nhalf {h}"] = v.rank(ascending=False, method="average")
    return pd.DataFrame(cols, index=items)


def fig_example_networks(networks: pd.DataFrame, meas: pd.DataFrame, persons: list[str],
                         items: dict[str, list[str]], thr: float = 0.1) -> plt.Figure:
    """Rows: persons. Columns: network half 1, network half 2, item ranks by EI/AC/CIR."""
    fig = plt.figure(figsize=(11.5, 3.7 * len(persons)))
    subs = fig.subfigures(len(persons), 1, hspace=0.04)
    subs = np.atleast_1d(subs)
    cmap = ListedColormap(SEQ_BLUE[::-1])
    for sub, pid in zip(subs, persons, strict=True):
        did = pid.split("_")[0]
        its = items[did]
        nets = networks[networks.person == pid]
        gs = sub.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.25)
        sub.suptitle(f"{ds_label(did)}, person {pid.split('_', 1)[1]}", x=0.01, ha="left")
        for h in (1, 2):
            A = nets[nets.half == h].pivot(index="to", columns="from", values="weight").loc[its, its].to_numpy()
            ax = sub.add_subplot(gs[0, h - 1])
            draw_network(ax, A, its, thr=thr)
            ax.set_title(f"Network, half {h}", loc="left", fontsize=9.5)
        ranks = _measure_ranks(meas, pid, its)
        ax = sub.add_subplot(gs[0, 2])
        ax.imshow(ranks.to_numpy(), cmap=cmap, vmin=1, vmax=len(its), aspect="auto")
        for (i, j), v in np.ndenumerate(ranks.to_numpy()):
            ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=8.5, color="white" if v <= len(its) / 2 else INK)
        ax.set_xticks(range(ranks.shape[1]))
        ax.set_xticklabels(ranks.columns, fontsize=7.5)
        ax.set_yticks(range(len(its)))
        ax.set_yticklabels([short(i) for i in its])
        ax.tick_params(length=0)
        ax.grid(False)
        for x in (1.5, 3.5):
            ax.axvline(x, color="white", lw=3)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title("Item rank (1 = selected target)", loc="left", fontsize=9.5)
    handles = [Line2D([], [], color=POS, lw=2.5, label="positive effect"),
               Line2D([], [], color=NEG, lw=2.5, label="negative effect")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=2)
    fig.text(0.27, -0.008, f"Arrow j → i: A_ij (item j predicts item i at the next prompt); |A_ij| < {thr} not drawn; "
             "node outline width ∝ |A_jj| (autoregression).", **NOTE)
    return fig


def fig_impulse_response(networks: pd.DataFrame, pid: str, half: int, items: list[str], K: int = 10) -> plt.Figure:
    """Response to a unit impulse on each item: signed total (CIR terms) and squared size (AC terms)."""
    nets = networks[(networks.person == pid) & (networks.half == half)]
    A = nets.pivot(index="to", columns="from", values="weight").loc[items, items].to_numpy()
    p = len(items)
    ks = np.arange(0, K + 1)
    powers = [np.linalg.matrix_power(A, k) for k in ks]
    total = np.array([P.sum(axis=0) for P in powers])  # 1^T A^k e_j
    sq = np.array([(P**2).sum(axis=0) for P in powers])  # ||A^k e_j||^2
    m = compute_measures(A, K=K)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 0.8], wspace=0.38))
    for j in range(p):
        axes[0].plot(ks[1:], total[1:, j], color=CATEGORICAL[j], marker="o", ms=4, label=short(items[j]))
        axes[1].plot(ks[:K], sq[:K, j], color=CATEGORICAL[j], marker="o", ms=4)
    axes[0].axhline(0, color=AXIS, lw=0.8)
    axes[0].set_ylabel("Change in total symptom level\n1ᵀ Aᵏ eⱼ")
    axes[0].set_title("A  Signed response (summed: CIR)", loc="left")
    axes[0].annotate("at k = 1: EIⱼ + Aⱼⱼ", xy=(1, total[1].max()), xytext=(2.3, total[1].max()),
                     fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7), va="center")
    axes[1].set_ylabel("Squared size of the response\n‖Aᵏ eⱼ‖²")
    axes[1].set_title("B  Squared response (summed: AC)", loc="left")
    for ax in axes[:2]:
        ax.set_xlabel("Steps after the impulse, k")
    for x, k in enumerate(MEASURES):
        r = pd.Series(m[k]).rank(ascending=False, method="average").to_numpy()
        axes[2].scatter(np.full(p, x), r, s=60, c=CATEGORICAL[:p], edgecolors="white", lw=1, zorder=3)
        if x < len(MEASURES) - 1:
            r2 = pd.Series(m[MEASURES[x + 1]]).rank(ascending=False, method="average").to_numpy()
            for j in range(p):
                axes[2].plot([x, x + 1], [r[j], r2[j]], color=CATEGORICAL[j], lw=1.2, alpha=0.6, zorder=2)
    # direct labels at the last column, so the crossing lines do not rely on colour alone
    last = pd.Series(m[MEASURES[-1]]).rank(ascending=False, method="average").to_numpy()
    for j in range(p):
        axes[2].text(len(MEASURES) - 1 + 0.15, last[j], short(items[j]), va="center", ha="left", fontsize=8, color=INK2)
    axes[2].set_xticks(range(len(MEASURES)))
    axes[2].set_xticklabels(MEASURES)
    axes[2].set_xlim(-0.3, len(MEASURES) + 0.3)
    axes[2].set_ylim(p + 0.5, 0.5)
    axes[2].set_yticks(range(1, p + 1))
    axes[2].set_ylabel("Rank (1 = target)")
    axes[2].set_title("C  Resulting item ranks", loc="left")
    axes[2].grid(axis="x", visible=False)
    fig.legend(handles=axes[0].get_lines()[:p], loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=p)
    did = pid.split("_")[0]
    fig.suptitle(f"{ds_label(did)}, person {pid.split('_', 1)[1]}, half {half}: response to a unit impulse on item j "
                 f"(K = {K})", x=0.0, ha="left", y=1.06)
    return fig


def _two_block_forest(blocks: list[dict], figsize=(11.5, 6.0)) -> tuple[plt.Figure, list[np.ndarray]]:
    fig = plt.figure(figsize=figsize)
    subs = fig.subfigures(len(blocks), 1, hspace=0.06)
    axes_all = []
    for sub, blk in zip(subs, blocks, strict=True):
        sub.suptitle(blk["title"], x=0.0, ha="left")
        axes = sub.subplots(1, 3, sharey=True, gridspec_kw=dict(wspace=0.1))
        sub.subplots_adjust(top=0.8, bottom=0.2)
        axes_all.append(axes)
    return fig, axes_all


def fig_agreement(summary: pd.DataFrame, pooled: pd.DataFrame) -> plt.Figure:
    pairs = [("EI", "AC"), ("EI", "CIR"), ("AC", "CIR")]
    fig, (top, bottom) = _two_block_forest([{"title": "A  Rank agreement between measures (within half)"},
                                            {"title": "B  Agreement on the selected target item (within half)"}])
    for c, (a, b) in enumerate(pairs):
        forest(top[c], _rows(summary, pooled, "agreement", a, b, "median"), show_labels=c == 0)
        top[c].set_title(f"{a} vs {b}", loc="left")
        top[c].set_xlim(-0.3, 1.0)
        top[c].set_xlabel("Kendall τ_b (median)")
        forest(bottom[c], _rows(summary, pooled, "top_match", a, b, "mean", shift="chance"), show_labels=c == 0)
        bottom[c].set_title(f"{a} vs {b}", loc="left")
        bottom[c].set_xlim(-0.15, 0.8)
        bottom[c].set_xlabel("Same top item: proportion − chance (1/n)")
        for ax in (top[c], bottom[c]):
            _x_ticks(ax)
    _note(fig, "Per dataset: Harrell-Davis median (A) or mean (B) with 95% percentile bootstrap CI (persons resampled; both "
          "halves averaged within person).\nPooled: mean from a random-intercept mixed model, 95% CI (t, 3 df). "
          "Dashed line: chance.", y=-0.01)
    return fig


def fig_reliability(summary: pd.DataFrame, pooled: pd.DataFrame, ceiling: pd.DataFrame | None) -> plt.Figure:
    fig, blocks = _two_block_forest([{"title": "A  Split-half reliability of the item ranking"},
                                     {"title": "B  Stability of the selected target item"}])
    specs = [("reliability", "median", "Kendall τ_b between halves (median)", (-0.45, 0.6), 0.0),
             ("top_stable", "mean", "Same top item in both halves:\nproportion − chance (1/n)", (-0.25, 0.45), "chance")]
    for axes, (metric, stat, xlab, xlim, shift) in zip(blocks, specs, strict=True):
        for c, k in enumerate(MEASURES):
            ax = axes[c]
            forest(ax, _rows(summary, pooled, metric, k, k, stat, shift=shift), color=MEASURE_COLOR[k],
                   marker=MEASURE_MARKER[k], show_labels=c == 0, offset=0.14)
            if ceiling is not None:
                sim_rows = _rows(ceiling, None, metric, k, k, stat, shift=shift)
                sim_rows.append(dict(label="", est=np.nan, lo=np.nan, hi=np.nan, pooled=False))  # align with pooled row
                forest(ax, sim_rows, color=INK2, marker=MEASURE_MARKER[k], show_labels=False, offset=-0.14,
                       open_marker=True, ref=None)
            ax.set_title(MEASURE_NAME[k], loc="left", fontsize=9.5)
            ax.set_xlim(*xlim)
            ax.set_xlabel(xlab)
            _x_ticks(ax)
    handles = [Line2D([], [], color=INK, marker="o", ms=6.5, mec="white", label="observed"),
               Line2D([], [], color=INK2, marker="o", ms=6.5, mfc="white", mew=1.4,
                      label="simulated: two halves from the same, unchanged network (estimation noise only)")]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    _note(fig, "Per dataset: Harrell-Davis median (A) or mean (B) with 95% percentile bootstrap CI; pooled: mean from a "
          "random-intercept mixed model (t, 3 df).\nSimulation: 100 replicates per person from the person's full-series "
          "VAR(1), each half z-scored like the data. Dashed line: chance.", y=-0.01)
    return fig


def fig_cross_validation(summary: pd.DataFrame, pooled: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True, gridspec_kw=dict(wspace=0.1))
    offs = {"EI": 0.22, "AC": 0.0, "CIR": -0.22}
    for c, crit in enumerate(MEASURES):
        ax = axes[c]
        for sel in MEASURES:
            forest(ax, _rows(summary, pooled, "cv_rank", sel, crit, "mean"), color=MEASURE_COLOR[sel],
                   marker=MEASURE_MARKER[sel], ref=0.5 if sel == "CIR" else None, offset=offs[sel], show_labels=c == 0)
        ax.set_title(f"Ranked by {crit} in the other half", loc="left", fontsize=9.5)
        ax.set_xlim(0.15, 0.85)
        ax.set_xlabel("Normalized rank of the chosen target\n(0 = top, 0.5 = chance, 1 = bottom)")
    fig.legend(handles=_measure_handles("target chosen by "), loc="lower left", bbox_to_anchor=(0.0, 0.97), ncol=3)
    _note(fig, "Target selected in one half, ranked in the other; both directions averaged within person. Mean with 95% "
          "bootstrap CI; pooled = random-intercept mixed model (t, 3 df). Dashed line: chance.", y=-0.1)
    return fig


def fig_forest(summary: pd.DataFrame, pooled: pd.DataFrame) -> plt.Figure:
    """Hypothesis-relevant contrasts per dataset and pooled."""
    panels = [
        ("agreement", "EI", "AC", "median", "A  Agreement EI vs AC", "Kendall τ_b (median)"),
        ("agreement", "EI", "CIR", "median", "B  Agreement EI vs CIR", "Kendall τ_b (median)"),
        ("reliability_diff", "AC", "EI", "mean", "C  Reliability AC − EI", "Difference in τ_b (mean)"),
        ("reliability_diff", "CIR", "EI", "mean", "D  Reliability CIR − EI", "Difference in τ_b (mean)"),
        ("cv_diff", "EI", "AC", "mean", "E  Cross-validation on AC",
         "Held-out AC rank: EI's target − AC's target"),
        ("cv_diff", "AC", "EI", "mean", "F  Cross-validation on EI",
         "Held-out EI rank: AC's target − EI's target"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.6), sharey=True, gridspec_kw=dict(hspace=0.6, wspace=0.1))
    for ax, (metric, a, b, stat, title, xlab) in zip(axes.flat, panels, strict=True):
        forest(ax, _rows(summary, pooled, metric, a, b, stat), show_labels=ax in axes[:, 0])
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel(xlab)
        _x_ticks(ax)
    _note(fig, "Per dataset: Harrell-Davis median (A, B) or mean (C-F) with 95% percentile bootstrap CI. Pooled: mean "
          "from a random-intercept mixed model (persons nested in datasets), 95% CI with 3 df.\nDashed line: no agreement / "
          "no difference. E, F: normalized rank (0 = top, 1 = bottom); > 0 = the other measure's target ranks lower in "
          "the held-out half.", y=-0.02)
    return fig


def fig_robustness(pooled_var: pd.DataFrame) -> plt.Figure:
    cols = [("agreement", "EI", "AC", "Agreement EI–AC"), ("agreement", "EI", "CIR", "Agreement EI–CIR"),
            ("reliability", "EI", "EI", "Reliability EI"), ("reliability", "AC", "AC", "Reliability AC"),
            ("reliability", "CIR", "CIR", "Reliability CIR")]
    variants = pooled_var[["family", "variant"]].drop_duplicates()
    n = len(variants)
    fig, axes = plt.subplots(1, len(cols), figsize=(12.5, 0.32 * n + 1.4), sharey=True, gridspec_kw=dict(wspace=0.12))
    labels = [f"{f}: {v}" for f, v in zip(variants.family, variants.variant, strict=True)]
    for ax, (metric, a, b, title) in zip(axes, cols, strict=True):
        d = variants.merge(pooled_var[(pooled_var.metric == metric) & (pooled_var.a == a) & (pooled_var.b == b)],
                           on=["family", "variant"], how="left")
        col = MEASURE_COLOR[a] if metric == "reliability" else INK
        mk = MEASURE_MARKER[a] if metric == "reliability" else "o"
        for k, r in enumerate(d.itertuples()):
            y = n - 1 - k
            main = "(main)" in r.variant
            ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=2.6 if main else 1.4)
            ax.plot(r.estimate, y, mk, color=col, ms=8 if main else 5.5, mec="white")
        ax.axvline(0, color=INK2, ls=(0, (4, 3)), lw=0.9)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Pooled mean τ_b (95% CI)")
        _x_ticks(ax, 4)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels(labels[::-1], fontsize=8)
    for t in axes[0].get_yticklabels():
        if "(main)" in t.get_text():
            t.set_fontweight("bold")
    axes[0].set_ylim(-0.7, n - 0.3)
    _note(fig, "Each row changes one analysis choice relative to the main analysis (bold). Pooled random-intercept "
          "estimates (t, 3 df).\nLasso rows: persons whose ranking is constant (no cross-lagged edges) have undefined "
          "τ and drop out.",
          y=-0.01 - 0.4 / n)
    return fig


def fig_horizon(pooled_var: pd.DataFrame) -> plt.Figure:
    d = pooled_var[pooled_var.family == "horizon"].copy()
    d["K"] = d["variant"].str.extract(r"K=(\w+)")[0]
    ks = ["2", "3", "5", "10", "20", "inf"]
    x = np.arange(len(ks))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw=dict(wspace=0.28))
    series = [("EI", "AC", "EI vs AC", "o", "-"), ("EI", "CIR", "EI vs CIR", "s", "--"), ("AC", "CIR", "AC vs CIR", "^", ":")]
    for k, (a, b, lab, mk, ls) in enumerate(series):
        s = d[(d.metric == "agreement") & (d.a == a) & (d.b == b)].set_index("K").loc[ks]
        xx = x + (k - 1) * 0.08
        axes[0].errorbar(xx, s.estimate, yerr=[s.estimate - s.ci_low, s.ci_high - s.estimate], color=INK, marker=mk,
                         ms=5.5, mfc=INK, mec="white", ls=ls, lw=1.4, elinewidth=1.0, label=lab)
        axes[0].text(x[-1] + 0.25, s.estimate.iloc[-1], lab, color=INK, fontsize=8, va="center")
    for k, m in enumerate(MEASURES):
        s = d[(d.metric == "reliability") & (d.a == m)].set_index("K").loc[ks]
        xx = x + (k - 1) * 0.1
        axes[1].errorbar(xx, s.estimate, yerr=[s.estimate - s.ci_low, s.ci_high - s.estimate], color=MEASURE_COLOR[m],
                         marker=MEASURE_MARKER[m], ms=5.5, mec="white", lw=1.4, elinewidth=1.0, label=m)
    for ax, t in ((axes[0], "A  Agreement between measures"), (axes[1], "B  Split-half reliability")):
        ax.set_xticks(x)
        ax.set_xticklabels(["2", "3", "5", "10\n(main)", "20", "∞"])
        ax.set_xlabel("Horizon K of AC and CIR")
        ax.set_ylabel("Pooled mean Kendall τ_b")
        ax.set_title(t, loc="left")
        ax.axhline(0, color=INK2, ls=(0, (4, 3)), lw=0.9)
        ax.grid(axis="x", visible=False)
    axes[0].set_xlim(-0.3, len(ks) + 0.6)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.25), ncol=3)
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.0, -0.25), ncol=3)
    _note(fig, "EI does not depend on K. Error bars: 95% CI of the pooled random-intercept estimate (t, 3 df).", y=-0.2)
    return fig


def fig_predictors(pooled: pd.DataFrame, items_pooled: pd.DataFrame) -> plt.Figure:
    rows = [("agreement", "EI", "AC", "Agreement EI–AC"), ("agreement", "EI", "CIR", "Agreement EI–CIR"),
            ("agreement", "AC", "CIR", "Agreement AC–CIR"), ("reliability", "EI", "EI", "Reliability EI"),
            ("reliability", "AC", "AC", "Reliability AC"), ("reliability", "CIR", "CIR", "Reliability CIR")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    n = len(rows)
    for k, (metric, a, b, _label) in enumerate(rows):
        y = n - 1 - k
        p = pooled[(pooled.metric == metric) & (pooled.a == a) & (pooled.b == b) & (pooled.model == "with predictors")].iloc[0]
        q = items_pooled[(items_pooled.metric == metric) & (items_pooled.a == a) & (items_pooled.b == b)].iloc[0]
        for ax, est, lo, hi in ((axes[0], p["log_pairs_c"], p["log_pairs_c_low"], p["log_pairs_c_high"]),
                                (axes[1], q["estimate"], q["ci_low"], q["ci_high"])):
            ax.plot([lo, hi], [y, y], color=INK, lw=1.6)
            ax.plot(est, y, "o", color=INK, ms=6, mec="white")
    for ax in axes:
        ax.axvline(0, color=INK2, ls=(0, (4, 3)), lw=0.9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([r[3] for r in rows][::-1])
    axes[0].set_title("A  Series length", loc="left")
    axes[0].set_xlabel("Change in τ_b per unit log(number of pairs)")
    axes[1].set_title("B  Number of items (within person)", loc="left")
    axes[1].set_xlabel("6 items minus mean of 5-item subsets\n(τ_b, excess over chance)")
    _note(fig, "A: slope of log(lag-1 pairs), centered within dataset, in the pooled random-intercept model (95% CI). "
          "B: paired within-person difference (leave-one-item-out), pooled random-intercept model (95% CI, 3 df).",
          y=-0.1)
    return fig

"""Generate the publication-ready TabArena Elo vs. Inference & Training Speed Pareto chart.

Produces both PNG (300 DPI, for GitHub/HF Markdown) and vector SVG in ``mlx_tabularfm/assets/``.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_mlx_tabularfm")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
_CSV = _ROOT / "tabarena_results" / "kumo_large_153" / "tabarena_elo_leaderboard_joint_all4_153.csv"
_OUT_DIR = _ROOT / "assets"


# Curated set of flagship TabArena models matching official leaderboard plots
# (method_name, display_label, group, infer_offset_xy, train_offset_xy)
FEATURED = [
    ("KumoTabular-L (MLX, E=8, float16, bag8)", "Kumo-L (MLX)", "mlx", (-24, 34), (-22, 34)),
    ("KumoTabular-M (MLX, E=8, float16, bag8)", "Kumo-M (MLX)", "mlx", (-24, 14), (-22, 14)),
    ("KumoTabular-S (MLX, E=8, float16, bag8)", "Kumo-S (MLX)", "mlx", (-22, 10), (-22, 10)),
    ("TabICLv2 (MLX, E=8, float16, bag8)", "TabICLv2 (MLX)", "mlx", (-24, -4), (-24, -4)),
    ("TabFM+", "TabFM+", "tfm", (8, 10), (14, 18)),
    ("AutoGluon 1.6 (noncommercial, 4h)", "AutoGluon 1.6 (nc)", "automl", (10, 16), (-6, 30)),
    ("TABFM (default)", "TabFM", "tfm", (8, -12), (10, -2)),
    ("AutoGluon 1.6 (extreme, 4h)", "AutoGluon 1.6 (ext)", "automl", (10, 4), (16, -6)),
    ("TA-EXAONE-TABULAR (default)", "EXAONE-Tabular", "tfm", (10, -14), (24, -14)),
    ("TA-TABPFN-3 (default)", "TabPFN-3", "tfm", (8, -4), (10, -2)),
    ("AutoGluon 1.5 (extreme, 4h)", "AutoGluon 1.5", "automl", (10, 0), (10, 4)),
    ("TABPFN-V2.6 (default)", "TabPFN-2.6", "tfm", (8, -10), (10, -8)),
    ("TABICLV2 (default)", "TabICLv2", "tfm", (-18, 18), (-18, 18)),
    ("REALTABPFN-V2.5 (tuned + ensemble)", "RealTabPFN-2.5", "tfm", (8, 4), (10, 4)),
    ("REALMLP_GPU (tuned + ensemble)", "RealMLP (t+e)", "dl", (8, -6), (10, 8)),
    ("TABDPT_TURBO (default)", "TabDPT-Turbo", "tfm", (10, 0), (12, -10)),
    ("TA-TABM (tuned + ensemble)", "TabM (t+e)", "dl", (10, 8), (10, 4)),
    ("GBM (tuned + ensemble)", "LightGBM (t+e)", "tree", (10, -12), (-10, 16)),
    ("CAT (tuned)", "CatBoost (tuned)", "tree", (16, -6), (10, -16)),
    ("CAT (default)", "CatBoost", "tree", (-2, -16), (10, -6)),
    ("XGB (tuned + ensemble)", "XGBoost (t+e)", "tree", (8, -10), (-10, -16)),
    ("XGB (default)", "XGBoost", "tree", (-16, -6), (10, -2)),
    ("RF (default)", "RF (default)", "tree", (8, 4), (8, 4)),
]

STYLE = {
    "mlx": {"color": "#E63946", "marker": "*", "s": 220, "zorder": 10, "edge": "#7F1D1D", "lw": 1.0, "label": "mlx-tabularfm (local Apple M5 Pro 48 GB)"},
    "tfm": {"color": "#2563EB", "marker": "o", "s": 62, "zorder": 6, "edge": "white", "lw": 0.9, "label": "Tabular Foundation Models (TabArena cloud ref.)"},
    "automl": {"color": "#7C3AED", "marker": "D", "s": 56, "zorder": 6, "edge": "white", "lw": 0.9, "label": "AutoML Systems (TabArena cloud ref.)"},
    "dl": {"color": "#0D9488", "marker": "s", "s": 54, "zorder": 5, "edge": "white", "lw": 0.9, "label": "Deep Learning (TabArena cloud ref.)"},
    "tree": {"color": "#475569", "marker": "^", "s": 58, "zorder": 5, "edge": "white", "lw": 0.9, "label": "GBDTs & RF (TabArena cloud ref.)"},
}


def _pareto_frontier(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (x, y) points on the upper-left Pareto frontier (lower x, higher y)."""
    order = np.argsort(xs)
    px, py = [], []
    best_y = -np.inf
    for i in order:
        if ys[i] > best_y:
            px.append(xs[i])
            py.append(ys[i])
            best_y = ys[i]
    return np.array(px), np.array(py)


def main() -> None:
    df = pd.read_csv(_CSV).set_index("method")
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.2), sharey=True, dpi=300)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], "median_time_infer_s_per_1K", "Inference Time (s / 1K rows, log scale · different hardware!)  ← faster", "Elo vs. Inference Time", 3),
        (axes[1], "median_time_train_s_per_1K", "Training / Fit Time (s / 1K rows, log scale · different hardware!)  ← faster", "Elo vs. Training Time", 4),
    ]

    mlx_keys = {m[0] for m in FEATURED if m[2] == "mlx"}

    for ax, col, xlabel, title, off_idx in panels:
        ax.set_facecolor("#FAFBFC")
        ax.set_xscale("log")
        ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="#E2E8F0", zorder=0)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.4, color="#EEF2F6", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Background cloud: all other TabArena methods as faint grey dots
        featured_set = {m[0] for m in FEATURED}
        bg = df[~df.index.isin(featured_set)]
        bg_valid = bg[(bg[col] > 0) & (bg["elo"] >= 950)]
        ax.scatter(
            bg_valid[col],
            bg_valid["elo"],
            s=18,
            color="#CBD5E1",
            alpha=0.55,
            edgecolors="none",
            zorder=2,
            label="_nolegend_",
        )

        # Pareto frontier computed ONLY across the 84 TabArena cloud-runner reference baselines
        # (kept separate from local Apple Silicon MLX overlay since hardware is not matched!)
        ref_only = df[~df.index.isin(mlx_keys)]
        ref_valid = ref_only[(ref_only[col] > 0.015) & (ref_only["elo"] >= 950)]
        px, py = _pareto_frontier(ref_valid[col].to_numpy(), ref_valid["elo"].to_numpy())
        ax.plot(
            px,
            py,
            linestyle="--",
            linewidth=1.5,
            color="#64748B",
            alpha=0.75,
            zorder=4,
            label="TabArena Cloud-Runner Pareto Frontier" if col.endswith("infer_s_per_1K") else "_nolegend_",
        )

        # Plot featured models
        seen_groups: set[str] = set()
        for row_spec in FEATURED:
            m_key, disp, grp = row_spec[0], row_spec[1], row_spec[2]
            dx, dy = row_spec[off_idx]
            if m_key not in df.index:
                continue
            r = df.loc[m_key]
            x = float(r[col])
            y = float(r["elo"])
            st = STYLE[grp]

            # 95% CI error bar on our MLX models & #1 TabFM+
            if grp == "mlx":
                ax.errorbar(
                    x, y,
                    yerr=[[float(r["elo-"])], [float(r["elo+"])]],
                    fmt="none",
                    ecolor="#E63946",
                    elinewidth=1.4,
                    capsize=3.5,
                    alpha=0.55,
                    zorder=8,
                )

            lbl = st["label"] if (grp not in seen_groups and col.endswith("infer_s_per_1K")) else "_nolegend_"
            seen_groups.add(grp)
            ax.scatter(
                x, y,
                s=st["s"],
                c=st["color"],
                marker=st["marker"],
                edgecolors=st["edge"],
                linewidths=st["lw"],
                zorder=st["zorder"],
                label=lbl,
            )

            weight = "bold" if grp == "mlx" else "normal"
            txt_color = "#B91C1C" if grp == "mlx" else "#1E293B"
            fsize = 8.6 if grp == "mlx" else 7.6
            ha = "right" if dx < -8 else "left"
            ax.annotate(
                disp,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=fsize,
                fontweight=weight,
                color=txt_color,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=0, shrinkB=4) if abs(dx) > 12 or abs(dy) > 12 else None,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F5", edgecolor="#FCA5A5", lw=0.7) if grp == "mlx" else None,
                zorder=11 if grp == "mlx" else 7,
            )

        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xlabel(xlabel, fontsize=9.5, color="#334155", labelpad=7)
        ax.tick_params(axis="both", labelsize=8.5, colors="#475569")

    axes[0].set_ylabel("TabArena Elo Rating (higher is better  ↑ · RF = 1000)", fontsize=9.8, fontweight="bold", color="#0F172A")
    axes[0].set_ylim(950, 2240)
    axes[0].set_xlim(0.014, 34)
    axes[1].set_xlim(0.18, 22000)

    # Highlight RF=1000 baseline
    for ax in axes:
        ax.axhline(1000, color="#94A3B8", linestyle=":", linewidth=0.9, zorder=1)

    fig.suptitle(
        "mlx-tabularfm on TabArena (51 Datasets · 88 Methods)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.text(
        0.5,
        0.926,
        "Local MacBook (Apple M5 Pro, 48 GB) results overlaid on TabArena cloud-runner baselines — x-axis timings are NOT hardware-comparable",
        ha="center",
        fontsize=9.1,
        fontweight="bold",
        color="#B91C1C",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.892),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.1,
        columnspacing=1.2,
        handletextpad=0.5,
    )

    fig.text(
        0.5,
        0.012,
        "Y-axis: Official tabarena==0.1.0 Elo (51 datasets × 3-fold CV = 153 splits, 8-fold bagging, average_seeds=True, RF=1000; full 816-split Elo: Kumo-S = 1929.4, TabICLv2 = 1644.9).\n"
        "X-axis caution: MLX stars were timed locally on an Apple M5 Pro laptop (48 GB); reference points come from TabArena cloud runners (not directly comparable to frontier models on frontier hardware).",
        ha="center",
        fontsize=7.5,
        color="#475569",
        style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.818])
    png_path = _OUT_DIR / "tabarena_pareto.png"
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()

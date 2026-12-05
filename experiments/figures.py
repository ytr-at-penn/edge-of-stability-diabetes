"""Figures for the paper. Usage: python -m experiments.figures
distance_<regime>.pdf: median projected distance to the flattest solution against iterations,
one line per batch size, over the runs that neither stalled nor diverged.
sharpness_gap.pdf: final sharpness gap 2/eta - lambda_max (mean ± sample std over the same runs) against batch size."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "inputs" / "figures"

# Reference categorical palette, fixed order (dataviz skill references/palette.md); markers give a second encoding.
SERIES = [("full", "full batch", "#2a78d6", "o"), ("B221", "B = 221", "#eb6834", "s"), ("B128", "B = 128", "#1baf7a", "^"),
          ("B64", "B = 64", "#eda100", "D"), ("B32", "B = 32", "#e87ba4", "v")]
REGIMES = [("subcritical", "1.975"), ("critical", "2.000"), ("supercritical", "2.025")]
FLOOR = 1e-15
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.4,
})


def main():
    sweep = json.loads((ROOT / "results" / "sweep.json").read_text(encoding="utf-8"))
    tasks = {i["name"]: i for i in sweep["tasks"]}
    OUT.mkdir(parents=True, exist_ok=True)
    notes = {}
    for regime, ratio in REGIMES:
        fig, ax = plt.subplots(figsize=(2.4, 2.1))
        for key, label, color, marker in SERIES:
            name = f"drop0_{key}_{regime}"
            data = np.load(ROOT / "results" / "raw" / f"{name}.npz")
            rows = [k for k, i in enumerate(tasks[name]["runs"]) if i["outcome"] in ("near", "elsewhere")]
            if not rows:
                notes[f"{regime}/{key}"] = "no run neither stalled nor diverged; no curve"
                ax.plot([], [], color=color, marker=marker, markersize=3, label=f"{label} (none)")
                continue
            grid = data["grid"]
            keep = grid >= 1
            curve = np.maximum(np.nanmedian(data["projected"][rows][:, keep], axis=0), FLOOR)
            t = grid[keep]
            marks = np.unique(np.geomspace(1, len(t) - 1, 6).astype(int))
            ax.plot(t, curve, color=color, label=f"{label} ({len(rows)})")
            ax.plot(t[marks], curve[marks], linestyle="none", marker=marker, markersize=3.5, color=color,
                    markeredgecolor="white", markeredgewidth=0.5)
        ax.axhline(FLOOR, color=MUTED, linewidth=0.7, linestyle="--")
        ax.text(0.98, 0.02, "dashed: float64 floor (values clipped)", fontsize=5, color=MUTED, ha="right", va="bottom", transform=ax.transAxes)
        ax.set_ylim(bottom=FLOOR / 100)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("iteration $t$")
        ax.set_ylabel(r"$\|\theta^{\parallel}_t-\theta^{\parallel}_*\|$ (median)")
        ax.set_title(rf"$\eta\lambda^*={ratio}$", fontsize=8, color=INK)
        ax.legend(fontsize=5.5, loc="center left", bbox_to_anchor=(0.0, 0.42), handlelength=1.5, title="runs used", title_fontsize=5.5)
        fig.tight_layout(pad=0.3)
        fig.savefig(OUT / f"distance_{regime}.pdf")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    regime_style = [("subcritical", "1.975", "#2a78d6", "o"), ("critical", "2.000", "#eb6834", "s"), ("supercritical", "2.025", "#1baf7a", "^")]
    sizes = [("B32", 32), ("B64", 64), ("B128", 128), ("B221", 221), ("full", 442)]
    for k, (regime, ratio, color, marker) in enumerate(regime_style):
        xs, ys, es = [], [], []
        for key, size in sizes:
            runs = [i for i in tasks[f"drop0_{key}_{regime}"]["runs"] if i["outcome"] in ("near", "elsewhere") and i["sharpness_gap"] is not None]
            if not runs:
                continue
            gaps = [i["sharpness_gap"] for i in runs]
            xs.append(size * (1 + 0.04 * (k - 1)))
            ys.append(np.mean(gaps))
            es.append(np.std(gaps, ddof=1) if len(gaps) > 1 else 0)
        ax.errorbar(xs, ys, yerr=es, color=color, marker=marker, markersize=4, capsize=2, linewidth=1.2,
                    markeredgecolor="white", markeredgewidth=0.5, label=rf"$\eta\lambda^*={ratio}$")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.text(45, -1.0, "B = 32, 64:\nall runs stalled\nor diverged", fontsize=5.5, color=MUTED, ha="center", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 221, 442])
    ax.set_xticklabels(["32", "64", "128", "221", "442\n(full)"])
    ax.set_xlabel("batch size $B$")
    ax.set_ylabel(r"$2/\eta-\lambda_{\max}$ at final iterate")
    ax.legend(fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "sharpness_gap.pdf")
    plt.close(fig)
    (ROOT / "results" / "figure_notes.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")
    print("figures written", notes)


if __name__ == "__main__":
    main()

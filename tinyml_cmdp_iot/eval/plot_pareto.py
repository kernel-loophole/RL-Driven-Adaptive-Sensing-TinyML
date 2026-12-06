"""
Plots Energy Savings (%) vs. False Negative Rate (%) Pareto Frontier across 5 seeds.
Reads eval/results/benchmark_5seeds.json and saves eval/results/pareto_energy_vs_fnr.png.
"""

import json
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_pareto_frontier(results_json: Optional[Path] = None, out_png: Optional[Path] = None) -> Path:
    res_dir = Path(__file__).resolve().parent / "results"
    results_json = results_json or (res_dir / "benchmark_5seeds.json")
    out_png = out_png or (res_dir / "pareto_energy_vs_fnr.png")

    with open(results_json, "r") as f:
        data = json.load(f)

    summary = data["summary"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)

    markers = ["s", "X", "^", "D", "*"]
    colors = ["#ef4444", "#94a3b8", "#f59e0b", "#8b5cf6", "#10b981"]

    for idx, (name, stats) in enumerate(summary.items()):
        x = stats["energy_savings_pct_mean"]
        x_err = stats["energy_savings_pct_std"]
        y = stats["fnr_pct_mean"]
        y_err = stats["fnr_pct_std"]
        size = 14 if "CMDP" in name else 9
        ax.errorbar(
            x, y, xerr=x_err, yerr=y_err,
            fmt=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            markersize=size,
            capsize=4,
            label=f"{name} ({x:.1f}% sav, {y:.1f}% FNR)",
        )

    ax.axhline(0.0, color="#10b981", linestyle="--", linewidth=1.0, alpha=0.6, label="Zero-FN Safety Constraint")
    ax.set_xlabel("System Energy Savings vs. Static 4 kHz (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("False Negative Rate - FNR (%)", fontsize=11, fontweight="bold")
    ax.set_title("Energy Savings vs. Fault Detection Safety (5-Seed Pareto Frontier)", fontsize=12, fontweight="bold")
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 108)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="center left", fontsize=8.5, frameon=True)
    plt.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot_pareto] Saved Pareto frontier plot to {out_png}")
    return out_png


if __name__ == "__main__":
    plot_pareto_frontier()

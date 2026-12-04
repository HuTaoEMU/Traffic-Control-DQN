from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate comparison plots from raw evaluation CSV.")
    parser.add_argument("--raw-csv", type=Path, default=PROJECT_ROOT / "results" / "raw_evaluation_metrics.csv")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "figures")
    args = parser.parse_args()

    df = pd.read_csv(args.raw_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = ["balanced", "rush_hour", "burst"]
    controllers = ["fixed_time", "original", "state", "reward"]
    labels = ["Fixed-Time", "DQN 0 (Original)", "DQN 1 (State)", "DQN 2 (Reward)"]
    colors = ["#7f8c8d", "#2980b9", "#27ae60", "#e67e22"]

    metrics = [
        ("mean_waiting_time", "Mean Vehicle Waiting Time (s)", "waiting_time_comparison.png"),
        ("mean_queue_length", "Mean Stopped Queue Length (vehicles)", "queue_length_comparison.png"),
        ("mean_travel_time", "Mean Travel Time (s)", "travel_time_comparison.png"),
        ("throughput", "Completed Throughput (vehicles)", "throughput_comparison.png"),
    ]

    x = np.arange(len(scenarios))
    width = 0.19

    for col, ylabel, filename in metrics:
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)

        for i, (ctrl, label, color) in enumerate(zip(controllers, labels, colors)):
            sub = df[df["controller"] == ctrl]
            if sub.empty:
                continue
            means = [sub[sub["scenario"] == s][col].mean() for s in scenarios]
            stds = [sub[sub["scenario"] == s][col].std(ddof=1) for s in scenarios]
            stds = [0.0 if np.isnan(v) else v for v in stds]

            offset = (i - (len(controllers) - 1) / 2) * width
            ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=label, color=color, edgecolor="black", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(["Balanced Demand", "Directional Rush-Hour", "Burst / Shifted Demand"])
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} Across Unseen Traffic Scenarios")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(args.out_dir / filename)
        plt.close(fig)
        print(f"Saved plot: {args.out_dir / filename}")


if __name__ == "__main__":
    main()
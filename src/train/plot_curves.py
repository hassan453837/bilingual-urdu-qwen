"""Plot and compare CPT loss curves across multiple Q1 ablation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare CPT loss curves across runs.")
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Run directories containing training_metrics.json (or label=dir pairs).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/cpt_comparison_loss_curve.png",
        help="Output image path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for item in args.runs:
        if "=" in item:
            label, run_dir = item.split("=", 1)
        else:
            run_dir = item
            label = Path(run_dir).name

        metrics_file = Path(run_dir) / "training_metrics.json"
        if not metrics_file.exists():
            print(f"[WARN] Skipping {run_dir}: training_metrics.json not found.")
            continue

        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        history = data.get("log_history", [])
        tr_x = [e["step"] for e in history if "loss" in e and "step" in e]
        tr_y = [e["loss"] for e in history if "loss" in e and "step" in e]
        ev_x = [e["step"] for e in history if "eval_loss" in e and "step" in e]
        ev_y = [e["eval_loss"] for e in history if "eval_loss" in e and "step" in e]

        if tr_x:
            axes[0].plot(tr_x, tr_y, label=label)
        if ev_x:
            axes[1].plot(ev_x, ev_y, marker="o", markersize=3, label=label)

    axes[0].set_title("CPT Training Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("CPT Validation Loss")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved comparison plot to {out_path}")


if __name__ == "__main__":
    main()

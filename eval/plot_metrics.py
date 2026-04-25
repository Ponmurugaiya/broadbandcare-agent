from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(metrics_path: str = "eval/results/metrics.json") -> None:
    data = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    before_rewards = data["before"]["rewards"]
    after_rewards = data["after"]["rewards"]
    x = list(range(1, len(before_rewards) + 1))

    plt.figure(figsize=(8, 4))
    plt.plot(x, before_rewards, label="Before")
    plt.plot(x, after_rewards, label="After")
    plt.xlabel("Eval Episode")
    plt.ylabel("Reward")
    plt.title("Reward Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "reward_curve.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    cumulative_before = []
    cumulative_after = []
    b_sum = 0.0
    a_sum = 0.0
    for i in range(len(before_rewards)):
        b_sum += 1.0 if before_rewards[i] > 0 else 0.0
        a_sum += 1.0 if after_rewards[i] > 0 else 0.0
        cumulative_before.append(b_sum / (i + 1))
        cumulative_after.append(a_sum / (i + 1))
    plt.plot(x, cumulative_before, label="Before")
    plt.plot(x, cumulative_after, label="After")
    plt.xlabel("Eval Episode")
    plt.ylabel("Running Success Rate")
    plt.title("Success Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "success_curve.png")
    plt.close()

    labels = ["Success", "Reward", "Steps"]
    before_vals = [
        data["before"]["success_rate"],
        data["before"]["avg_reward"],
        data["before"]["avg_steps"],
    ]
    after_vals = [
        data["after"]["success_rate"],
        data["after"]["avg_reward"],
        data["after"]["avg_steps"],
    ]

    idx = range(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 4))
    plt.bar([i - width / 2 for i in idx], before_vals, width=width, label="Before")
    plt.bar([i + width / 2 for i in idx], after_vals, width=width, label="After")
    plt.xticks(list(idx), labels)
    plt.title("Before vs After")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "before_after.png")
    plt.close()

    print(f"Plots written to {out_dir}")


if __name__ == "__main__":
    plot()

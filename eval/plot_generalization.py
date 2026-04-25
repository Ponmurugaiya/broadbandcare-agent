from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(metrics_path: str = "eval/results/seen_unseen_metrics.json") -> None:
    data = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = ["Seen", "Unseen"]
    base_success = [data["seen"]["before"]["success_rate"], data["unseen"]["before"]["success_rate"]]
    trained_success = [data["seen"]["after"]["success_rate"], data["unseen"]["after"]["success_rate"]]

    idx = range(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 4))
    plt.bar([i - width / 2 for i in idx], base_success, width=width, label="Base")
    plt.bar([i + width / 2 for i in idx], trained_success, width=width, label="PPO Trained")
    plt.xticks(list(idx), labels)
    plt.ylim(0, 1.0)
    plt.ylabel("Success Rate")
    plt.title("Generalization: Seen vs Unseen")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "generalization_success.png")
    plt.close()

    base_reward = [data["seen"]["before"]["avg_reward"], data["unseen"]["before"]["avg_reward"]]
    trained_reward = [data["seen"]["after"]["avg_reward"], data["unseen"]["after"]["avg_reward"]]

    plt.figure(figsize=(8, 4))
    plt.bar([i - width / 2 for i in idx], base_reward, width=width, label="Base")
    plt.bar([i + width / 2 for i in idx], trained_reward, width=width, label="PPO Trained")
    plt.xticks(list(idx), labels)
    plt.ylabel("Average Reward")
    plt.title("Generalization Reward: Seen vs Unseen")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "generalization_reward.png")
    plt.close()

    print(f"Generalization plots written to {out_dir}")


if __name__ == "__main__":
    plot()

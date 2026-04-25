from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingConfig:
    model_name: str = "distilgpt2"
    learning_rate: float = 1e-5
    cliprange: float = 0.2
    target_kl: float = 0.1
    episodes: int = 800
    max_steps: int = 8
    update_every: int = 8
    train_split: float = 0.8
    seed: int = 42
    output_dir: Path = Path("artifacts/checkpoints")
    metrics_dir: Path = Path("train/runs")

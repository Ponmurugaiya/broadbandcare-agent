from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

try:
    # TRL versions that export from top-level
    from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
except ImportError:
    # Some TRL builds require this path
    from trl.trainer import PPOConfig, PPOTrainer
    from trl.models import AutoModelForCausalLMWithValueHead

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import BroadbandSupportEnv
from tools import TOOL_REGISTRY
from action_parser import parse_tool_choice
from config import TrainingConfig


def _format_prompt(template: str, obs: dict[str, Any]) -> str:
    history = "\n".join(f"- {step}" for step in obs["history"]) or "- (none)"
    return template.format(
        message=obs["customer_message"],
        history=history,
        last_result=obs["last_result"],
    )


def _build_constrained_prompt(base_prompt: str, tools: list[str]) -> str:
    numbered = "\n".join(f"{idx + 1}. {tool}" for idx, tool in enumerate(tools))
    return (
        f"{base_prompt}\n\n"
        f"Choose exactly one tool by returning only the tool number.\n"
        f"Allowed tools:\n{numbered}\n\n"
        f"Return format: <number>"
    )


def run_training(cfg: TrainingConfig, case_path: str) -> Path:
    env = BroadbandSupportEnv(case_path=case_path, max_steps=cfg.max_steps, seed=cfg.seed)
    template = Path("train/prompt_template.txt").read_text(encoding="utf-8")
    tool_order = list(TOOL_REGISTRY.keys())

    # PPO config
    ppo_config = PPOConfig(
        learning_rate=cfg.learning_rate,
        batch_size=cfg.update_every,
        mini_batch_size=max(1, cfg.update_every // 2),
        cliprange=cfg.cliprange,
        target_kl=cfg.target_kl,
        seed=cfg.seed,
    )

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # IMPORTANT: PPO model must be value-head wrapped
    model = AutoModelForCausalLMWithValueHead.from_pretrained(cfg.model_name)

    # ref_model can be None (supported and memory-friendly in TRL)
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=None,
        tokenizer=tokenizer,
    )

    # Device handling (do NOT use model.device with value-head wrapper)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = cfg.metrics_dir / now
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    interaction_log_path = run_dir / "interactions.jsonl"

    episode_logs: list[dict[str, Any]] = []
    rolling_rewards: list[float] = []

    query_tensors: list[torch.Tensor] = []
    response_tensors: list[torch.Tensor] = []
    step_rewards: list[torch.Tensor] = []

    for episode in range(cfg.episodes):
        obs = env.reset()
        done = False
        episode_reward = 0.0
        steps = 0

        while not done and steps < cfg.max_steps:
            base_prompt = _format_prompt(template, obs)
            prompt = _build_constrained_prompt(base_prompt, tool_order)

            query_tensor = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=256,
            )["input_ids"][0].to(device)  # shape: [seq]

            # PPOTrainer.generate expects batched input: [batch, seq]
            gen_out = ppo_trainer.generate(
                query_tensor,  # 1D tensor: [seq_len]
                max_new_tokens=8,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

            # Normalize output shape to 1D sequence
            if gen_out.dim() > 1:
                gen_out = gen_out[0]

            # Keep only generated continuation
            if gen_out.shape[0] > query_tensor.shape[0]:
                response_ids = gen_out[query_tensor.shape[0]:]
            else:
                response_ids = gen_out

            response_text = tokenizer.decode(response_ids, skip_special_tokens=True)

            try:
                action = parse_tool_choice(response_text, tool_order)
            except ValueError:
                action = {"tool": "get_account_details", "args": {}}

            obs, reward, done, _ = env.step(action)
            episode_reward += reward
            steps += 1

            interaction_record = {
                "episode": episode,
                "step": steps,
                "case_idx": env.case_idx,
                "customer_message": env.case["customer_message"],
                "prompt": prompt,
                "model_raw_output": response_text,
                "parsed_tool": action["tool"],
                "reward": float(reward),
                "done": bool(done),
                "last_result": obs["last_result"],
                "history": list(obs["history"]),
            }
            with interaction_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(interaction_record) + "\n")

            query_tensors.append(query_tensor)
            response_tensors.append(response_ids)
            step_rewards.append(torch.tensor(float(reward), dtype=torch.float32, device=device))

            # PPO update
            if len(query_tensors) == cfg.update_every:
                ppo_trainer.step(query_tensors, response_tensors, step_rewards)
                query_tensors, response_tensors, step_rewards = [], [], []

        success = env.state["resolved"]
        rolling_rewards.append(episode_reward)
        episode_logs.append(
            {
                "episode": episode,
                "reward": round(episode_reward, 4),
                "steps": steps,
                "success": bool(success),
                "case_idx": env.case_idx,
            }
        )

        # Scalar checkpoint
        if (episode + 1) % cfg.update_every == 0:
            ckpt = cfg.output_dir / f"checkpoint_ep{episode + 1}.json"
            ckpt.write_text(
                json.dumps(
                    {
                        "episode": episode + 1,
                        "mean_reward": sum(rolling_rewards[-cfg.update_every:]) / cfg.update_every,
                        "learning_rate": cfg.learning_rate,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    
    # Save trained policy + tokenizer (robust across TRL versions)
    model_dir = Path("artifacts/ppo_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    ppo_trainer.model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(episode_logs, indent=2), encoding="utf-8")
    print(f"Interaction log written to {interaction_log_path}")
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO (TRL) policy for BroadbandSupportEnv.")
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--update-every", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--case-path", type=str, default="cases.json")
    args = parser.parse_args()

    cfg = TrainingConfig(
        episodes=args.episodes,
        max_steps=args.max_steps,
        update_every=args.update_every,
        seed=args.seed,
    )
    metrics = run_training(cfg, case_path=args.case_path)
    print(f"Training complete. Metrics written to {metrics}")


if __name__ == "__main__":
    main()
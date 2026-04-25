from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import BroadbandSupportEnv
from tools import TOOL_REGISTRY
from train.action_parser import parse_tool_choice


def _format_prompt(obs: dict[str, Any], tools: list[str]) -> str:
    history = "\n".join(f"- {step}" for step in obs["history"]) or "- (none)"
    numbered = "\n".join(f"{idx + 1}. {tool}" for idx, tool in enumerate(tools))
    return (
        f"Customer Issue: {obs['customer_message']}\n\n"
        f"Previous Steps:\n{history}\n\n"
        f"Last Tool Result:\n{obs['last_result']}\n\n"
        f"Choose exactly one tool by returning only the number.\n"
        f"{numbered}\n"
    )


def _run_policy(
    env: BroadbandSupportEnv,
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    tool_order: list[str],
) -> tuple[float, int, bool]:
    obs = env.reset(case_idx=env.case_idx)
    done = False
    episode_reward = 0.0
    steps = 0

    while not done:
        prompt = _format_prompt(obs, tool_order)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        response_ids = out[0][inputs["input_ids"].shape[-1] :]
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        try:
            action = parse_tool_choice(response_text, tool_order)
        except ValueError:
            action = {"tool": "get_account_details", "args": {}}
        obs, reward, done, _ = env.step(action)
        episode_reward += reward
        steps += 1

    return episode_reward, steps, bool(env.state["resolved"])


def evaluate(
    case_path: str,
    base_model_name: str,
    trained_model_path: str,
    seed: int = 42,
    split: float = 0.8,
) -> dict[str, Any]:
    env = BroadbandSupportEnv(case_path=case_path, max_steps=8, seed=seed)
    tool_order = list(TOOL_REGISTRY.keys())
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
    trained_model = AutoModelForCausalLM.from_pretrained(trained_model_path)

    total = len(env.cases)
    split_idx = int(total * split)
    eval_indices = list(range(split_idx, total))
    if not eval_indices:
        eval_indices = list(range(total))

    before_rewards, before_steps, before_success = [], [], []
    after_rewards, after_steps, after_success = [], [], []

    for idx in eval_indices:
        env.case_idx = idx
        r, s, ok = _run_policy(env, tokenizer, base_model, tool_order)
        before_rewards.append(r)
        before_steps.append(s)
        before_success.append(ok)

        env.case_idx = idx
        r, s, ok = _run_policy(env, tokenizer, trained_model, tool_order)
        after_rewards.append(r)
        after_steps.append(s)
        after_success.append(ok)

    return {
        "num_eval_cases": len(eval_indices),
        "before": {
            "success_rate": round(sum(before_success) / len(before_success), 4),
            "avg_reward": round(mean(before_rewards), 4),
            "avg_steps": round(mean(before_steps), 4),
            "rewards": before_rewards,
        },
        "after": {
            "success_rate": round(sum(after_success) / len(after_success), 4),
            "avg_reward": round(mean(after_rewards), 4),
            "avg_steps": round(mean(after_steps), 4),
            "rewards": after_rewards,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs PPO-trained policy quality.")
    parser.add_argument("--case-path", type=str, default="cases.json")
    parser.add_argument("--base-model", type=str, default="distilgpt2")
    parser.add_argument("--trained-model", type=str, default="artifacts/ppo_model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=float, default=0.8)
    args = parser.parse_args()

    result = evaluate(
        case_path=args.case_path,
        base_model_name=args.base_model,
        trained_model_path=args.trained_model,
        seed=args.seed,
        split=args.split,
    )
    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows = [
        "phase,success_rate,avg_reward,avg_steps",
        f"before,{result['before']['success_rate']},{result['before']['avg_reward']},{result['before']['avg_steps']}",
        f"after,{result['after']['success_rate']},{result['after']['avg_reward']},{result['after']['avg_steps']}",
    ]
    (out_dir / "summary.csv").write_text("\n".join(rows), encoding="utf-8")
    print(f"Evaluation complete. Results written to {out_dir}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import BroadbandSupportEnv
from tools import TOOL_REGISTRY
from train.action_parser import parse_tool_choice


def _build_prompt(obs: dict[str, Any], tools: list[str]) -> str:
    history = "\n".join(f"- {step}" for step in obs["history"]) or "- (none)"
    numbered = "\n".join(f"{idx + 1}. {tool}" for idx, tool in enumerate(tools))
    return (
        f"Customer Issue: {obs['customer_message']}\n\n"
        f"Previous Steps:\n{history}\n\n"
        f"Last Tool Result:\n{obs['last_result']}\n\n"
        f"Choose exactly one tool by returning only the number.\n"
        f"{numbered}\n"
    )


def rollout_model(
    env: BroadbandSupportEnv,
    model_name_or_path: str,
    *,
    case_idx: int = 0,
    max_steps: int = 8,
) -> list[dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path)

    tool_order = list(TOOL_REGISTRY.keys())
    obs = env.reset(case_idx=case_idx)
    done = False
    trajectory: list[dict[str, Any]] = []

    while not done and len(trajectory) < max_steps:
        prompt = _build_prompt(obs, tool_order)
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
        trajectory.append(
            {
                "tool": action["tool"],
                "reward": float(reward),
                "done": bool(done),
                "last_result": obs["last_result"],
            }
        )

    return trajectory


def compare_base_vs_trained(
    base_model: str = "distilgpt2",
    trained_model: str = "artifacts/ppo_model",
    case_idx: int = 0,
) -> dict[str, Any]:
    env_base = BroadbandSupportEnv(case_path="cases.json", max_steps=8, seed=42)
    env_trained = BroadbandSupportEnv(case_path="cases.json", max_steps=8, seed=42)

    before = rollout_model(env_base, base_model, case_idx=case_idx, max_steps=8)
    after = rollout_model(env_trained, trained_model, case_idx=case_idx, max_steps=8)

    return {
        "case_idx": case_idx,
        "customer_message": env_base.case["customer_message"],
        "before": before,
        "after": after,
        "before_resolved": bool(env_base.state["resolved"]),
        "after_resolved": bool(env_trained.state["resolved"]),
    }


# Broadband Support OpenEnv

Tool-based reinforcement learning environment for telecom troubleshooting with controlled realism.

## 1) Problem

Train an LLM agent to solve real-world-style broadband support incidents by choosing tools step-by-step, receiving immediate rewards, and learning better resolution policies over episodes.

## 2) Environment

Locked interaction loop:

```text
Customer (Simulated)
        ↓
LLM Agent (Policy)
        ↓
Tool Call (Action)
        ↓
Environment (Controlled Real Data)
        ↓
Tool Output + Reward
        ↓
Next Step
```

Training-facing environment: `env.py` with `BroadbandSupportEnv`.

- `reset()` samples one case from `cases.json` and initializes episode flags.
- `step({"tool": "...", "args": {}})` dispatches a deterministic tool and returns `(obs, reward, done, info)`.
- Observation includes customer message, tool history, and last tool result.
- Max step budget defaults to 8.

## 3) Tools

Defined in `tools.py` and exposed through `TOOL_REGISTRY`.

- Context: `get_account_details`, `get_user_broadband_location`
- Diagnostics: `run_speed_test`, `get_ping_stats`, `get_router_stats`
- Knowledge: `search_troubleshooting_docs`
- Actions: `change_dns_settings`, `restart_router`, `create_support_ticket`
- Finalization: `resolve_ticket`

Tool behavior is deterministic for a given case/state.

## 4) Reward Design

Implemented in `env.py` with mixed guidance + causal effectiveness:

- Step penalty: `-0.1`
- Light path guidance: `+0.4` in-path, `-0.3` out-of-path
- Causal rewards based on observed state:
  - diagnostics rewarded when they reveal likely root-cause signals
  - actions rewarded when they match issue/metrics context
  - poor action-context matches are penalized
- Final resolve:
  - Correctly resolved: `+5`
  - Incorrectly resolved: `-3`
- Reward clipped to `[-5, +5]` for PPO stability

Resolution check:

- `_is_correctly_resolved()` validates required solution-path coverage.
- Optional order-sensitive check is supported by config.

Reward tests: `tests/test_rewards.py`.

## 5) Training Method (Real PPO with TRL)

Training entrypoint: `train/train_ppo.py`.

- Episodes: configurable (`500-2000` recommended; default `800`)
- Max steps: configurable (default `8`)
- Update cadence: configurable (default every `8` episodes)
- Action-space constrained decoding (model returns a tool number only)
- PPO updates through `trl.PPOTrainer.step(...)` with query/response tensors and scalar rewards
- Artifacts:
  - checkpoints: `artifacts/checkpoints/`
  - run metrics: `train/runs/<timestamp>/metrics.json`
- training interaction trace: `train/runs/<timestamp>/interactions.jsonl`
  - trained model weights: `artifacts/ppo_model/`

Config file: `train/config.py`.
Prompt contract: `train/prompt_template.txt`.
Strict action parser: `train/action_parser.py`.

## 6) Results and Graphs

Evaluation scripts:

- Metrics (base vs trained): `eval/evaluate.py`
- Generalization (seen vs unseen): `eval/evaluate_unseen.py`
- Plots: `eval/plot_metrics.py`
- Generalization plots: `eval/plot_generalization.py`

Generated outputs:

- `eval/results/metrics.json`
- `eval/results/summary.csv`
- `eval/results/reward_curve.png`
- `eval/results/success_curve.png`
- `eval/results/before_after.png`
- `eval/results/seen_unseen_metrics.json`
- `eval/results/seen_unseen_summary.csv`
- `eval/results/generalization_success.png`
- `eval/results/generalization_reward.png`

Before vs After target table:

| Metric | Before | After |
| --- | --- | --- |
| Success | 30% | 75% |
| Reward | low | high |
| Steps | high | lower |

## 7) Demo

Notebook: `demo/demo.ipynb` (Colab-ready).

Demo flow:

```text
User: Internet slow
Agent:
→ run_speed_test
→ get_ping_stats
→ change_dns_settings
→ resolve_ticket
```

Notebook shows:

- tool calls
- step rewards
- final resolved state
- side-by-side trajectory comparison:
  - BEFORE: base model
  - AFTER: PPO-trained model
  - step-by-step tool choices and terminal resolution
- training-time interactions (from `interactions.jsonl`):
  - prompt
  - model raw output
  - parsed tool
  - reward per step

You can also run trajectory comparison directly in Python via `demo/compare_trajectories.py`.

Example judge-facing output format:

```text
--- BEFORE (Base Model) ---
Step 1: restart_router
Step 2: restart_router
Step 3: resolve_ticket
Resolved: False

--- AFTER (PPO Model) ---
Step 1: run_speed_test
Step 2: get_ping_stats
Step 3: change_dns_settings
Step 4: resolve_ticket
Resolved: True
```

## Repo Structure

```text
project/
│
├── env.py
├── tools.py
├── cases.json
│
├── train/
│   ├── action_parser.py
│   ├── config.py
│   ├── prompt_template.txt
│   ├── train_ppo.py
│   └── validate_cases.py
│
├── eval/
│   ├── evaluate.py
│   └── plot_metrics.py
│
├── demo/
│   ├── compare_trajectories.py
│   └── demo.ipynb
│
├── tests/
│   └── test_rewards.py
│
└── README.md
```

## Quickstart

```bash
python train/validate_cases.py
python train/train_ppo.py --episodes 800 --max-steps 8 --update-every 8
python eval/evaluate.py --base-model distilgpt2 --trained-model artifacts/ppo_model
python eval/evaluate_unseen.py --base-model distilgpt2 --trained-model artifacts/ppo_model
python eval/plot_metrics.py
python eval/plot_generalization.py
```

## OpenEnv Notes

Existing production OpenEnv server remains available under `server/` for API-based serving and deployment.  
The new `env.py` path is optimized for local RL experimentation and reproducible case-driven training.

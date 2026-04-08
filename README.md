---
title: BroadbandCare Environment Server
emoji: 🧑‍💻
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# 🧑‍💻 BroadbandCare — Fiber ISP Customer Support Simulation

> **OpenEnv Hackathon Submission** — A realistic training environment where AI agents learn to handle fiber internet customer support calls step-by-step.

[![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-blue)](https://github.com/meta-pytorch/OpenEnv)
[![HuggingFace Spaces](https://img.shields.io/badge/HuggingFace-Spaces-yellow)](https://huggingface.co/spaces)

---

## 🎯 What is BroadbandCare?

BroadbandCare is an **OpenEnv-compliant simulation environment** for training and evaluating AI agents on real-world fiber internet customer support tasks.

**You are NOT building a chatbot.** You are building a world where:
- 🎭 A **simulated customer** reacts to the agent's behavior
- 🖥️ A **mock ISP backend** provides real system responses
- 🤖 An **AI agent** learns the correct support procedures

The agent must learn: what to ask, when to ask it, how to handle angry customers, and when to fix vs. escalate.

---

## 🧩 Tasks

| # | Task | Difficulty | Description |
|---|------|-----------|-------------|
| 1 | `change_mobile_number` | 🟢 Easy | Update customer's registered mobile number |
| 2 | `recharge_not_working` | 🟡 Medium | Recharge paid but internet not working |
| 3 | `no_internet_angry` | 🔴 Hard | No internet + red modem light + angry customer |

### 🟢 Task 1 — Change Mobile Number (Easy)
Customer wants to update their registered mobile number.

**Required steps (in order):**
`greet` → `ask_account_id` → `verify_identity` → `ask_new_mobile` → `confirm_update` → `update_system` → `close_ticket`

**Baseline score:** ~0.70

### 🟡 Task 2 — Recharge Not Working (Medium)
Customer paid for a recharge plan but internet is still offline.

**Required steps (in order):**
`greet` → `show_empathy` → `ask_account_id` → `ask_transaction_id` → `verify_payment` → `activate_service` → `confirm_resolution` → `close_ticket`

**Key challenge:** Agent is heavily penalised for skipping empathy before business questions.

**Baseline score:** ~0.55

### 🔴 Task 3 — No Internet, Angry Customer (Hard)
Customer has no internet with a red modem light and is furious. The agent must de-escalate, diagnose via backend, then choose the correct resolution path (remote fix or technician visit) based on what the system reports.

**Required steps (in order):**
`greet` → `de_escalate` → `ask_account_id` → `ask_symptom_details` → `check_line_status` → [`remote_fix` OR `schedule_technician`] → `confirm_fix` → `close_ticket`

**Key challenges:**
- Skip de-escalation → -0.20 penalty
- Wrong resolution branch → -0.05 penalty
- Customer hangs up if patience drops to 0 (episode ends)

**Baseline score:** ~0.35

---

## 🎮 Action Space

All actions are structured with an `action_type` string and an optional `payload` dict:

```python
BroadbandcareAction(action_type="greet")
BroadbandcareAction(action_type="verify_identity", payload={"dob": "1990-05-01"})
BroadbandcareAction(action_type="update_system",   payload={"new_mobile": "9876543210"})
```

| Action Type | Description | Tasks |
|------------|-------------|-------|
| `greet` | Greet customer professionally | All |
| `show_empathy` | Acknowledge customer's frustration | T2 |
| `de_escalate` | Calm an angry customer | T3 |
| `ask_account_id` | Request account/plan ID | All |
| `verify_identity` | Verify via DOB or last payment | All |
| `ask_new_mobile` | Request new mobile number | T1 |
| `confirm_update` | Confirm details before changes | T1 |
| `update_system` | Commit changes to backend | T1 |
| `ask_transaction_id` | Request payment reference | T2 |
| `verify_payment` | Verify transaction in system | T2 |
| `activate_service` | Push service activation | T2 |
| `confirm_resolution` | Confirm issue resolved | T2 |
| `ask_symptom_details` | Ask about modem lights/cables | T3 |
| `check_line_status` | Query backend for line faults | T3 |
| `remote_fix` | Apply remote line reset | T3 |
| `schedule_technician` | Book technician visit | T3 |
| `confirm_fix` | Confirm fix complete | T3 |
| `close_ticket` | Close ticket and thank customer | All |

---

## 👁️ Observation Space

Each step returns a `BroadbandcareObservation`:

| Field | Type | Description |
|-------|------|-------------|
| `customer_message` | `str` | What the customer said |
| `system_feedback` | `str` | ISP backend response (empty if no backend query) |
| `customer_mood` | `str` | `cooperative` / `neutral` / `angry` / `hung_up` |
| `customer_patience` | `int` | Remaining patience points (0–3) |
| `task_phase` | `str` | Current state-machine phase name |
| `valid_next_actions` | `List[str]` | Legal next actions (strong hint) |
| `episode_score` | `float` | Cumulative normalised score [0.0, 1.0] |
| `step_count` | `int` | Steps taken in this episode |
| `reward` | `float` | Step reward |
| `done` | `bool` | Whether episode is complete |

---

## 🏆 Reward Design

Rewards provide **partial progress signals** at every step — not just at episode end.

### Per-step rewards
| Task | Correct step reward | Notes |
|------|--------------------|----|
| T1 | +0.10 | 7 required steps |
| T2 | +0.08 | 8 required steps |
| T3 | +0.08 | 8 required steps |

### Bonus rewards
| Event | Reward | Task |
|-------|--------|------|
| Episode completion (all steps) | +0.20 / +0.18 / +0.16 | T1/T2/T3 |
| Empathy shown before business steps | +0.10 | T2 |
| De-escalation before technical steps | +0.25 | T3 |
| Correct resolution branch chosen | +0.15 | T3 |
| No repeated actions | +0.10 | T1 |
| Payment verified correctly | +0.06 | T2 |

### Penalties
| Event | Penalty | Task |
|-------|--------|------|
| Wrong-order action | -0.05 | All |
| Skipped empathy | -0.10 | T2 |
| Skipped de-escalation | -0.20 | T3 |
| Wrong resolution branch | -0.05 | T3 |
| Each patience point lost | patience reduced | All |
| Max steps exceeded | -0.10 | All |

All scores normalised to **[0.0, 1.0]** at episode end.

---

## 🚀 Quick Start

### Install
```bash
pip install openenv-core>=0.2.2
```

### Run server locally
```bash
cd broadbandcare
# Task 1 (Easy)
BROADBANDCARE_TASK=change_mobile_number uv run server

# Task 2 (Medium)
BROADBANDCARE_TASK=recharge_not_working uv run server

# Task 3 (Hard)
BROADBANDCARE_TASK=no_internet_angry uv run server
```

### Python client (sync)
```python
from broadbandcare import BroadbandcareAction, BroadbandcareEnv

with BroadbandcareEnv(base_url="http://localhost:8000").sync() as env:
    obs = env.reset()
    print(obs.customer_message)

    result = env.step(BroadbandcareAction(action_type="greet"))
    print(result.observation.customer_message)
    print(result.reward)
```

### Run baseline inference
```bash
export HF_TOKEN=hf_your_token_here
export BROADBANDCARE_TASK=change_mobile_number   # server must be running
python inference.py
```

---

## 🐳 Docker

### Build
```bash
docker build -t broadbandcare-env:latest -f server/Dockerfile .
```

### Run
```bash
# Task 1
docker run -p 8000:8000 -e BROADBANDCARE_TASK=change_mobile_number broadbandcare-env:latest

# Task 2
docker run -p 8000:8000 -e BROADBANDCARE_TASK=recharge_not_working broadbandcare-env:latest

# Task 3
docker run -p 8000:8000 -e BROADBANDCARE_TASK=no_internet_angry broadbandcare-env:latest
```

---

## ☁️ Deploy to HuggingFace Spaces

```bash
# Login
huggingface-cli login

# Deploy
openenv push --repo-id your-username/broadbandcare
```

After deployment, the space will expose:
- **`/web`** — Interactive UI for exploring the environment
- **`/docs`** — OpenAPI/Swagger documentation
- **`/health`** — Health check endpoint
- **`/reset`** — Reset the environment (POST)
- **`/step`** — Execute an action (POST)
- **`/state`** — Get current state (GET)

---

## 📁 Project Structure

```
broadbandcare/
├── openenv.yaml                    # OpenEnv manifest + task metadata
├── models.py                       # BroadbandcareAction, BroadbandcareObservation
├── client.py                       # BroadbandcareEnv (WebSocket client)
├── __init__.py                     # Public API exports
├── inference.py                    # ← MANDATORY baseline inference script
├── README.md                       # This file
├── pyproject.toml                  # Package dependencies
├── uv.lock                         # Locked dependencies
└── server/
    ├── broadbandcare_environment.py  # Full state machine + MockISPBackend
    ├── app.py                        # FastAPI server (task routing)
    ├── Dockerfile                    # Container image
    └── requirements.txt              # Docker dependencies
```

---

## 🧪 What Makes This Environment Special

| Feature | Description |
|---------|-------------|
| **Reactive customer** | Customer mood and patience change based on agent behavior |
| **Deterministic** | Same seed → same customer, same backend state → reproducible scoring |
| **Partial rewards** | Step-level rewards guide learning, not just binary episode success |
| **Penalised bad behavior** | Skipping empathy and de-escalation are explicitly penalised |
| **Backend integration** | Mock ISP backend provides real system feedback with seeded state |
| **Branch reasoning** | Task 3 requires reading backend state to choose the right resolution |
| **Anger management** | Customer patience mechanic forces agents to handle emotions |

---

## 📊 Baseline Scores (Qwen/Qwen2.5-72B-Instruct)

| Task | Score | Difficulty |
|------|-------|-----------|
| `change_mobile_number` | ~0.70 | 🟢 Easy |
| `recharge_not_working` | ~0.55 | 🟡 Medium |
| `no_internet_angry` | ~0.35 | 🔴 Hard |
| **Average** | **~0.53** | |

---

## 🔧 Environment Variables

| Variable | Required | Default | Description |
|----------|---------|---------|-------------|
| `BROADBANDCARE_TASK` | No | `change_mobile_number` | Task to serve |
| `HF_TOKEN` | Yes (inference) | — | HuggingFace API key |
| `API_BASE_URL` | No | `https://router.huggingface.co/v1` | LLM endpoint |
| `MODEL_NAME` | No | `Qwen/Qwen2.5-72B-Instruct` | LLM model name |
| `LOCAL_IMAGE_NAME` | No | — | Docker image for local testing |
| `BROADBANDCARE_URL` | No | `http://localhost:8000` | Existing server URL |

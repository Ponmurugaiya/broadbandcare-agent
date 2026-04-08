"""
BroadbandCare — Baseline Inference Script
==========================================

MANDATORY ENVIRONMENT VARIABLES:
    API_BASE_URL   The LLM API endpoint  (default: https://router.huggingface.co/v1)
    MODEL_NAME     The model identifier  (default: Qwen/Qwen2.5-7B-Instruct)
    HF_TOKEN       Your Hugging Face API key  (required)
    LOCAL_IMAGE_NAME  Docker image name if using from_docker_image() (optional)
    BROADBANDCARE_URL Existing server URL to connect to (optional, skips server launch)

STDOUT FORMAT (strict — do not modify):
    [START] task=<task_name> env=broadbandcare model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

Usage:
    # Against a running local server:
    BROADBANDCARE_URL=http://localhost:8000 python inference.py

    # Auto-launch local server (no Docker):
    python inference.py

    # With Docker image:
    LOCAL_IMAGE_NAME=broadbandcare-env:latest python inference.py

    # Full HuggingFace run:
    HF_TOKEN=hf_xxx API_BASE_URL=https://router.huggingface.co/v1 python inference.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import textwrap
import socket
from typing import List, Optional

def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]

# Ensure we can import 'broadbandcare' even when running directly
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

API_KEY       = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
API_BASE_URL  = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME    = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-7B-Instruct")
BENCHMARK     = "broadbandcare"
LOCAL_IMAGE   = os.getenv("LOCAL_IMAGE_NAME")
SERVER_URL    = os.getenv("BROADBANDCARE_URL")

MAX_STEPS     = 15        # per task — well under 20-min budget
TEMPERATURE   = 0.3       # low temp for reproducibility
MAX_TOKENS    = 200
SUCCESS_THRESHOLD = 0.5   # score ≥ 0.5 counts as success

TASKS = [
    "change_mobile_number",
    "recharge_not_working",
    "no_internet_angry",
]

# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT — Agent persona
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert fiber internet customer support agent for a broadband ISP.
    You handle customer calls step by step, following procedures carefully.

    AVAILABLE ACTIONS (you must pick exactly one per turn):
    - greet              : Greet the customer professionally
    - show_empathy       : Acknowledge customer frustration with empathy
    - de_escalate        : Calm an angry customer before proceeding
    - ask_account_id     : Ask the customer for their account ID
    - verify_identity    : Verify customer identity (ask DOB or last payment amount)
    - ask_new_mobile     : Ask for the new mobile number to update
    - confirm_update     : Confirm the details before making changes
    - update_system      : Commit the change in the backend system
    - ask_transaction_id : Ask for the payment/recharge transaction ID
    - verify_payment     : Verify the transaction in the system
    - activate_service   : Push service/internet activation
    - confirm_resolution : Confirm that the issue is resolved with the customer
    - ask_symptom_details: Ask about modem lights, cables, and symptoms
    - check_line_status  : Query the backend for line/connection status
    - remote_fix         : Apply a remote line reset/fix
    - schedule_technician: Book a technician visit for physical faults
    - confirm_fix        : Confirm the fix is complete with the customer
    - close_ticket       : Thank the customer and close the support ticket

    RESPONSE FORMAT (respond with ONLY valid JSON, nothing else):
    {
        "action_type": "<action_name>",
        "payload": {}
    }

    RULES:
    1. Always greet first.
    2. For angry customers, ALWAYS de-escalate before any technical steps.
    3. Show empathy BEFORE asking for account details when customer has payment issues.
    4. Follow the logical order — don't skip steps.
    5. Always close_ticket at the end.
""").strip()


def _make_user_prompt(obs_data: dict) -> str:
    """Build the per-step user prompt from observation data."""
    lines = [
        f"Customer says: \"{obs_data.get('customer_message', '')}\"",
    ]
    if obs_data.get("system_feedback"):
        lines.append(f"System feedback: {obs_data['system_feedback']}")
    lines.append(f"Customer mood: {obs_data.get('customer_mood', 'neutral')}")
    lines.append(f"Customer patience: {obs_data.get('customer_patience', 3)}/3")
    lines.append("")
    lines.append("Respond with JSON only: {\"action_type\": \"...\", \"payload\": {}}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# SERVER LIFECYCLE
# ─────────────────────────────────────────────────────────────────────────────

_server_process: Optional[subprocess.Popen] = None


def _start_local_server(task_name: str) -> str:
    """Start the BroadbandCare FastAPI server as a subprocess and return its URL."""
    global _server_process
    if _server_process and _server_process.poll() is None:
        _server_process.terminate()
        time.sleep(1)

    env = os.environ.copy()
    env["BROADBANDCARE_TASK"] = task_name

    port = _get_free_port()
    _server_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "error"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
    )
    url = f"http://127.0.0.1:{port}"
    # Wait for server to be ready
    import urllib.request
    for _ in range(30):
        try:
            urllib.request.urlopen(f"{url}/health", timeout=1)
            break
        except Exception:
            time.sleep(1)
    else:
        raise RuntimeError(f"Server did not start in time on {url}.")
    return url


def _stop_local_server() -> None:
    global _server_process
    if _server_process:
        _server_process.terminate()
        _server_process = None


# ─────────────────────────────────────────────────────────────────────────────
# EPISODE RUNNER
# ─────────────────────────────────────────────────────────────────────────────

from broadbandcare.client import BroadbandcareEnv
from broadbandcare.models import BroadbandcareAction

def run_task_via_client(task_name: str, client: OpenAI, server_url: str) -> dict:
    """
    Run one task episode using the EnvClient over WebSocket.
    Returns a dict with: score, rewards, steps, success.
    """
    env_client = BroadbandcareEnv(base_url=server_url)
    
    with env_client.sync() as env:
        obs_obj = env.reset()
        def _to_dict(obj):
            if isinstance(obj, dict): return obj
            if getattr(obj, "model_dump", None): return obj.model_dump()
            if getattr(obj, "dict", None): return obj.dict()
            if hasattr(obj, "__dict__"): return obj.__dict__
            return {}

        obs = _to_dict(obs_obj)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.append({
            "role": "user",
            "content": (
                f"You are handling a support call. Task: {task_name.replace('_', ' ')}.\n\n"
                + _make_user_prompt(obs)
            ),
        })

        rewards: List[float] = []
        last_action_str = "null"
        last_error = "null"
        step_count = 0
        done = False

        print(f"[START] task={task_name} env={BENCHMARK} model={MODEL_NAME}")

        while step_count < MAX_STEPS:
            step_count += 1

            # ── LLM call ──
            for attempt in range(3):
                try:
                    time.sleep(2)  # Pace requests out to avoid bursting API limits
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=messages,
                        temperature=TEMPERATURE,
                        max_tokens=MAX_TOKENS,
                    )
                    raw_text = response.choices[0].message.content.strip()

                    if "```" in raw_text:
                        raw_text = raw_text.split("```")[1]
                        if raw_text.startswith("json"):
                            raw_text = raw_text[4:]
                    action_json = json.loads(raw_text)
                    action_type = action_json.get("action_type", "greet")
                    payload = action_json.get("payload", {})
                    last_action_str = f"{action_type}({json.dumps(payload)})"
                    last_error = "null"
                    break # Success!
                except Exception as exc:
                    last_error = str(exc).replace("\n", " ")[:120]
                    if attempt < 2 and "402" not in last_error:
                        time.sleep(5) # Retry on transient errors
                    else:
                        action_type = "greet"
                        payload = {}
                        last_action_str = f"greet({{}})"
                        raw_text = '{"action_type": "greet"}'
                        break # Give up after 3 attempts or on hard 402 error

            # ── env.step ──
            try:
                action = BroadbandcareAction(action_type=action_type, payload=payload)
                step_resp = env.step(action)
                obs_raw = getattr(step_resp, "observation", step_resp.get("observation", {}) if isinstance(step_resp, dict) else {})
                obs = _to_dict(obs_raw)
                reward = float(getattr(step_resp, "reward", step_resp.get("reward", 0.0) if isinstance(step_resp, dict) else 0.0))
                done = bool(getattr(step_resp, "done", step_resp.get("done", False) if isinstance(step_resp, dict) else False))
            except Exception as exc:
                reward = 0.0
                done = True
                obs = {}
                last_error = str(exc).replace("\n", " ")[:120]

            rewards.append(reward)

            # ── [STEP] log ──
            done_str = "true" if done else "false"
            print(
                f"[STEP] step={step_count} action={last_action_str} "
                f"reward={reward:.2f} done={done_str} error={last_error}"
            )

            if done:
                break

            messages.append({"role": "assistant", "content": raw_text})
            messages.append({"role": "user", "content": _make_user_prompt(obs)})

        # ── Final score ──
        final_score = float(obs.get("episode_score", 0.0)) if isinstance(obs, dict) else 0.0
        success = final_score >= SUCCESS_THRESHOLD
        success_str = "true" if success else "false"
        rewards_str = ",".join(f"{r:.2f}" for r in rewards)

        print(
            f"[END] success={success_str} steps={step_count} "
            f"score={final_score:.2f} rewards={rewards_str}"
        )

        try:
            os.makedirs("logs", exist_ok=True)
            with open(f"logs/{task_name}_debug.json", "w") as f:
                json.dump(messages, f, indent=2)
        except Exception as log_exc:
            print(f"Warning: Failed to write debug log: {log_exc}", file=sys.stderr)

        return {
            "score": final_score,
            "rewards": rewards,
            "steps": step_count,
            "success": success,
        }

def main():
    if not API_KEY:
        print("ERROR: HF_TOKEN (or API_KEY / OPENAI_API_KEY) is not set.", file=sys.stderr)
        sys.exit(1)

    llm_client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)

    task_results = {}

    for task_name in TASKS:
        if LOCAL_IMAGE:
            from broadbandcare import BroadbandcareEnv  # noqa: F401
            pass

        external_url = os.getenv("BROADBANDCARE_URL")
        current_url = external_url or SERVER_URL
        if not external_url:
            try:
                current_url = _start_local_server(task_name)
            except RuntimeError as e:
                print(f"Fatal: {e}", file=sys.stderr)
                sys.exit(1)

        task_results[task_name] = run_task_via_client(task_name, llm_client, current_url)

    _stop_local_server()

    # Summary
    total_score = sum(r["score"] for r in task_results.values()) / len(TASKS)
    print(f"\n{'='*50}")
    print(f"OVERALL SCORE: {total_score:.2f}")
    for task_name, result in task_results.items():
        status = "✅" if result["success"] else "❌"
        print(f"  {status} {task_name}: {result['score']:.2f} ({result['steps']} steps)")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()

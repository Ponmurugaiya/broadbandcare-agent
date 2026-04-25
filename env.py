from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from tools import TOOL_REGISTRY, execute_tool


class BroadbandSupportEnv:
    def __init__(
        self,
        case_path: str | Path = "cases.json",
        max_steps: int = 8,
        seed: int | None = None,
        order_sensitive_resolution: bool = False,
    ) -> None:
        self.case_path = Path(case_path)
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.order_sensitive_resolution = order_sensitive_resolution
        self.cases: list[dict[str, Any]] = json.loads(self.case_path.read_text(encoding="utf-8"))

        self.case: dict[str, Any] = {}
        self.case_idx: int | None = None
        self.state: dict[str, Any] = {}

    def reset(self, case_idx: int | None = None) -> dict[str, Any]:
        if case_idx is None:
            self.case_idx = self.rng.randrange(len(self.cases))
        else:
            if case_idx < 0 or case_idx >= len(self.cases):
                raise IndexError(f"case_idx {case_idx} out of range")
            self.case_idx = case_idx

        self.case = self.cases[self.case_idx]
        self.state = {
            "steps": [],
            "resolved": False,
            "dns_fixed": False,
            "router_restarted": False,
            "escalated": False,
            "attempted_resolve": False,
            "invalid_actions": 0,
            "diagnostics_done": set(),
        }
        return self._get_observation()

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        tool = action.get("tool")
        args = action.get("args", {})

        if not isinstance(tool, str) or not isinstance(args, dict):
            self.state["invalid_actions"] += 1
            reward = -1.5
            done = self._check_done(invalid=True)
            return self._get_observation({"error": "Invalid action format"}), reward, done, {}

        if tool not in TOOL_REGISTRY:
            self.state["invalid_actions"] += 1
            reward = -1.5
            done = self._check_done(invalid=True)
            return self._get_observation({"error": f"Unknown tool: {tool}"}), reward, done, {}

        result = execute_tool(tool, case=self.case, state=self.state, args=args)
        self.state["steps"].append(tool)
        if tool in {"run_speed_test", "get_ping_stats", "get_router_stats"}:
            self.state["diagnostics_done"].add(tool)
        reward = self._compute_reward(tool)
        if tool == "resolve_ticket":
            self.state["resolved"] = self._is_correctly_resolved()

        done = self._check_done()
        obs = self._get_observation(result)
        return obs, reward, done, {}

    def _get_observation(self, last_result: Any = None) -> dict[str, Any]:
        return {
            "customer_message": self.case["customer_message"],
            "history": self.state["steps"],
            "last_result": last_result,
            "available_tools": list(TOOL_REGISTRY.keys()),
        }

    def _compute_reward(self, tool: str) -> float:
        reward = -0.1  # step cost
        issue = self.case["issue_type"]
        account = self.case["account"]
        speed = self.case["metrics"]["speed_test"]
        ping = self.case["metrics"]["ping"]
        router = self.case["metrics"]["router"]

        # Small guidance bonus for known good paths, but not dominant.
        if tool in self.case["solution_path"]:
            reward += 0.4
        else:
            reward -= 0.3

        # Causal diagnostic rewards.
        if tool == "run_speed_test":
            reward += 0.8 if speed["download"] < (0.5 * account["plan_speed"]) else 0.1
        elif tool == "get_ping_stats":
            reward += 0.8 if (ping["avg"] > 90 or ping["loss"] > 3) else 0.1
        elif tool == "get_router_stats":
            reward += 0.8 if (router["signal"] in {"none", "weak"} or router["devices"] > 10) else 0.1

        # Action effectiveness rewards.
        elif tool == "change_dns_settings":
            reward += 1.0 if issue in {"slow_speed", "high_latency"} and ping["avg"] > 80 else -0.6
        elif tool == "restart_router":
            reward += 1.0 if issue in {"wifi_drop", "intermittent_connection", "frequent_disconnect"} else -0.6
        elif tool == "create_support_ticket":
            severe_outage = issue == "no_internet" or ping["loss"] >= 40 or speed["download"] <= 1.0
            reward += 1.0 if severe_outage else -0.6

        if tool == "resolve_ticket":
            has_signal = any(
                [
                    self.state["dns_fixed"],
                    self.state["router_restarted"],
                    self.state["escalated"],
                ]
            )
            if self._is_correctly_resolved() and has_signal:
                reward += 5.0
            else:
                reward -= 3.0

        # Guardrail against reward explosions.
        return float(max(-5.0, min(5.0, reward)))

    def _is_correctly_resolved(self) -> bool:
        expected = self.case["solution_path"]
        actual = self.state["steps"]
        if self.order_sensitive_resolution:
            return expected == actual[-len(expected) :]
        return set(expected).issubset(set(actual))

    def _check_done(self, invalid: bool = False) -> bool:
        if len(self.state["steps"]) >= self.max_steps:
            return True
        if invalid and self.state["invalid_actions"] >= 2:
            return True
        return bool(self.state.get("attempted_resolve"))

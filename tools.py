from __future__ import annotations

from typing import Any, Callable


def get_account_details(case: dict[str, Any]) -> dict[str, Any]:
    return case["account"]


def get_user_broadband_location(case: dict[str, Any]) -> str:
    return case["location"]


def run_speed_test(case: dict[str, Any]) -> dict[str, Any]:
    return case["metrics"]["speed_test"]


def get_ping_stats(case: dict[str, Any]) -> dict[str, Any]:
    return case["metrics"]["ping"]


def get_router_stats(case: dict[str, Any]) -> dict[str, Any]:
    return case["metrics"]["router"]


def search_troubleshooting_docs(issue: str) -> list[str]:
    docs = {
        "slow_speed": ["Check DNS", "Restart router", "Check usage throttling policy"],
        "no_internet": ["Check outage", "Restart router", "Create support ticket if LOS is red"],
        "high_latency": ["Check packet loss", "Try DNS update", "Switch to 5GHz channel if available"],
        "wifi_drop": ["Check router placement", "Reduce interference", "Restart router"],
        "intermittent_connection": ["Check ping stability", "Inspect router load", "Escalate for line test"],
        "frequent_disconnect": ["Inspect interference sources", "Restart router", "Escalate if unresolved"],
    }
    return docs.get(issue, [])


def change_dns_settings(state: dict[str, Any]) -> str:
    state["dns_fixed"] = True
    return "DNS updated"


def restart_router(state: dict[str, Any]) -> str:
    state["router_restarted"] = True
    return "Router restarted"


def create_support_ticket(state: dict[str, Any]) -> str:
    state["escalated"] = True
    return "Ticket created"


def resolve_ticket(state: dict[str, Any]) -> str:
    state["attempted_resolve"] = True
    return "Resolution attempted"


TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "get_account_details": {"kind": "case", "fn": get_account_details},
    "get_user_broadband_location": {"kind": "case", "fn": get_user_broadband_location},
    "run_speed_test": {"kind": "case", "fn": run_speed_test},
    "get_ping_stats": {"kind": "case", "fn": get_ping_stats},
    "get_router_stats": {"kind": "case", "fn": get_router_stats},
    "search_troubleshooting_docs": {"kind": "issue", "fn": search_troubleshooting_docs},
    "change_dns_settings": {"kind": "state", "fn": change_dns_settings},
    "restart_router": {"kind": "state", "fn": restart_router},
    "create_support_ticket": {"kind": "state", "fn": create_support_ticket},
    "resolve_ticket": {"kind": "state", "fn": resolve_ticket},
}


def execute_tool(
    tool_name: str,
    *,
    case: dict[str, Any],
    state: dict[str, Any],
    args: dict[str, Any] | None = None,
) -> Any:
    if tool_name not in TOOL_REGISTRY:
        raise KeyError(f"Unknown tool: {tool_name}")

    args = args or {}
    item = TOOL_REGISTRY[tool_name]
    kind = item["kind"]
    fn: Callable[..., Any] = item["fn"]

    if kind == "case":
        return fn(case)
    if kind == "state":
        return fn(state)
    if kind == "issue":
        issue = args.get("issue", case.get("issue_type"))
        return fn(issue)
    raise ValueError(f"Unsupported tool kind: {kind}")

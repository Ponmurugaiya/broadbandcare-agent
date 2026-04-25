import json
from pathlib import Path


ALLOWED_ISSUES = {
    "slow_speed",
    "no_internet",
    "high_latency",
    "wifi_drop",
    "intermittent_connection",
    "frequent_disconnect",
}

ALLOWED_TOOLS = {
    "get_account_details",
    "get_user_broadband_location",
    "run_speed_test",
    "get_ping_stats",
    "get_router_stats",
    "search_troubleshooting_docs",
    "change_dns_settings",
    "restart_router",
    "create_support_ticket",
    "resolve_ticket",
}

ALLOWED_SIGNALS = {"none", "weak", "medium", "strong"}


def _assert_range(name: str, value: float, low: float, high: float) -> None:
    if not (low <= value <= high):
        raise ValueError(f"{name}={value} out of range [{low}, {high}]")


def validate_case(case: dict, idx: int) -> None:
    required = {"issue_type", "customer_message", "location", "account", "metrics", "solution_path"}
    missing = required - set(case.keys())
    if missing:
        raise ValueError(f"case[{idx}] missing fields: {sorted(missing)}")

    if case["issue_type"] not in ALLOWED_ISSUES:
        raise ValueError(f"case[{idx}] invalid issue_type: {case['issue_type']}")

    if not isinstance(case["customer_message"], str) or not case["customer_message"].strip():
        raise ValueError(f"case[{idx}] customer_message must be non-empty string")
    if not isinstance(case["location"], str) or not case["location"].strip():
        raise ValueError(f"case[{idx}] location must be non-empty string")

    account = case["account"]
    metrics = case["metrics"]
    speed = metrics["speed_test"]
    ping = metrics["ping"]
    router = metrics["router"]

    _assert_range("plan_speed", float(account["plan_speed"]), 10, 1000)
    _assert_range("usage", float(account["usage"]), 0, 100)
    if not isinstance(account["throttled"], bool):
        raise ValueError(f"case[{idx}] account.throttled must be boolean")

    _assert_range("download", float(speed["download"]), 0, 1000)
    _assert_range("upload", float(speed["upload"]), 0, 1000)
    _assert_range("latency", float(speed["latency"]), 0, 2000)
    _assert_range("ping.avg", float(ping["avg"]), 0, 2000)
    _assert_range("ping.loss", float(ping["loss"]), 0, 100)
    _assert_range("router.devices", float(router["devices"]), 0, 100)

    if router["signal"] not in ALLOWED_SIGNALS:
        raise ValueError(f"case[{idx}] invalid router.signal: {router['signal']}")

    if not isinstance(case["solution_path"], list) or not case["solution_path"]:
        raise ValueError(f"case[{idx}] solution_path must be non-empty list")
    for tool in case["solution_path"]:
        if tool not in ALLOWED_TOOLS:
            raise ValueError(f"case[{idx}] unknown tool in solution_path: {tool}")


def validate_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("cases.json must contain a list")
    if len(cases) < 20:
        raise ValueError(f"Expected at least 20 cases, found {len(cases)}")
    for idx, case in enumerate(cases):
        validate_case(case, idx)
    return cases


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    case_path = root / "cases.json"
    cases = validate_cases(case_path)
    print(f"Validated {len(cases)} cases from {case_path}")

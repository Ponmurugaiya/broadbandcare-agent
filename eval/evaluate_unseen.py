from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evaluate import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate seen vs unseen case generalization.")
    parser.add_argument("--seen-case-path", type=str, default="cases.json")
    parser.add_argument("--unseen-case-path", type=str, default="eval/cases_unseen.json")
    parser.add_argument("--base-model", type=str, default="distilgpt2")
    parser.add_argument("--trained-model", type=str, default="artifacts/ppo_model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=float, default=0.8)
    args = parser.parse_args()

    seen = evaluate(
        case_path=args.seen_case_path,
        base_model_name=args.base_model,
        trained_model_path=args.trained_model,
        seed=args.seed,
        split=args.split,
    )
    unseen = evaluate(
        case_path=args.unseen_case_path,
        base_model_name=args.base_model,
        trained_model_path=args.trained_model,
        seed=args.seed,
        split=0.0,  # evaluate on all unseen cases
    )

    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"seen": seen, "unseen": unseen}
    (out_dir / "seen_unseen_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = [
        "dataset,phase,success_rate,avg_reward,avg_steps",
        f"seen,before,{seen['before']['success_rate']},{seen['before']['avg_reward']},{seen['before']['avg_steps']}",
        f"seen,after,{seen['after']['success_rate']},{seen['after']['avg_reward']},{seen['after']['avg_steps']}",
        f"unseen,before,{unseen['before']['success_rate']},{unseen['before']['avg_reward']},{unseen['before']['avg_steps']}",
        f"unseen,after,{unseen['after']['success_rate']},{unseen['after']['avg_reward']},{unseen['after']['avg_steps']}",
    ]
    (out_dir / "seen_unseen_summary.csv").write_text("\n".join(rows), encoding="utf-8")
    print(f"Seen/unseen evaluation complete. Results written to {out_dir}")


if __name__ == "__main__":
    main()

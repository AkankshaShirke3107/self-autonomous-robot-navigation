"""Stage 7 / 7.2 end-to-end system evaluation and fair controller comparison script."""

import json
import tempfile
from pathlib import Path

from python.config.settings import SystemConfig
from python.rl.evaluate import compare_ppo_vs_baseline
from python.system.controller import format_system_output
from python.system.scenarios import run_scenarios, run_stage7_2_scenarios


def run_stage7_evaluation(
    model_path: str = "models/ppo_mine_inspector_tuned.zip",
    episodes: int = 10,
) -> dict:
    """Evaluate Stage 7 snapshots, Stage 7.2 scenarios, and fair 10-episode comparisons."""
    with tempfile.TemporaryDirectory() as tmpdir:
        hist_rb = str(Path(tmpdir) / "history_rb.json")
        hist_ppo = str(Path(tmpdir) / "history_ppo.json")

        rb_scenarios = run_scenarios(
            controller="rule_based", ppo_model_path=model_path, history_path=hist_rb
        )
        ppo_scenarios = run_scenarios(
            controller="ppo", ppo_model_path=model_path, history_path=hist_ppo
        )
        rb_72 = run_stage7_2_scenarios(
            controller="rule_based", ppo_model_path=model_path, history_path=None
        )
        ppo_72 = run_stage7_2_scenarios(
            controller="ppo", ppo_model_path=model_path, history_path=None
        )

    controller_comparison = compare_ppo_vs_baseline(
        model_path=model_path, episodes=episodes, include_corridor_benchmark=True
    )

    scenario_table = []
    for rb, pp in zip(rb_scenarios, ppo_scenarios):
        scenario_table.append(
            {
                "scenario": rb["scenario"],
                "expected_status": rb["expected_status"],
                "actual_status": rb["actual_status"],
                "status_ok": rb["status_matches_expected"],
                "visual": rb["visual_status"],
                "reliability": rb["reliability"],
                "obstacle": rb["obstacle_status"],
                "temperature": rb["temperature_status"],
                "rule_based_req_exec": f"{rb['requested_action']} -> {rb['executed_action']}",
                "ppo_req_exec": f"{pp['requested_action']} -> {pp['executed_action']}",
            }
        )

    stage72_table = []
    for rb, pp in zip(rb_72, ppo_72):
        stage72_table.append(
            {
                "scenario": rb["scenario"],
                "cycles": rb["cycles"],
                "status_ok": rb["all_statuses_matched"],
                "safety_ok": rb["safety_rules_held"] and pp["safety_rules_held"],
                "rb_req_exec": list(zip(rb["requested_actions"], rb["executed_actions"])),
                "ppo_req_exec": list(zip(pp["requested_actions"], pp["executed_actions"])),
                "rb_overrides": rb["safety_override_count"],
                "ppo_overrides": pp["safety_override_count"],
            }
        )

    sample_output = format_system_output(rb_scenarios[2]["cycle_result"])

    return {
        "scenario_evaluation": scenario_table,
        "all_statuses_matched": all(row["status_ok"] for row in scenario_table),
        "stage7_2_scenarios": stage72_table,
        "stage7_2_all_passed": all(
            row["status_ok"] and row["safety_ok"] for row in stage72_table
        ),
        "controller_comparison": controller_comparison,
        "sample_system_output": sample_output,
    }


if __name__ == "__main__":
    cfg = SystemConfig()
    summary = run_stage7_evaluation(
        model_path=cfg.ppo_model_path, episodes=cfg.evaluation_episodes
    )
    print("=== Stage 7: 10 End-to-End Scenarios ===")
    print(json.dumps(summary["scenario_evaluation"], indent=2))
    print("\nAll Stage 7 statuses matched expected:", summary["all_statuses_matched"])
    print("\n=== Stage 7.2: 10 Extended Simulation Scenarios (Requested -> Executed) ===")
    print(json.dumps(summary["stage7_2_scenarios"], indent=2))
    print("\nAll Stage 7.2 statuses & safety rules passed:", summary["stage7_2_all_passed"])
    print("\n=== Stage 7.2: Fair Controller Comparison (Identical Seeds) ===")
    print(json.dumps(summary["controller_comparison"], indent=2))
    print("\n=== Stage 7: Unified System Output Example (Scenario 3) ===")
    print(summary["sample_system_output"])

from __future__ import annotations

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = PROJECT_ROOT / "sumo-rl"


def parse_tripinfo(tripinfo_path: Path) -> dict[str, float]:
    """Extract exact completed-trip metrics and unfinished vehicles from SUMO tripinfo XML."""
    if not tripinfo_path.is_file():
        return {
            "mean_travel_time": np.nan,
            "mean_waiting_time": np.nan,
            "throughput": 0,
            "unfinished_trips": 0,
        }

    tree = ET.parse(tripinfo_path)
    root = tree.getroot()

    completed_durations: list[float] = []
    completed_waits: list[float] = []
    unfinished_count = 0

    for trip in root.findall("tripinfo"):
        arrival = float(trip.attrib.get("arrival", "-1"))
        duration = float(trip.attrib.get("duration", "0"))
        waiting_time = float(trip.attrib.get("waitingTime", "0"))
        if arrival >= 0:
            completed_durations.append(duration)
            completed_waits.append(waiting_time)
        else:
            unfinished_count += 1

    return {
        "mean_travel_time": float(np.mean(completed_durations)) if completed_durations else np.nan,
        "mean_waiting_time": float(np.mean(completed_waits)) if completed_waits else np.nan,
        "throughput": int(len(completed_durations)),
        "unfinished_trips": int(unfinished_count),
    }


def run_single_episode(
    net_file: Path,
    route_file: Path,
    controller_type: str,
    model_path: Path | None,
    test_seed: int,
    episode_seconds: int = 600,
    delta_time: int = 5,
    yellow_time: int = 2,
    min_green: int = 5,
    max_green: int = 50,
    temp_dir: Path = Path("eval_tmp"),
) -> dict[str, float]:
    from stable_baselines3 import DQN
    from sumo_rl import SumoEnvironment
    from sumo_rl.environment.observations import DefaultObservationFunction
    from traffic_dqn.sumo_components import PhaseAgeObservation, custom_queue_reward

    temp_dir.mkdir(parents=True, exist_ok=True)
    tripinfo_file = temp_dir / f"tripinfo_{controller_type}_s{test_seed}.xml"
    if tripinfo_file.is_file():
        tripinfo_file.unlink()

    use_fixed_ts = controller_type == "fixed_time"
    obs_class = PhaseAgeObservation if controller_type == "state" else DefaultObservationFunction
    reward_fn = custom_queue_reward if controller_type == "reward" else "diff-waiting-time"

    env = SumoEnvironment(
        net_file=str(net_file.resolve()),
        route_file=str(route_file.resolve()),
        use_gui=False,
        single_agent=True,
        fixed_ts=use_fixed_ts,
        num_seconds=episode_seconds,
        delta_time=delta_time,
        yellow_time=yellow_time,
        min_green=min_green,
        max_green=max_green,
        sumo_seed=test_seed,
        observation_class=obs_class,
        reward_fn=reward_fn,
        sumo_warnings=False,
        additional_sumo_cmd=f"--tripinfo-output {tripinfo_file.as_posix()} --tripinfo-output.write-unfinished true",
    )

    model = None
    if not use_fixed_ts:
        if model_path is None or not model_path.is_file():
            raise FileNotFoundError(f"Missing trained model checkpoint: {model_path}")
        model = DQN.load(str(model_path))

    queue_samples: list[float] = []
    try:
        obs, _ = env.reset(seed=test_seed)
        done = False
        while not done:
            if use_fixed_ts:
                action = 0  # Ignored by SumoEnvironment when fixed_ts=True
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            queue_samples.append(float(info.get("system_total_stopped", 0.0)))
    finally:
        env.close()

    trip_stats = parse_tripinfo(tripinfo_file)
    trip_stats["mean_queue_length"] = float(np.mean(queue_samples)) if queue_samples else np.nan
    return trip_stats

# Tweaked because the original code accepted every DQN checkpoint, 
# even if it was mid-training. 
# We only want to evaluate completed runs with a model.zip file.
def discover_trained_runs(outputs_dir: Path, required_timesteps: int = 10000) -> list[dict]:
    # Find trained DQN checkpoints matching our final training budget
    runs: list[dict] = []

    # Check whether the experiment output directory exists.
    if not outputs_dir.is_dir():
        return runs

    # Search each experiment folder for its configuration and model checkpoint.
    for cfg_path in sorted(outputs_dir.glob("*/run_config.json")):
        run_dir = cfg_path.parent
        model_zip = run_dir / "model.zip"

        # Skip experiments that do not have a saved model.
        if not model_zip.is_file():
            continue

        # Read the settings used to train this model.
        meta = json.loads(cfg_path.read_text(encoding="utf-8"))
        # Only evaluate the three seeds used in our final experiments.
        if int(meta["seed"]) not in {21, 42, 63}:
            continue

        # Only select models trained for exactly 10,000 timesteps.
        # This excludes our earlier 300-timestep smoke tests.
        trained_steps = int(meta.get("timesteps", 0))

        if trained_steps != required_timesteps:
            continue

        # Store information needed to evaluate the trained model.
        runs.append(
            {
                "controller": meta["variant"],
                "train_seed": int(meta["seed"]),
                "run_id": run_dir.name,
                "model_path": model_zip,
            }
        )

    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed-time and frozen DQN controllers.")
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--scenarios-dir", type=Path, default=PROJECT_ROOT / "scenarios")
    parser.add_argument("--outputs-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--test-seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--baseline-only", action="store_true", help="Run only fixed-time baseline")
    args = parser.parse_args()

    if not os.environ.get("SUMO_HOME") or not shutil.which("sumo"):
        raise RuntimeError("SUMO_HOME must be set and sumo must be on PATH.")

    net_file = args.repo_dir / "sumo_rl" / "nets" / "2way-single-intersection" / "single-intersection.net.xml"
    scenarios = ("balanced", "rush_hour", "burst")

    controllers: list[dict] = [{"controller": "fixed_time", "train_seed": -1, "run_id": "fixed_time", "model_path": None}]
    if not args.baseline_only:
        trained = discover_trained_runs(args.outputs_dir)
        print(f"Discovered {len(trained)} trained DQN checkpoints.")
        controllers.extend(trained)

    rows: list[dict] = []
    for scenario in scenarios:
        for test_seed in args.test_seeds:
            route_file = args.scenarios_dir / f"{scenario}_seed{test_seed}.rou.xml"
            if not route_file.is_file():
                raise FileNotFoundError(f"Missing scenario file: {route_file}. Run generate_scenarios.py first.")

            for ctrl in controllers:
                print(f"Evaluating {ctrl['controller']} (train_seed={ctrl['train_seed']}) on {scenario} (test_seed={test_seed})...")
                metrics = run_single_episode(
                    net_file=net_file,
                    route_file=route_file,
                    controller_type=ctrl["controller"],
                    model_path=ctrl["model_path"],
                    test_seed=test_seed,
                )
                rows.append(
                    {
                        "controller": ctrl["controller"],
                        "train_seed": ctrl["train_seed"],
                        "run_id": ctrl["run_id"],
                        "scenario": scenario,
                        "test_seed": test_seed,
                        **metrics,
                    }
                )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.DataFrame(rows)
    raw_csv = args.results_dir / "raw_evaluation_metrics.csv"
    raw_df.to_csv(raw_csv, index=False)

    # Aggregate mean +/- std grouped by controller and scenario
    metric_cols = ["mean_waiting_time", "mean_queue_length", "mean_travel_time", "throughput", "unfinished_trips"]
    grouped = raw_df.groupby(["scenario", "controller"], sort=False)[metric_cols].agg(["mean", "std"]).reset_index()

    summary_rows = []
    for _, r in grouped.iterrows():
        entry = {"scenario": r[("scenario", "")], "controller": r[("controller", "")]}
        for m in metric_cols:
            mean_val = r[(m, "mean")]
            std_val = r[(m, "std")]
            std_str = f"{std_val:.2f}" if pd.notna(std_val) else "0.00"
            entry[m] = f"{mean_val:.2f} ± {std_str}"
        summary_rows.append(entry)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = args.results_dir / "summary_mean_std.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n=== SUMMARY TABLE (MEAN ± STD) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved raw results to: {raw_csv}")
    print(f"Saved summary table to: {summary_csv}")


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Locate the project directory and the local SUMO-RL repository
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = PROJECT_ROOT / "sumo-rl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("original", "state", "reward"), default="original")
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO,
                        help="Path to cloned SUMO-RL repository")
    parser.add_argument("--route-file", type=Path, default=None,
                        help="Override route file, e.g. a future held-out traffic scenario")
    parser.add_argument("--net-file", type=Path, default=None,
                        help="Override network file, if needed")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--timesteps", type=int, default=300,
                        help="DQN action steps, not seconds of simulation")
    parser.add_argument("--episode-seconds", type=int, default=600,
                        help="Length of each traffic simulation episode")
    parser.add_argument("--delta-time", type=int, default=5)
    parser.add_argument("--yellow-time", type=int, default=2)
    parser.add_argument("--min-green", type=int, default=5)
    parser.add_argument("--max-green", type=int, default=50)
    parser.add_argument("--gui", action="store_true", help="Slow visual demonstration; omit for training")
    parser.add_argument("--inspect-only", action="store_true",
                        help="Validate observations and rewards via random actions without training")
    parser.add_argument("--inspect-steps", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


# Create and configure the SUMO traffic simulation environment
# Select the appropriate observation and reward functions
def make_environment(args, run_dir: Path):
    # SUMO_HOME must be defined before importing SUMO-RL.
    if not os.environ.get("SUMO_HOME"):
        raise RuntimeError("SUMO_HOME is unset. Install SUMO and configure SUMO_HOME first.")
    if not shutil.which("sumo"):
        raise RuntimeError("SUMO binary not found on PATH. Add $env:SUMO_HOME\\bin on Windows.")

    from sumo_rl import SumoEnvironment
    from sumo_rl.environment.observations import DefaultObservationFunction
    from traffic_dqn.sumo_components import PhaseAgeObservation, custom_queue_reward

    network_root = args.repo_dir / "sumo_rl" / "nets" / "2way-single-intersection"
    net_file = args.net_file or (network_root / "single-intersection.net.xml")
    route_file = args.route_file or (network_root / "single-intersection-vhvh.rou.xml")
    if not net_file.is_file() or not route_file.is_file():
        raise FileNotFoundError(
            f"Scenario files missing. Net: {net_file} | Routes: {route_file}. "
            "Clone SUMO-RL inside the project directory or pass --repo-dir."
        )

    # State experiment
    # Use custom observation to include traffic signal phase duration.
    # Otherwise, keep SUMO-RL's default observation
    if args.variant == "state":
        observation_class = PhaseAgeObservation
    else:
        observation_class = DefaultObservationFunction

    # Reward experiment:
    # Use custom queue-balancing reward function
    # Otherwise, use SUMO-RL's default waiting-time reward
    if args.variant == "reward":
        reward_fn = custom_queue_reward
    else:
        reward_fn = "diff-waiting-time"
    
    env = SumoEnvironment(
        net_file=str(net_file.resolve()),
        route_file=str(route_file.resolve()),
        out_csv_name=str(run_dir / "sumo_metrics"),
        use_gui=args.gui,
        single_agent=True,
        num_seconds=args.episode_seconds,
        delta_time=args.delta_time,
        yellow_time=args.yellow_time,
        min_green=args.min_green,
        max_green=args.max_green,
        sumo_seed=args.seed,
        observation_class=observation_class,
        reward_fn=reward_fn,
        sumo_warnings=False,
    )
    return env, net_file, route_file

# Check whether observations match the expected format
def validate_observation(obs, observation_space) -> None:
    if not observation_space.contains(obs):
        raise RuntimeError(f"Invalid observation (shape {obs.shape}) for {observation_space}")
    if not np.all(np.isfinite(obs)):
        raise RuntimeError("Observation contained NaN or infinity")

# Test the SUMO environment using random actions without training
# Validate observations and rewards to identify errors early
def inspect_environment(env, args) -> None:
    obs, _ = env.reset(seed=args.seed)
    validate_observation(obs, env.observation_space)
    print(f"Observation length: {len(obs)}; action space: {env.action_space}")
    n_steps = 0
    for _ in range(args.inspect_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        validate_observation(obs, env.observation_space)
        if not np.isfinite(float(reward)):
            raise RuntimeError(f"Invalid reward: {reward}")
        n_steps += 1
        if terminated or truncated:
            obs, _ = env.reset(seed=args.seed)
            validate_observation(obs, env.observation_space)
    print(f"PASS: {n_steps} steps; last reward {float(reward):+.5f}; ",
          f"arrived vehicles {info.get('system_total_arrived', 'n/a')}")


def main() -> None:
    # Reading experiment settings and reject invalid configurations.
    args = parse_args()
    if args.timesteps < 1 or args.episode_seconds < 1 or args.delta_time <= args.yellow_time:
        raise ValueError("Positive timesteps/episode-seconds required; delta-time > yellow-time")

    # Generating random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Creating a unique output directory for this experiment
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    job_id = f"{args.variant}_seed{args.seed}_{now}"
    run_dir = args.output_dir.resolve() / job_id
    run_dir.mkdir(parents=True, exist_ok=False)

    env = None
    try:
        # SUMO environment initialization and configuration
        env, net_file, route_file = make_environment(args, run_dir)
        
        # Record experiment settings and software versions
        import importlib.metadata as md
        meta = {
            "created_utc": now,
            "variant": args.variant,
            "seed": args.seed,
            "timesteps": args.timesteps,
            "episode_seconds": args.episode_seconds,
            "delta_time": args.delta_time,
            "yellow_time": args.yellow_time,
            "min_green": args.min_green,
            "max_green": args.max_green,
            "network_file": str(net_file.resolve()),
            "route_file": str(route_file.resolve()),
            "upstream_repo_commit": git_commit(args.repo_dir),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "sumo_version": subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0],
            "sumo_rl": md.version("sumo-rl"),
            "stable_baselines3": md.version("stable-baselines3"),
            "observation_dim": list(env.observation_space.shape),
            "action_count": int(env.action_space.n),
            "reward": "queue_balance_0.7_mean_0.3_max" if args.variant == "reward" else "diff-waiting-time",
            "observation": "default_plus_phase_age" if args.variant == "state" else "default",
            "learning_rate": 0.001,
            "learning_starts": 0,
            "train_freq": 1,
            "target_update_interval": 500,
            "exploration_initial_eps": 0.05,
            "exploration_final_eps": 0.01,
        }
        
        # Save the experiment configuration as a JSON file
        (run_dir / "run_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Variant: {args.variant} | run: {run_dir}")
        print(f"Observation: {env.observation_space} | actions: {env.action_space}")

        # Choose between environment inspection and DQN training
        if args.inspect_only:
            inspect_environment(env, args)
        else:
            from stable_baselines3 import DQN
            from stable_baselines3.common.logger import configure

            # Training a DQN agent on the SUMO-RL environment
            model = DQN(
                "MlpPolicy", env,
                learning_rate=0.001,
                learning_starts=0,
                train_freq=1,
                target_update_interval=500,
                exploration_initial_eps=0.05,
                exploration_final_eps=0.01,
                seed=args.seed,
                verbose=1,
            )
            
            # Setting up logging to record training information
            logs_dir = run_dir / "sb3_logs"
            logs_dir.mkdir()
            model.set_logger(configure(str(logs_dir), ["stdout", "csv"]))
            
            # Train the DQN and measure the training duration
            began = time.perf_counter()
            model.learn(total_timesteps=args.timesteps, log_interval=1)
            training_seconds = time.perf_counter() - began
            
            # Saving the training duration and update experiment metadata
            meta["training_wall_seconds"] = round(training_seconds, 3)
            (run_dir / "run_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            model.save(str(run_dir / "model"))
            print(f"Saved checkpoint: {run_dir / 'model.zip'}")

        # Saving results
        # SUMO-RL doesn't automatically flush the final, unfinished episode on close.
        if env.metrics:
            env.save_csv(str(run_dir / "sumo_metrics"), env.episode)
        print(f"Finished; output directory: {run_dir}")
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()

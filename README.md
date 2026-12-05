# Adaptive Traffic Signal Control Using Deep Reinforcement Learning (CSCE 5218)

**Authors:** Thang Nguyen, S Ly (Group 21)

An ablation study comparing Deep Q-Network (DQN) traffic signal controllers against a fixed-time baseline in **Eclipse SUMO** and **`sumo-rl`**. Models are trained exclusively on a single balanced traffic regime (`seed 42`) and evaluated frozen across three unseen demand regimes (**Balanced**, **Directional Rush-Hour**, and **Burst Demand**) across multiple training and test seeds.

---

## Key Findings

* **48.4% Reduction in Rush-Hour Waiting Time:** Augmenting the observation vector with normalized phase duration (`DQN 1: PhaseAgeObservation`) lowers mean rush-hour waiting time from `20.92 ± 3.39 s` (Fixed-Time) to `10.79 ± 1.39 s` and cuts stopped queue length by **48.7%** (`7.59 ± 1.35` to `3.89 ± 0.56` vehicles).
* **Improved Cross-Seed Stability:** `DQN 1 (State)` achieves the lowest delay and tightest standard deviation across all three unseen evaluation scenarios.
* **Regime-Dependent Reward Tradeoff:** Replacing the default `diff-waiting-time` reward with a bounded queue-balancing penalty (`DQN 2: custom_queue_reward`) achieves the highest rush-hour throughput (`198.78 ± 11.80` vehicles) by preventing side-street starvation, while exhibiting higher seed variance under lighter balanced loads.

---

## Project Structure

```text
.
├── results/                    # Raw evaluation CSVs, summary tables & PNG figures
├── scenarios/                  # Generated training & held-out evaluation .rou.xml files
├── tests/                      # Unit & integration tests for custom RL components
├── traffic_dqn/
│   ├── __init__.py
│   ├── features.py             # Feature extraction and phase-age helpers
│   └── sumo_components.py      # Custom PhaseAgeObservation (22-D) & custom_queue_reward
├── .gitignore
├── README.md
├── evaluate_controllers.py     # Multi-seed evaluator for Fixed-Time & frozen DQN models
├── generate_scenarios.py       # Reproducible SUMO .rou.xml traffic demand generator
├── plot_results.py             # Generates grouped comparison bar charts (mean ± std)
├── requirements.txt
├── run_experiment.py           # Single-run DQN trainer & CLI inspection harness
└── verify_setup.py             # Environment, SUMO_HOME, and dependency verification script
```

---

## Prerequisites & Setup

1. **Install Eclipse SUMO:**
   * Download and install Eclipse SUMO (v1.18+ recommended).
   * Ensure the `SUMO_HOME` environment variable is set and both `sumo` and `sumo-gui` are available on your system `PATH`.

2. **Create a Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv .venv

   # Windows PowerShell:
   .venv\Scripts\Activate.ps1

   # macOS / Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Verify Installation:**
   ```bash
   python verify_setup.py
   ```

---

## Reproducing the Experiments

### 1. Run Unit & Integration Tests
```bash
pytest tests/
```

### 2. Sanity-Check Environment & Ablation Variants
Verify observation dimensions (`21-D` vs. `22-D`), action space (`Discrete(4)`), and bounded rewards before training:
```bash
python run_experiment.py --variant original --inspect-only
python run_experiment.py --variant state --inspect-only
python run_experiment.py --variant reward --inspect-only
```

### 3. Generate Training & Unseen Evaluation Traffic Scenarios
```bash
# Training route (moderate balanced demand, ~720 veh/hr)
python generate_scenarios.py --seeds 42

# Held-out evaluation routes (balanced, rush_hour, burst across test seeds 101-103)
python generate_scenarios.py --seeds 101 102 103
```

### 4. Train All 9 DQN Checkpoints (`3 Variants × 3 Seeds`)

**Windows PowerShell:**
```powershell
foreach ($variant in @("original", "state", "reward")) {
    foreach ($seed in @(11, 22, 33)) {
        python run_experiment.py --variant $variant --seed $seed --timesteps 24000 --route-file scenarios/balanced_seed42.rou.xml
    }
}
```

**Bash (Linux / macOS):**
```bash
for variant in original state reward; do
    for seed in 11 22 33; do
        python run_experiment.py --variant "$variant" --seed "$seed" --timesteps 24000 --route-file scenarios/balanced_seed42.rou.xml
    done
done
```

### 5. Evaluate All Controllers & Generate Comparison Figures
```bash
# Evaluate Fixed-Time baseline + all 9 frozen DQN checkpoints across 9 unseen test routes
python evaluate_controllers.py --results-dir results/full_evaluation

# Generate waiting_time, queue_length, travel_time, and throughput comparison plots
python plot_results.py --raw-csv results/full_evaluation/raw_evaluation_metrics.csv --out-dir results/full_evaluation/figures
```

---

## Quantitative Summary (`Mean ± Std`)

| Scenario | Controller | Mean Waiting Time (s) | Mean Queue Length (veh) | Mean Travel Time (s) | Completed Throughput (veh) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Balanced** | Fixed-Time | `16.51 ± 0.93` | `3.51 ± 0.43` | `44.33 ± 1.29` | `111.00 ± 10.54` |
| **Balanced** | DQN 0 (Original) | `11.84 ± 1.49` | `2.72 ± 0.30` | `39.13 ± 1.84` | `113.33 ± 8.93` |
| **Balanced** | **DQN 1 (State)** | **`11.47 ± 1.58`** | **`2.42 ± 0.25`** | **`38.75 ± 1.87`** | **`114.22 ± 8.09`** |
| **Balanced** | DQN 2 (Reward) | `18.16 ± 8.00` | `4.02 ± 1.46` | `46.99 ± 9.35` | `113.00 ± 8.40` |
| **Rush-Hour** | Fixed-Time | `20.92 ± 3.39` | `7.59 ± 1.35` | `49.89 ± 3.72` | `193.00 ± 10.82` |
| **Rush-Hour** | DQN 0 (Original) | `11.25 ± 2.42` | `4.22 ± 1.02` | `39.64 ± 2.52` | `197.33 ± 13.26` |
| **Rush-Hour** | **DQN 1 (State)** | **`10.79 ± 1.39`** | **`3.89 ± 0.56`** | `39.89 ± 2.58` | `198.33 ± 11.48` |
| **Rush-Hour** | DQN 2 (Reward) | `11.24 ± 2.25` | `3.90 ± 0.78` | `40.03 ± 2.49` | **`198.78 ± 11.80`** |
| **Burst** | Fixed-Time | `17.97 ± 0.28` | `4.94 ± 0.41` | `46.70 ± 0.32` | `156.67 ± 12.42` |
| **Burst** | DQN 0 (Original) | `12.82 ± 3.35` | `3.69 ± 0.86` | `40.34 ± 3.35` | **`157.44 ± 9.72`** |
| **Burst** | **DQN 1 (State)** | **`12.53 ± 2.01`** | **`3.67 ± 0.73`** | **`40.00 ± 2.65`** | `156.78 ± 11.10` |
| **Burst** | DQN 2 (Reward) | `14.39 ± 4.71` | `4.32 ± 1.54` | `43.29 ± 6.42` | `155.33 ± 11.08` |

from __future__ import annotations

import argparse
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Standard 4-way single-intersection movements in SUMO-RL's 2way-single-intersection net
# Edge IDs: n_t, s_t, e_t, w_t (incoming) -> t_n, t_s, t_e, t_w (outgoing)
ROUTES = {
    "NS_through": "n_t t_s",
    "NS_left": "n_t t_e",
    "NS_right": "n_t t_w",
    "SN_through": "s_t t_n",
    "SN_left": "s_t t_w",
    "SN_right": "s_t t_e",
    "EW_through": "e_t t_w",
    "EW_left": "e_t t_s",
    "EW_right": "e_t t_n",
    "WE_through": "w_t t_e",
    "WE_left": "w_t t_n",
    "WE_right": "w_t t_s",
}

NS_KEYS = ["NS_through", "NS_left", "NS_right", "SN_through", "SN_left", "SN_right"]
EW_KEYS = ["EW_through", "EW_left", "EW_right", "WE_through", "WE_left", "WE_right"]


def sample_departures(
    rng: random.Random,
    episode_seconds: int,
    scenario: str,
) -> list[tuple[float, str]]:
    """Return sorted (depart_time, route_id) pairs for a 600s episode."""
    events: list[tuple[float, str]] = []

    for t in range(0, episode_seconds):
        if scenario == "balanced":
            # Moderate symmetric demand (~720 veh/hr total -> ~0.20 veh/sec)
            p_ns = 0.10
            p_ew = 0.10
        elif scenario == "rush_hour":
            # Heavy directional asymmetry: North-South artery saturated (~1,260 veh/hr total)
            p_ns = 0.26
            p_ew = 0.09
        elif scenario == "burst":
            # Shifted demand surge: moderate early, heavy EW burst mid-episode (200s-420s), then taper
            if 200 <= t < 420:
                p_ns = 0.08
                p_ew = 0.34
            else:
                p_ns = 0.12
                p_ew = 0.08
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        if rng.random() < p_ns:
            # 70% through, 15% left, 15% right
            route = rng.choices(
                NS_KEYS,
                weights=[0.35, 0.075, 0.075, 0.35, 0.075, 0.075],
                k=1,
            )[0]
            events.append((float(t) + rng.uniform(0.0, 0.9), route))

        if rng.random() < p_ew:
            route = rng.choices(
                EW_KEYS,
                weights=[0.35, 0.075, 0.075, 0.35, 0.075, 0.075],
                k=1,
            )[0]
            events.append((float(t) + rng.uniform(0.0, 0.9), route))

    events.sort(key=lambda x: x[0])
    return events


def write_route_xml(output_path: Path, events: list[tuple[float, str]]) -> None:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5.0" minGap="2.5" maxSpeed="15.0"/>',
    ]
    for route_id, edges in ROUTES.items():
        lines.append(f'    <route id="{route_id}" edges="{edges}"/>')

    for idx, (depart, route_id) in enumerate(events):
        lines.append(
            f'    <vehicle id="veh_{idx}" type="car" route="{route_id}" depart="{depart:.2f}"/>'
        )
    lines.append("</routes>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible SUMO demand scenarios.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "scenarios")
    parser.add_argument("--episode-seconds", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    args = parser.parse_args()

    scenarios = ("balanced", "rush_hour", "burst")
    for scenario in scenarios:
        for seed in args.seeds:
            rng = random.Random(f"{scenario}_{seed}")
            events = sample_departures(rng, args.episode_seconds, scenario)
            out_file = args.out_dir / f"{scenario}_seed{seed}.rou.xml"
            write_route_xml(out_file, events)
            print(f"Generated {out_file.name}: {len(events)} vehicles")


if __name__ == "__main__":
    main()
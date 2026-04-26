"""
Synthetic Traffic Data Generator
================================
Generates realistic intersection traffic data for training the
traffic-light timing optimizer model.

Each record represents a snapshot of a single lane at a 4-way
intersection, with the "optimized_time" target representing the
ideal green-light duration (in seconds) computed from a
rule-based formula.

Usage
-----
    python src/generate_data.py              # default: 20,000 rows
    python src/generate_data.py --rows 50000 # custom size
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def compute_optimized_time(
    n_cars: int,
    n_heavy: int,
    lane: int,
    *,
    min_green: int = 0,
    max_green: int = 30,
    rng: np.random.Generator | None = None,
) -> int:
    """Rule-based formula that approximates a traffic-engineer's decision.

    The base duration grows with vehicle count, heavy vehicles add extra
    weight (≈ 1.5× a car), and a small lane-dependent offset plus noise
    make the data realistic without being perfectly deterministic.
    """
    if rng is None:
        rng = np.random.default_rng()

    base = n_cars + 1.5 * n_heavy
    lane_offset = {1: 2, 2: -1, 3: 0, 4: -3}.get(lane, 0)
    noise = rng.integers(-3, 4)  # ±3 seconds of randomness

    raw = int(round(base + lane_offset + noise))
    return int(np.clip(raw, min_green, max_green))


def generate_dataset(
    n_rows: int = 20_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a DataFrame of synthetic traffic observations."""
    rng = np.random.default_rng(seed)

    cars = rng.integers(0, 26, size=n_rows)            # 0-25 cars
    heavy = rng.integers(0, 6, size=n_rows)             # 0-5 heavy vehicles
    lanes = rng.integers(1, 5, size=n_rows)             # lanes 1-4

    optimized = np.array([
        compute_optimized_time(c, h, l, rng=rng)
        for c, h, l in zip(cars, heavy, lanes)
    ])

    return pd.DataFrame({
        "no_of_cars": cars,
        "no_of_heavy_vehicles": heavy,
        "optimized_time": optimized,
        "lane": lanes,
    })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic traffic intersection data."
    )
    parser.add_argument(
        "--rows", type=int, default=20_000,
        help="Number of data rows to generate (default: 20,000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--output", type=str, default="data/syn_data.csv",
        help="Output CSV path (default: data/syn_data.csv)",
    )
    args = parser.parse_args()

    df = generate_dataset(n_rows=args.rows, seed=args.seed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"✅  Generated {len(df):,} rows → {out_path}")
    print(df.describe().round(2))


if __name__ == "__main__":
    main()

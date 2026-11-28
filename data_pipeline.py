"""Generate reproducible demo records and prepare project-level holdouts."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
TRADES = {
    "Drywall": ("Gypsum board", "m²", 2.16, 0.49),
    "Floor tiling": ("Floor tiles", "m²", 1.09, 0.69),
    "Firestopping": ("Firestop sealant", "L", 0.42, 0.31),
}
SECTORS = ("Commercial", "Residential", "Healthcare")
ACCESS = ("Clear", "Restricted", "Occupied")
CATEGORICAL = ["sector", "access"]
NUMERIC = ["scope", "complexity", "repetition"]
FEATURES = CATEGORICAL + NUMERIC


def generate(seed=42):
    rng = np.random.default_rng(seed)
    projects = []
    packages = []
    for index, date in enumerate(pd.date_range("2021-01-01", periods=180, freq="10D")):
        project_id = f"P{index + 1:03d}"
        sector = rng.choice(SECTORS)
        projects.append((project_id, date, sector))
        productivity = rng.normal(1, 0.08)
        for trade, (_, _, material_rate, labour_rate) in TRADES.items():
            for _ in range(3):
                scope = int(rng.integers(40, 851))
                complexity = int(rng.integers(1, 6))
                repetition = int(rng.integers(1, 13))
                access = rng.choice(ACCESS)
                constrained = ACCESS.index(access)
                labour = scope * labour_rate * productivity * (
                    0.73 + 0.10 * complexity + 0.14 * constrained
                    + 0.10 * (sector == "Healthcare")
                    + 0.16 * (complexity >= 4 and constrained > 0)
                    + 0.27 / np.sqrt(repetition)
                ) * rng.lognormal(0, 0.10)
                material = scope * material_rate * (
                    0.94 + 0.025 * complexity + 0.028 * constrained
                    + 0.05 * (complexity >= 4 and repetition <= 3)
                ) * rng.lognormal(0, 0.045)
                packages.append((
                    f"W{len(packages) + 1:04d}", project_id, trade, scope,
                    complexity, repetition, access, round(labour, 2), round(material, 2),
                ))
    return (
        pd.DataFrame(projects, columns=["project_id", "completed_on", "sector"]),
        pd.DataFrame(packages, columns=[
            "package_id", "project_id", "trade", "scope", "complexity",
            "repetition", "access", "labour_hours", "material_qty",
        ]),
    )


def load_history(directory=DATA):
    projects = pd.read_csv(directory / "projects.csv", parse_dates=["completed_on"])
    packages = pd.read_csv(directory / "work_packages.csv")
    history = packages.merge(projects, on="project_id", validate="many_to_one", how="left")
    if history["completed_on"].isna().any() or history["package_id"].duplicated().any():
        raise ValueError("History contains missing project dates or duplicate package IDs.")
    return projects, packages, history


def split_history(history):
    dates = sorted(history["completed_on"].unique())
    calibration_start = dates[int(0.6 * len(dates))]
    test_start = dates[int(0.8 * len(dates))]
    date = history["completed_on"]
    return (
        history.loc[date < calibration_start],
        history.loc[(date >= calibration_start) & (date < test_start)],
        history.loc[date >= test_start],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    project_table, package_table = generate()
    project_table.to_csv(args.output / "projects.csv", index=False)
    package_table.to_csv(args.output / "work_packages.csv", index=False)

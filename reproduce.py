"""Rebuild v2 and v3 locally and check the submission contract."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd


def main():
    root = Path(__file__).resolve().parent
    data = root / "alien-physics-data"
    for name in ("train", "test", "simulations", "sample_submission"):
        if not (data / f"{name}.csv").is_file():
            raise SystemExit(f"Missing {data / name}.csv. See README.md.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    for script in ("correct.py", "trajectory_v3.py"):
        subprocess.run([sys.executable, script, "--submit"], cwd=root, env=env, check=True)

    sample = pd.read_csv(data / "sample_submission.csv")
    path = root / "submission_v3.csv"
    result = pd.read_csv(path)
    if not (result.columns.equals(sample.columns) and result.id.equals(sample.id)
            and result.id.is_unique and len(result) == 56484
            and result.value.between(0, 10).all()):
        raise ValueError("Invalid submission format or coordinates")
    print(f"Validated {len(result)} predictions. SHA256: {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()

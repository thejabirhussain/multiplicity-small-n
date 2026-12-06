"""Merge E3 shards into the single file of record, and write its meta.

Shards are byte-equivalent to an unsharded run (SHARD-VERIFICATION.txt), so
this only concatenates, sorts into a canonical order, and checks that the panel
is complete. It refuses to write a short panel silently -- a missing shard must
be a visible error, the same discipline the pinned manifest installed.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import pandas as pd

from e3 import (RHO_GRID, SIGMA_GRID, SEED_E3, CALIBRATION_TOLERANCE,
                MIN_VAL_ACC, RESULTS)
from experiment import FIXED_VAL_SIZE, _environment

KEY = ["dataset", "pool", "mechanism", "arm", "amount", "n_train",
       "test_split", "train_draw", "rule"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["mixed", "single"])
    ap.add_argument("--n-shards", type=int, required=True)
    a = ap.parse_args()

    paths = sorted(glob.glob(str(RESULTS / "shards" /
                                 f"e3_{a.pool}_*of{a.n_shards}.csv")))
    if len(paths) != a.n_shards:
        raise SystemExit(f"expected {a.n_shards} shards, found {len(paths)}: "
                         f"{[Path(p).name for p in paths]}")

    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    frame = frame.sort_values(KEY).reset_index(drop=True)

    from panel import load_pinned
    expected = {d.name for d in load_pinned()[0]}
    got = set(frame.dataset.unique())
    missing = sorted(expected - got)
    if missing:
        raise SystemExit(f"panel incomplete, {len(missing)} datasets absent: {missing}")

    out = RESULTS / f"e3_{a.pool}.csv"
    frame.to_csv(out, index=False)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (RESULTS / f"meta_e3_{a.pool}.json").write_text(json.dumps(dict(
        seed=SEED_E3, rho_grid=list(RHO_GRID), sigma_grid=list(SIGMA_GRID),
        calibration_tolerance=CALIBRATION_TOLERANCE, min_val_acc=MIN_VAL_ACC,
        fixed_val_size=FIXED_VAL_SIZE, pool=a.pool, n_rows=len(frame),
        n_datasets=len(got), smoke=False, sharded=a.n_shards,
        sha256=digest, environment=_environment()), indent=2))
    print(f"wrote {out}  ({len(frame)} rows, {len(got)} datasets)")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()

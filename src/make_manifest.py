"""Write results/panel_manifest.csv: the pinned definition of the dataset panel.

Run once. After this, load_panel reads the manifest and fails loudly if any
dataset is missing, instead of silently substituting the next candidate.

Why this exists: divorce_prediction (OpenML data_id 46875) now returns HTTP 404.
It was in the November panel. Because panel.py took "the first 32 that fetch
successfully", its disappearance silently pulled fri_c1_250_5 into the panel, and
because seeds came from one shared stream, that shifted every later draw and
changed 43,680 of 74,384 matched cells. See REPRODUCIBILITY-DEFECT.md.

The manifest records, per dataset: OpenML data_id, the cleaned shape, the class
counts, and a SHA-256 over the cleaned feature matrix and labels. A dataset that
loads but whose checksum has changed is a silent upstream edit, and is reported.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import load_panel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def checksum(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def main() -> None:
    cand = pd.read_csv(ROOT / "results" / "candidate_datasets.csv")
    ids = dict(zip(cand.name.astype(str), cand.data_id.astype(int)))

    datasets, log = load_panel()
    rows = []
    for ds in datasets:
        classes, counts = np.unique(ds.y, return_counts=True)
        rows.append({
            "name": ds.name,
            "data_id": ids.get(ds.name, -1),
            "n_rows": int(ds.X.shape[0]),
            "n_features": int(ds.X.shape[1]),
            "n_minority": int(counts.min()),
            "sha256": checksum(ds.X, ds.y),
        })

    man = pd.DataFrame(rows).sort_values("name").reset_index(drop=True)
    out = ROOT / "results" / "panel_manifest.csv"
    man.to_csv(out, index=False)
    print(f"wrote {out}  ({len(man)} datasets)")
    missing = man[man.data_id < 0]
    if len(missing):
        print("\nWARNING: no data_id found for:")
        print(missing[["name"]].to_string(index=False))
    print()
    print(man.to_string(index=False))


if __name__ == "__main__":
    main()

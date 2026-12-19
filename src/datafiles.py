"""Locate the raw E3 result files.

The uncompressed files are 37 MB each, so the repository ships the gzipped
copies. pandas reads either form transparently from the extension, so the
only thing that has to be resolved here is which of the two is on disk: the
plain .csv if the experiment has just been rerun locally, otherwise the
.csv.gz that was cloned.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def e3(name: str) -> Path:
    """Return results/<name>.csv if it exists, else results/<name>.csv.gz."""
    plain = ROOT / "results" / f"{name}.csv"
    if plain.exists():
        return plain
    gz = ROOT / "results" / f"{name}.csv.gz"
    if gz.exists():
        return gz
    raise FileNotFoundError(
        f"neither {plain} nor {gz} exists; rerun the experiment to regenerate"
    )

"""Facts about the raw Criteo Uplift file that the stored results do not hold.

The A/B stream of the paper comes from the Criteo Uplift Prediction Dataset, version 2.1. The stored
results hold the conversion rates of the subsample's treatment and control arms as a whole. They fix
the stream's total conversions only through the stored log e-process. This script reads the public
file and writes what else the paper reports about it: the number of rows in the file, the visit rate
along the subsample, and the conversion rate of the stream over the windows reported in the paper.

The subsample is every 40th row of the file, from the 40th row, stopping at 300,000 rows, so it ends
at row 12,000,000 of the file. The stream is its first 200,000 treatment-arm rows, in file order.

The script also recomputes the plug-in log e-process along the stream. Its final value depends on the
stream only through the counts of events and conversions, so comparing it with the stored run, as
notebook 5 does, checks those counts. The stored run does not hold the first crossings. The script
also writes the first crossings of the e-process tilted toward the power utility with gamma = 0.25,
built as in ``triple_identification_ab_stream.py``, whose stored run records only whether each one
crosses.

The file (311 MB) goes to a temporary folder, its SHA-256 is checked, and it is deleted on exit. The
script needs numpy and takes about a minute.

Run from this folder's parent: ``python reproduce/criteo_stream_facts.py``. It writes
``results/criteo_stream_facts.json``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from eprocess_common import ville_first_crossing
from triple_identification_ab_stream import RunConfig, gro_logE_increments, role_gaps_for_gamma

URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
STRIDE = 40
SUBSAMPLE_ROWS = 300_000
STREAM_EVENTS = 200_000
VISIT_BLOCK_ROWS = 30_000
NULL_MULTIPLES = (0.6, 0.8, 1.0, 1.25, 1.6)
ALPHA = 0.05
TILT_GAMMA = 0.25  # the power utility whose e-process crossings the paper reports


def download(dest: Path) -> int:
    """Fetch the file to ``dest``, check its SHA-256 and return its size in bytes."""
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(URL, timeout=300) as response, dest.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if digest.hexdigest() != SHA256:
        raise SystemExit(f"{URL}: SHA-256 {digest.hexdigest()}, expected {SHA256}")
    return size


def read_columns(path: Path) -> dict[str, np.ndarray]:
    """The treatment, conversion and visit columns of the gzipped CSV, as arrays of 0 and 1."""
    columns = {name: bytearray() for name in ("treatment", "conversion", "visit")}
    with gzip.open(path, "rt", newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        where = {name: header.index(name) for name in columns}
        for row in rows:
            for name, j in where.items():
                columns[name].append(row[j] == "1")
    return {name: np.frombuffer(data, dtype=np.uint8) for name, data in columns.items()}


def subsample_rows(n_rows: int) -> np.ndarray:
    """Zero-based indices of every ``STRIDE``-th row, up to ``SUBSAMPLE_ROWS`` rows."""
    return np.arange(STRIDE - 1, n_rows, STRIDE)[:SUBSAMPLE_ROWS]


def block_rates(x: np.ndarray, block_rows: int) -> list[float]:
    """The mean of ``x`` over consecutive blocks of ``block_rows`` entries."""
    return [float(x[i : i + block_rows].mean()) for i in range(0, x.size, block_rows)]


def plugin_log_e(x: np.ndarray, p0: float) -> np.ndarray:
    """Running log e-process against ``Ber(p0)``: each step bets the add-one rate of the past."""
    x = x.astype(np.float64)
    past = np.concatenate(([0.0], np.cumsum(x[:-1])))
    rate = (past + 1.0) / (np.arange(x.size) + 2.0)
    return np.cumsum(x * np.log(rate / p0) + (1.0 - x) * np.log((1.0 - rate) / (1.0 - p0)))


def first_crossing(log_e: np.ndarray, alpha: float) -> int | None:
    """The first step, counted from one, at which ``log_e`` reaches ``log(1/alpha)``."""
    hit = log_e >= math.log(1.0 / alpha)
    return int(np.argmax(hit)) + 1 if hit.any() else None


def tilted_first_crossing(x: np.ndarray, p0: float, gamma: float) -> int | None:
    """The first crossing, counted from one, of the e-process that ``triple_identification_ab_stream.py``
    builds for the power utility with exponent ``gamma``, against ``Ber(p0)``."""
    x = x.astype(np.float64)
    laplace = RunConfig().laplace
    tilted = role_gaps_for_gamma(gro_logE_increments(x, p0, laplace), x, p0, gamma, laplace)
    step = ville_first_crossing(np.cumsum(tilted["logE_U_inc"]), ALPHA)
    return step if step <= x.size else None


def stream_window(x: np.ndarray) -> dict:
    """The conversions in ``x`` and their rate."""
    return {"events": int(x.size), "conversions": int(x.sum()), "rate": float(x.mean())}


def facts(columns: dict[str, np.ndarray]) -> dict:
    """Everything the JSON file holds except the source, from the three columns."""
    treatment, conversion, visit = columns["treatment"], columns["conversion"], columns["visit"]
    rows = subsample_rows(treatment.size)
    arm, converted, visited = treatment[rows], conversion[rows], visit[rows]
    in_arm = converted[arm == 1]
    in_control = converted[arm == 0]
    stream = in_arm[:STREAM_EVENTS]
    control_rate = float(in_control.mean())
    log_e = {m: plugin_log_e(stream, m * control_rate) for m in NULL_MULTIPLES}
    crossings = {f"{m:g}": first_crossing(path, ALPHA) for m, path in log_e.items()}
    assert tuple(RunConfig().p0_grid_rel) == NULL_MULTIPLES
    tilted = {f"{m:g}": tilted_first_crossing(stream, m * control_rate, TILT_GAMMA) for m in NULL_MULTIPLES}
    last_step = max(step for step in crossings.values() if step is not None)
    return {
        "file": {
            "rows": int(treatment.size),
            "treatment_share": float(treatment.mean()),
            "visit_rate": float(visit.mean()),
            "conversion_rate": float(conversion.mean()),
        },
        "subsample": {
            "stride": STRIDE,
            "rows": int(rows.size),
            "last_row_of_file": int(rows[-1]) + 1,
            "treatment_rows": int(in_arm.size),
            "control_rows": int(in_control.size),
            "treatment_conversions": int(in_arm.sum()),
            "control_conversions": int(in_control.sum()),
            "treatment_runs": int(1 + np.count_nonzero(arm[1:] != arm[:-1])),
            "visit_block_rows": VISIT_BLOCK_ROWS,
            "visit_rate_by_block": block_rates(visited, VISIT_BLOCK_ROWS),
        },
        "stream": {
            **stream_window(stream),
            "first_100000": stream_window(stream[:100_000]),
            "last_50000": stream_window(stream[-50_000:]),
            "to_last_first_crossing": stream_window(stream[:last_step]),
            "null_multiples_of_control_rate": list(NULL_MULTIPLES),
            "alpha": ALPHA,
            "first_crossing_by_null_multiple": crossings,
            "final_log_e_at_control_rate": float(log_e[1.0][-1]),
            f"first_crossing_by_null_multiple_gamma_{TILT_GAMMA:g}": tilted,
        },
    }


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=here / "results" / "criteo_stream_facts.json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "criteo-research-uplift-v2.1.csv.gz"
        size = download(path)
        columns = read_columns(path)
    out = {
        "source": {
            "dataset": "Criteo Uplift Prediction Dataset, version 2.1",
            "url": URL,
            "bytes": size,
            "sha256": SHA256,
        },
        **facts(columns),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

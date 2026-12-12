"""Fetch the public data that the scripts in ``reproduce/`` read, and check each file.

Run from this folder's parent:

    python data/fetch_data.py all         # every source that can be downloaded
    python data/fetch_data.py rdatasets   # colon_rct.csv and diabetic_rct.csv
    python data/fetch_data.py criteo      # criteo_uplift_subset.csv (reads a 311 MB file)
    python data/fetch_data.py m4          # M4_Hourly-train.csv
    python data/fetch_data.py openml      # the two OpenML datasets, into data/openml/
    python data/fetch_data.py histdata    # checks the HistData.com files you downloaded
    python data/fetch_data.py check       # checks the CSV files already in data/ (not the OpenML cache)

Each file is checked against the SHA-256 of the file the stored results were computed from. A
file that differs is reported, and the command exits 1; a script run on it may not reproduce the
stored results. The notebooks need none of these files: they read only ``results/``.

Sources:

- ``colon_rct.csv`` and ``diabetic_rct.csv``: the ``colon`` and ``diabetic`` datasets of the R
  package ``survival`` (the colon adjuvant-chemotherapy trial, Moertel et al., 1990; the Diabetic
  Retinopathy Study, Huster, Brookmeyer and Self, 1989), as served by Rdatasets.
- ``criteo_uplift_subset.csv``: the treatment, conversion and visit columns of every 40th row of
  the Criteo Uplift Prediction Dataset, version 2.1 (Diemert, Betlei, Renaudin and Amini, 2018),
  from the 40th row on, stopping at 300,000 rows, so it ends at row 12,000,000 of the file.
- ``M4_Hourly-train.csv``: the hourly training series of the M4 Forecasting Competition
  (Makridakis, Spiliotis and Assimakopoulos, 2020).
- The OpenML datasets ``balance-scale`` and ``diabetes`` (version 1), which scikit-learn caches
  in ``data/openml/``. The Wine and Iris datasets ship with scikit-learn.
- ``DAT_ASCII_EURUSD_M1_2023.csv``, ``DAT_ASCII_GBPUSD_M1_2023.csv``,
  ``DAT_ASCII_USDJPY_M1_2023.csv`` and ``DAT_ASCII_AUDUSD_M1_2023.csv``: the 2023 one-minute bars
  (Generic ASCII, M1) of four currency pairs from HistData.com. The site serves them through a
  download form, so they cannot be fetched by a script. Download each pair's 2023 file from
  https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/eurusd/2023
  (and the same page for gbpusd, usdjpy and audusd), and put the zip files or the CSV files they
  hold in ``data/``. ``histdata`` extracts the CSV files from the zip files and checks them.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent

RDATASETS = {
    "colon_rct.csv": (
        "https://vincentarelbundock.github.io/Rdatasets/csv/survival/colon.csv",
        "6f3472a64f696e3195daa198f054180c3e4c66408f7fb8c548c6f4c7b8f898ee",
    ),
    "diabetic_rct.csv": (
        "https://vincentarelbundock.github.io/Rdatasets/csv/survival/diabetic.csv",
        "0522ae143921ff8c9bdbbe8e32385c9106c26002439fd138184433853d17b5a8",
    ),
}
M4 = {
    "M4_Hourly-train.csv": (
        "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Train/Hourly-train.csv",
        "ea59b7783573c49077a835ab6465c7d66f1474783360f310988a9a737fbca62f",
    ),
}
CRITEO_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
CRITEO_SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
CRITEO_SUBSET = {
    "criteo_uplift_subset.csv": "5f9ec86b16830062d3c82d4ba5cb9367c1820be05cd7770a7ca5b8163a7e5682",
}
CRITEO_STRIDE = 40
CRITEO_ROWS = 300_000
HISTDATA = {
    "DAT_ASCII_EURUSD_M1_2023.csv": "7f4bb88af747a61dce9ba21dd99f4585f3163e66a06d3f0df4c2343ecb1e9687",
    "DAT_ASCII_GBPUSD_M1_2023.csv": "4ad2c48357848ccc7e53402b9e00e693a7593dac311fa30dfc1db253b03e0e3f",
    "DAT_ASCII_USDJPY_M1_2023.csv": "324aaaa614fb66198b9789725a7ff0177e98fbe4d5d4847c4d53df0f57a17ed9",
    "DAT_ASCII_AUDUSD_M1_2023.csv": "9975b8df66399a4f247ff71aaf0924634700ff703ddaa51918a9386f977bdac0",
}
# OpenML: name -> (version, SHA-256 of the target labels joined by newlines). The scripts read
# only the target column.
OPENML = {
    "balance-scale": (1, "3b6759b01b84ce5b3470db3c17458cc2b2e54fe51d7daca8f2274c4f39a659c7"),
    "diabetes": (1, "4dc5a2259526cd11dde0ec7308b7c2f430574be817132ccaf98aa5390a9e6eb6"),
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def check(path: Path, expected: str) -> bool:
    got = sha256_of(path)
    ok = got == expected
    print(f"  {path.name}: {'ok' if ok else f'SHA-256 {got}, expected {expected}'}")
    return ok


def download(url: str, dest: Path) -> None:
    print(f"  fetching {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "fetch_data.py"})
    with urllib.request.urlopen(request, timeout=300) as response, dest.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)


def fetch_files(table: dict[str, tuple[str, str]]) -> bool:
    ok = True
    for name, (url, expected) in table.items():
        dest = DATA / name
        download(url, dest)
        ok &= check(dest, expected)
    return ok


def fetch_criteo() -> bool:
    (name, expected), = CRITEO_SUBSET.items()
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder) / "criteo-research-uplift-v2.1.csv.gz"
        download(CRITEO_URL, raw)
        if not check(raw, CRITEO_SHA256):
            return False
        dest = DATA / name
        kept = 0
        with gzip.open(raw, "rt", newline="") as f, dest.open("w", newline="") as out:
            rows = csv.reader(f)
            header = next(rows)
            cols = [header.index(c) for c in ("treatment", "conversion", "visit")]
            writer = csv.writer(out)
            writer.writerow(["treatment", "conversion", "visit"])
            for i, row in enumerate(rows, start=1):
                if i % CRITEO_STRIDE == 0:
                    writer.writerow([row[j] for j in cols])
                    kept += 1
                    if kept == CRITEO_ROWS:
                        break
    print(f"  wrote {kept} rows to {name}")
    return check(dest, expected)


def openml_targets_sha256(name: str, version: int) -> str:
    from sklearn.datasets import fetch_openml

    d = fetch_openml(name=name, version=version, as_frame=False, parser="liac-arff",
                     data_home=str(DATA / "openml"))
    labels = "\n".join(str(v) for v in d.target)
    return hashlib.sha256(labels.encode()).hexdigest()


def fetch_openml_sets() -> bool:
    ok = True
    for name, (version, expected) in OPENML.items():
        got = openml_targets_sha256(name, version)
        good = got == expected
        print(f"  OpenML {name} (version {version}) targets: "
              f"{'ok' if good else f'SHA-256 {got}, expected {expected}'}")
        ok &= good
    return ok


def check_histdata() -> bool:
    for zpath in sorted(DATA.glob("*.zip")):
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                if Path(member).name in HISTDATA and not (DATA / Path(member).name).exists():
                    (DATA / Path(member).name).write_bytes(z.read(member))
                    print(f"  extracted {Path(member).name} from {zpath.name}")
    ok = True
    for name, expected in HISTDATA.items():
        path = DATA / name
        if not path.exists():
            print(f"  {name}: missing; download it from HistData.com (see this script's docstring)")
            ok = False
        else:
            ok &= check(path, expected)
    return ok


def check_present() -> bool:
    table = {name: sha for name, (_, sha) in {**RDATASETS, **M4}.items()}
    table |= CRITEO_SUBSET | HISTDATA
    ok = True
    for name, expected in table.items():
        if (DATA / name).exists():
            ok &= check(DATA / name, expected)
        else:
            print(f"  {name}: not present")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["all", "rdatasets", "criteo", "m4", "openml", "histdata", "check"])
    what = ap.parse_args().what
    ok = True
    if what in ("all", "rdatasets"):
        ok &= fetch_files(RDATASETS)
    if what in ("all", "m4"):
        ok &= fetch_files(M4)
    if what in ("all", "criteo"):
        ok &= fetch_criteo()
    if what in ("all", "openml"):
        ok &= fetch_openml_sets()
    if what == "histdata":
        ok &= check_histdata()
    if what == "check":
        ok &= check_present()
    if what == "all":
        print("HistData.com files are downloaded by hand: python data/fetch_data.py histdata")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

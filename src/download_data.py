"""Download and verify the UCI Diabetes 130-US hospitals dataset.

Usage:  python src/download_data.py [--force]
The raw CSV files are NOT committed to the repository; this script downloads
the UCI archive into data/raw/, verifies the SHA-256 of diabetic_data.csv, and
can be re-run offline afterwards (files are kept locally).
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_CSV, RAW_SHA256, DATA_RAW  # noqa: E402

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(force: bool = False) -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    if RAW_CSV.exists() and not force:
        digest = sha256(RAW_CSV)
        print(f"[skip] {RAW_CSV} exists, sha256={digest}")
        assert digest.lower() == RAW_SHA256, "checksum mismatch!"
        return
    print(f"[download] {URL}")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in ("diabetic_data.csv", "IDs_mapping.csv"):
            member = [m for m in zf.namelist() if m.endswith(name)][0]
            (DATA_RAW / name).write_bytes(zf.read(member))
    digest = sha256(RAW_CSV)
    print(f"[done] sha256={digest}")
    assert digest.lower() == RAW_SHA256, "checksum mismatch!"


if __name__ == "__main__":
    main(force="--force" in sys.argv)
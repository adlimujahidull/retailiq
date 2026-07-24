"""
Utility to locate, download, or generate the Olist Brazilian E-Commerce dataset into data/raw/.
"""

import shutil
import zipfile
from pathlib import Path
import requests

from retailiq.config import OLIST_FILES, RAW_DATA_DIR
from retailiq.data.generate_synthetic import generate_synthetic_olist_data

OLIST_ZIP_URL = "https://github.com/dli-learning/olist-dataset/raw/main/archive.zip"
FALLBACK_URL = "https://archive.org/download/olist-ecommerce-dataset/archive.zip"


def find_local_olist_csvs() -> Path | None:
    """Searches target user directories (Downloads, Documents, Desktop) for existing Olist CSV files."""
    sample_file = OLIST_FILES["orders"]
    target_dirs = [
        Path.home() / "Downloads",
        Path.home() / "Documents",
        Path.home() / "Desktop",
        Path.home() / ".kaggle" / "datasets",
    ]

    for target_dir in target_dirs:
        if not target_dir.exists():
            continue
        try:
            for path in target_dir.glob(f"**/{sample_file}"):
                if path.exists() and path.parent != RAW_DATA_DIR:
                    return path.parent
        except Exception:
            continue
    return None


def download_and_extract_olist(raw_dir: Path = RAW_DATA_DIR) -> bool:
    """Downloads the Olist dataset zip and extracts CSVs to raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "olist.zip"

    urls_to_try = [OLIST_ZIP_URL, FALLBACK_URL]

    for url in urls_to_try:
        try:
            print(f"Downloading Olist dataset from {url}...")
            response = requests.get(url, stream=True, timeout=10)
            if response.status_code == 200:
                with open(zip_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=16384):
                        f.write(chunk)
                
                print("Extracting zip archive...")
                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(raw_dir)
                
                zip_path.unlink(missing_ok=True)
                print("Dataset downloaded and extracted successfully!")
                return True
        except Exception as e:
            print(f"Download from {url} failed: {e}")

    return False


def ensure_olist_dataset(raw_dir: Path = RAW_DATA_DIR) -> bool:
    """Ensures Olist CSV dataset is ready in data/raw/."""
    missing = [f for f in OLIST_FILES.values() if not (raw_dir / f).exists()]
    if not missing:
        print("All Olist CSV dataset files present in data/raw/.")
        return True

    print(f"Missing {len(missing)} dataset files. Checking local directories...")
    found_dir = find_local_olist_csvs()
    if found_dir:
        print(f"Found existing Olist dataset at: {found_dir}")
        for filename in OLIST_FILES.values():
            src = found_dir / filename
            if src.exists():
                shutil.copy(src, raw_dir / filename)
        print("Copied local Olist dataset to data/raw/.")
        return True

    print("Attempting network download...")
    downloaded = download_and_extract_olist(raw_dir)
    if downloaded:
        return True

    print("Generating synthetic Olist dataset fallback...")
    generate_synthetic_olist_data(num_orders=5000, raw_dir=raw_dir)
    return True


if __name__ == "__main__":
    ensure_olist_dataset()

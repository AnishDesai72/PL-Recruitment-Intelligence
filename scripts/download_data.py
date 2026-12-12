"""
Download raw datasets for Premier League Recruitment Intelligence Platform.

Sources:
1. m-mahadi/top5-football-dataset (GitHub)
2. dcaribou/transfermarkt-datasets (Cloudflare R2 / GitHub / Kaggle)

Extracts raw CSV files into:
- data/raw/top5/
- data/raw/transfermarkt/
"""

import gzip
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TOP5_DIR = RAW_DIR / "top5"
TM_DIR = RAW_DIR / "transfermarkt"


def calculate_sha256(filepath: Path) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def download_file(url: str, dest_path: Path, description: str):
    print(f"Downloading {description} from {url}...")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    req = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(req) as response, open(dest_path, "wb") as out_file:
        total_length = response.getheader("content-length")
        if total_length:
            total_length = int(total_length)
            downloaded = 0
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                downloaded += len(chunk)
                out_file.write(chunk)
                done = int(50 * downloaded / total_length)
                sys.stdout.write(
                    f"\r[{'=' * done}{' ' * (50 - done)}] {downloaded / (1024*1024):.2f}MB / {total_length / (1024*1024):.2f}MB"
                )
                sys.stdout.flush()
            print()
        else:
            out_file.write(response.read())
            print("Download complete (size unknown).")


def download_top5_dataset():
    TOP5_DIR.mkdir(parents=True, exist_ok=True)
    # Check if already downloaded
    existing = list(TOP5_DIR.rglob("*.csv"))
    if len(existing) > 50:
        print(f"Top-5 dataset already present ({len(existing)} CSVs found). Skipping re-download.")
        return True

    zip_dest = RAW_DIR / "top5_repo.zip"
    urls = [
        "https://github.com/m-mahadi/top5-football-dataset/archive/refs/heads/master.zip",
        "https://github.com/m-mahadi/top5-football-dataset/archive/refs/heads/main.zip",
    ]

    downloaded = False
    for url in urls:
        try:
            download_file(url, zip_dest, "m-mahadi/top5-football-dataset")
            downloaded = True
            break
        except Exception as e:
            print(f"Failed to download from {url}: {e}")

    if not downloaded:
        print("Error: Could not download top5-football-dataset repository zip.")
        return False

    print(f"Extracting {zip_dest}...")
    with zipfile.ZipFile(zip_dest, "r") as zf:
        zf.extractall(RAW_DIR)

    extracted_dirs = list(RAW_DIR.glob("top5-football-dataset-*"))
    if extracted_dirs:
        ext_dir = extracted_dirs[0]
        for item in ext_dir.iterdir():
            target = TOP5_DIR / item.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(item), str(target))
        shutil.rmtree(ext_dir)

    if zip_dest.exists():
        zip_dest.unlink()

    print(f"Top-5 dataset saved to {TOP5_DIR}")
    return True


def download_transfermarkt_dataset():
    TM_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(TM_DIR.glob("*.csv"))
    if len(existing) >= 8:
        print(
            f"Transfermarkt dataset already present ({len(existing)} CSVs found). Skipping re-download."
        )
        return True

    zip_dest = RAW_DIR / "transfermarkt_repo.zip"
    release_urls = [
        "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.zip",
        "https://github.com/dcaribou/transfermarkt-datasets/archive/refs/heads/master.zip",
    ]

    downloaded = False
    for url in release_urls:
        try:
            download_file(url, zip_dest, "dcaribou/transfermarkt-datasets")
            downloaded = True
            break
        except Exception as e:
            print(f"Failed to download from {url}: {e}")

    if not downloaded:
        print("Error: Failed to download Transfermarkt dataset.")
        return False

    print(f"Extracting and decompressing {zip_dest} into {TM_DIR}...")
    with zipfile.ZipFile(zip_dest, "r") as zf:
        for member in zf.namelist():
            filename = os.path.basename(member)
            if not filename:
                continue
            if filename.endswith(".csv.gz"):
                out_name = filename[:-3]  # strip .gz -> .csv
                out_path = TM_DIR / out_name
                print(f"Decompressing {filename} -> {out_name}...")
                with (
                    zf.open(member) as zf_file,
                    gzip.GzipFile(fileobj=zf_file) as gz_file,
                    open(out_path, "wb") as out_file,
                ):
                    shutil.copyfileobj(gz_file, out_file)
            elif filename.endswith(".csv"):
                out_path = TM_DIR / filename
                print(f"Extracting {filename}...")
                with zf.open(member) as zf_file, open(out_path, "wb") as out_file:
                    shutil.copyfileobj(zf_file, out_file)

    if zip_dest.exists():
        zip_dest.unlink()

    print(f"Transfermarkt dataset extracted to {TM_DIR}")
    return True


def main():
    print("=== PL Recruitment Intelligence: Data Downloader ===")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    t5_ok = download_top5_dataset()
    tm_ok = download_transfermarkt_dataset()

    print("\nSummary of downloaded data:")
    if t5_ok:
        t5_files = list(TOP5_DIR.rglob("*.csv"))
        print(f"Top 5 Dataset CSV files: {len(t5_files)}")
        for f in t5_files[:5]:
            print(f" - {f.name} ({f.stat().st_size / 1024:.1f} KB)")
        if len(t5_files) > 5:
            print(f"   ... and {len(t5_files) - 5} more files")

    if tm_ok:
        tm_files = list(TM_DIR.rglob("*.csv"))
        print(f"\nTransfermarkt Dataset CSV files: {len(tm_files)}")
        for f in tm_files:
            print(f" - {f.name} ({f.stat().st_size / (1024*1024):.2f} MB)")

    if t5_ok and tm_ok:
        print("\nAll datasets downloaded and extracted successfully into data/raw/!")
    else:
        print("\nWarning: Some datasets failed to process. Check logs above.")


if __name__ == "__main__":
    main()

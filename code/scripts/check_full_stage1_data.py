"""Verify the fixed ScanNet split and optionally read every annotation member."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uni3r.datasets.scannet_sens import ScannetSens


def check_zip(path):
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
    if bad:
        raise zipfile.BadZipFile(f"{path}: bad member {bad}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crc", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    results = {}
    for split in ("train", "val", "test"):
        data = ScannetSens(
            "data/scannet/scans", "configs/scannet_full_split.json",
            split=split, cache_dir="cache/sens_index_full")
        assert not data.summary["skipped_missing_annotations"], data.summary
        results[split] = data.summary
        print(json.dumps(data.summary), flush=True)
    if args.crc:
        root = Path("data/scannet/scans")
        paths = list(root.glob("scene*/scene*_2d-*-filt.zip"))
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(check_zip, paths))
        print(json.dumps({"crc_checked": len(paths), "bad": 0}), flush=True)
    Path("logs/stage1_full_data_summary.json").write_text(
        json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

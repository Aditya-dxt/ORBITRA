#!/usr/bin/env python3
"""CLI utility to download genuine high-resolution bitemporal training datasets.

Downloads verified real-world change-detection imagery (strictly excluding synthetic
splits) and formats into SatQuery's standard {split}/{A,B,label}/ structure.

Recommended for capturing small vehicles + buildings + roads:
    python SatQuery/examples/download_training_datasets.py --dataset cdd_real

Other options:
    python SatQuery/examples/download_training_datasets.py --dataset levir_cd
    python SatQuery/examples/download_training_datasets.py --dataset levir_mci
    python SatQuery/examples/download_training_datasets.py --list
"""

import argparse
import os
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from SatQuery.satquery.data.training_dataset_downloader import (
    TRAINING_DATASETS,
    TrainingDatasetDownloader,
)


def main():
    parser = argparse.ArgumentParser(
        description="Download genuine real-world high-resolution change detection datasets for SatQuery training."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cdd_real",
        choices=list(TRAINING_DATASETS.keys()),
        help="Dataset to download (default: cdd_real — 16k real 3-100cm/px pairs capturing vehicles & buildings).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all supported datasets and exit.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download archives even if cached locally.",
    )
    parser.add_argument(
        "--no-tile-256",
        action="store_true",
        help="Keep original 1024x1024 resolution for LEVIR-CD instead of tiling to 256x256.",
    )
    args = parser.parse_args()

    if args.list:
        print("=" * 80)
        print("AVAILABLE GENUINE TRAINING DATASETS FOR SATQUERY")
        print("=" * 80)
        for key, spec in TRAINING_DATASETS.items():
            veh = "YES (Vehicles + Buildings + Roads)" if spec["captures_vehicles"] else "Buildings / Roads only"
            print(f"\n• {key} — {spec['name']}")
            print(f"  Resolution: {spec['resolution']} | Vehicles: {veh}")
            print(f"  Approx Size: ~{spec['approx_size_gb']} GB | Source: {spec['source_page']}")
            print(f"  Details: {spec['description']}")
        print("=" * 80)
        return

    print("=" * 80)
    print("SATQUERY GENUINE TRAINING DATASET ACQUISITION")
    print("=" * 80)
    downloader = TrainingDatasetDownloader(repo_root=repo_root)
    manifest = downloader.acquire_dataset(
        dataset_key=args.dataset,
        force_download=args.force,
        tile_to_256=not args.no_tile_256,
    )

    ver = manifest["verification"]
    print("\n" + "=" * 80)
    print(f"DATASET READY: {manifest['name']}")
    print("=" * 80)
    print(f"Location:    {ver['dataset_dir']}")
    print(f"Total Pairs: {ver['total_pairs']:,} genuine bitemporal image pairs")
    for split, info in ver["splits"].items():
        print(f"  - {split:<5}: {info['pair_count']:,} pairs | sample stats: {info['stats']}")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""Genuine Real High-Resolution Change Detection Dataset Downloader & Normalizer.

Downloads verified, publicly hosted, real-world optical remote sensing change-detection
datasets (strictly excluding synthetic splits) and normalizes them into SatQuery's
standard ChangeDetectionDataset layout:

    <dataset_root>/
    ├── train/
    │   ├── A/      (Pre-change RGB)
    │   ├── B/      (Post-change RGB)
    │   └── label/  (Binary ground-truth mask: 0 or 255)
    ├── val/
    │   ├── A/
    │   ├── B/
    │   └── label/
    └── test/
        ├── A/
        ├── B/
        └── label/

Supported datasets:
1. cdd_real (PRIMARY for fine changes & small vehicles):
   - Lebedev Season-Varying Change Detection Dataset (Real Google Earth subset ONLY)
   - 16,000 real bitemporal pairs (10,000 train, 3,000 val, 3,000 test) at 256x256 px
   - Spatial resolution: 0.03 m/px to 1.0 m/px (3 cm - 100 cm/px)
   - Captures vehicles/cars, small objects, buildings, and roads across seasonal shifts.
2. levir_cd:
   - LEVIR-CD (0.5 m/px Google Earth building change benchmark, 1024x1024 tiles)
3. levir_mci:
   - LEVIR-MCI (0.5 m/px building & road change masks)
"""

import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from .dataset import ChangeDetectionDataset


TRAINING_DATASETS: Dict[str, Dict[str, Any]] = {
    "cdd_real": {
        "name": "CDD Real Subset (Season-Varying Google Earth VHR)",
        "folder_name": "CDD_Real",
        "resolution": "0.03 m - 1.0 m/pixel (3 cm - 100 cm)",
        "captures_vehicles": True,
        "description": (
            "16,000 genuine Google Earth bitemporal pairs (256x256 px: 10k train / 3k val / 3k test). "
            "Captures even small vehicles/cars, buildings, roads, and small objects while suppressing "
            "seasonal lighting and foliage false positives."
        ),
        "archives": {
            "all": "https://zenodo.org/records/13290067/files/CDD.zip?download=1",
        },
        "source_page": "https://zenodo.org/records/13290067",
        "approx_size_gb": 1.31,
    },
    "levir_cd": {
        "name": "LEVIR-CD (Standard Building Change Benchmark)",
        "folder_name": "LEVIR_CD",
        "resolution": "0.5 m/pixel",
        "captures_vehicles": False,
        "description": (
            "637 genuine Google Earth 1024x1024 bitemporal building change pairs across Texas cities "
            "(train/val/test splits). Buildings only."
        ),
        "archives": {
            "train": "https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/main/train.zip",
            "val": "https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/main/val.zip",
            "test": "https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/main/test.zip",
        },
        "source_page": "https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD",
        "approx_size_gb": 2.40,
    },
    "levir_mci": {
        "name": "LEVIR-MCI (Buildings + Roads Change Dataset)",
        "folder_name": "LEVIR_MCI",
        "resolution": "0.5 m/pixel",
        "captures_vehicles": False,
        "description": (
            "Multi-change Google Earth 256x256 pairs with both building and road change annotations."
        ),
        "archives": {
            "all": "https://huggingface.co/datasets/lcybuaa/LEVIR-MCI/resolve/main/LEVIR-MCI-dataset.zip",
        },
        "source_page": "https://huggingface.co/datasets/lcybuaa/LEVIR-MCI",
        "approx_size_gb": 1.10,
    },
}


def _default_progress(downloaded: int, total: int, label: str) -> None:
    if total > 0:
        pct = min(100.0, downloaded * 100.0 / total)
        mb_done = downloaded / (1024 * 1024)
        mb_tot = total / (1024 * 1024)
        sys.stdout.write(f"\r   [{label}] {mb_done:6.1f} / {mb_tot:6.1f} MB ({pct:5.1f}%)")
    else:
        mb_done = downloaded / (1024 * 1024)
        sys.stdout.write(f"\r   [{label}] {mb_done:6.1f} MB downloaded")
    sys.stdout.flush()


class TrainingDatasetDownloader:
    """Downloads, filters (real-only), normalizes, and verifies training datasets."""

    def __init__(
        self,
        repo_root: Optional[str] = None,
        datasets_root: Optional[str] = None,
    ):
        if repo_root is None:
            self.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        else:
            self.repo_root = os.path.abspath(repo_root)

        self.satquery_root = os.path.join(self.repo_root, "SatQuery")
        self.datasets_root = datasets_root or os.path.join(self.satquery_root, "data", "training_datasets")
        self.archives_dir = os.path.join(self.datasets_root, "_archives")
        os.makedirs(self.datasets_root, exist_ok=True)
        os.makedirs(self.archives_dir, exist_ok=True)

    def download_file(
        self,
        url: str,
        dest_path: str,
        label: str = "download",
        force: bool = False,
        progress_cb: Optional[Callable[[int, int, str], None]] = _default_progress,
    ) -> str:
        """Download a file robustly using curl (with auto-resume) or urllib fallback, verifying ZIP integrity."""
        if not force and os.path.isfile(dest_path) and os.path.getsize(dest_path) > 1024:
            if not dest_path.lower().endswith(".zip") or zipfile.is_zipfile(dest_path):
                print(f"   Using cached verified archive: {dest_path}")
                return dest_path
            os.remove(dest_path)

        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        part_path = dest_path + ".part"

        curl_bin = shutil.which("curl.exe") or shutil.which("curl")
        if curl_bin:
            print(f"   Streaming [{label}] via curl with auto-resume...")
            cmd = [
                curl_bin,
                "-L",
                "--fail",
                "--retry", "10",
                "--retry-delay", "3",
                "--retry-all-errors",
                "-C", "-",
                "-A", "ORBITRA-SatQuery/1.0",
                "-o", part_path,
                url,
            ]
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                raise RuntimeError(f"curl failed downloading {url} (exit code {proc.returncode}). Re-run to resume.")
        else:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ORBITRA-SatQuery-DatasetDownloader/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                chunk_size = 1024 * 512
                with open(part_path, "wb") as out_f:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(downloaded, total, label)
                if progress_cb:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                if total > 0 and downloaded < total:
                    raise RuntimeError(
                        f"Incomplete download for {label}: got {downloaded:,} / {total:,} bytes."
                    )

        if dest_path.lower().endswith(".zip") and not zipfile.is_zipfile(part_path):
            raise zipfile.BadZipFile(f"Downloaded archive is corrupted or incomplete: {part_path}")

        if os.path.exists(dest_path):
            os.remove(dest_path)
        os.replace(part_path, dest_path)
        return dest_path

    @staticmethod
    def extract_cdd_real_only(zip_path: str, target_dir: str) -> Dict[str, int]:
        """Extract strictly the REAL Google Earth subset from CDD.zip into split/{A,B,label}.

        Explicitly skips any synthetic folders (such as Synthetic/ or with_shift/ or without_shift/).
        Maps CDD's 'OUT/' mask directory name to SatQuery's standard 'label/' directory name.
        """
        counts = {"train": 0, "val": 0, "test": 0, "skipped_synthetic": 0}
        valid_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            for info in members:
                if info.is_dir():
                    continue
                norm_path = info.filename.replace("\\", "/")
                parts = [p for p in norm_path.split("/") if p]
                lower_parts = [p.lower() for p in parts]

                # Strictly enforce REAL imagery only (skip synthetic subsets)
                if "synthetic" in lower_parts or "real" not in lower_parts:
                    counts["skipped_synthetic"] += 1
                    continue

                if not norm_path.lower().endswith(valid_exts):
                    continue

                # Identify split: train / val / test
                split_name = None
                for candidate_split in ("train", "val", "test"):
                    if candidate_split in lower_parts:
                        split_name = candidate_split
                        break
                if split_name is None:
                    continue

                # Identify channel folder: A, B, or OUT/label
                sub_folder = None
                for part in parts[:-1]:
                    pl = part.lower()
                    if pl == "a":
                        sub_folder = "A"
                    elif pl == "b":
                        sub_folder = "B"
                    elif pl in ("out", "label", "labels", "mask", "masks"):
                        sub_folder = "label"
                if sub_folder is None:
                    continue

                filename = parts[-1]
                out_dir = os.path.join(target_dir, split_name, sub_folder)
                os.makedirs(out_dir, exist_ok=True)
                out_file = os.path.join(out_dir, filename)

                with zf.open(info, "r") as src, open(out_file, "wb") as dst:
                    shutil.copyfileobj(src, dst)

                if sub_folder == "A":
                    counts[split_name] += 1

        return counts

    @staticmethod
    def extract_standard_split_zip(
        zip_path: str, target_dir: str, default_split: Optional[str] = None
    ) -> Dict[str, int]:
        """Extract split ZIP archives with A/, B/, label/ (or OUT/) directories."""
        counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
        valid_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm_path = info.filename.replace("\\", "/")
                parts = [p for p in norm_path.split("/") if p]
                lower_parts = [p.lower() for p in parts]
                if not norm_path.lower().endswith(valid_exts):
                    continue

                split_name = default_split
                for candidate in ("train", "val", "test"):
                    if candidate in lower_parts:
                        split_name = candidate
                        break
                if split_name is None:
                    continue

                sub_folder = None
                for part in parts[:-1]:
                    pl = part.lower()
                    if pl == "a":
                        sub_folder = "A"
                    elif pl == "b":
                        sub_folder = "B"
                    elif pl in ("out", "label", "labels", "mask", "masks"):
                        sub_folder = "label"
                if sub_folder is None:
                    continue

                filename = parts[-1]
                out_dir = os.path.join(target_dir, split_name, sub_folder)
                os.makedirs(out_dir, exist_ok=True)
                out_file = os.path.join(out_dir, filename)

                with zf.open(info, "r") as src, open(out_file, "wb") as dst:
                    shutil.copyfileobj(src, dst)

                if sub_folder == "A":
                    counts[split_name] += 1

        return counts

    @staticmethod
    def tile_split_to_patches(
        split_dir: str, patch_size: int = 256, min_change_pixels: int = 0
    ) -> int:
        """Optionally tile oversized images (e.g. 1024x1024 LEVIR-CD) into 256x256 patches."""
        dir_a = os.path.join(split_dir, "A")
        dir_b = os.path.join(split_dir, "B")
        dir_l = os.path.join(split_dir, "label")
        if not (os.path.isdir(dir_a) and os.path.isdir(dir_b) and os.path.isdir(dir_l)):
            return 0

        files = sorted(os.listdir(dir_a))
        created = 0
        for fname in files:
            pa = os.path.join(dir_a, fname)
            pb = os.path.join(dir_b, fname)
            pl = os.path.join(dir_l, fname)
            if not (os.path.isfile(pb) and os.path.isfile(pl)):
                continue

            img_a = Image.open(pa).convert("RGB")
            w, h = img_a.size
            if w <= patch_size and h <= patch_size:
                continue

            img_b = Image.open(pb).convert("RGB")
            img_l = Image.open(pl).convert("L")
            stem, _ = os.path.splitext(fname)

            for y in range(0, h - patch_size + 1, patch_size):
                for x in range(0, w - patch_size + 1, patch_size):
                    box = (x, y, x + patch_size, y + patch_size)
                    crop_l = img_l.crop(box)
                    if min_change_pixels > 0:
                        if np.sum(np.array(crop_l) > 128) < min_change_pixels:
                            continue
                    crop_name = f"{stem}_y{y}_x{x}.png"
                    img_a.crop(box).save(os.path.join(dir_a, crop_name))
                    img_b.crop(box).save(os.path.join(dir_b, crop_name))
                    crop_l.save(os.path.join(dir_l, crop_name))
                    created += 1

            # Remove the oversized original after tiling so ChangeDetectionDataset stays uniform
            if created > 0:
                os.remove(pa)
                os.remove(pb)
                os.remove(pl)

        return created

    def verify_dataset_integrity(self, dataset_dir: str, sample_check: int = 10) -> Dict[str, Any]:
        """Validate extracted splits with ChangeDetectionDataset and inspect image realism stats."""
        report: Dict[str, Any] = {"dataset_dir": dataset_dir, "splits": {}, "total_pairs": 0}
        for split in ("train", "val", "test"):
            split_dir = os.path.join(dataset_dir, split)
            if not os.path.isdir(split_dir):
                continue
            ds = ChangeDetectionDataset(split_dir)
            n = len(ds)
            report["total_pairs"] += n

            sample_stats = []
            if n > 0:
                step = max(1, n // max(1, sample_check))
                indices = list(range(0, n, step))[:sample_check]
                positive_masks = 0
                small_obj_pairs = 0
                shapes = set()
                for idx in indices:
                    pair = ds.load_pair(idx)
                    img_a = pair["img_pre"]
                    mask = pair["mask"]
                    shapes.add(tuple(img_a.shape))
                    change_px = int(np.sum(mask > 0))
                    if change_px > 0:
                        positive_masks += 1
                    if 0 < change_px <= 1500:
                        small_obj_pairs += 1
                sample_stats = {
                    "checked_samples": len(indices),
                    "image_shapes": [list(s) for s in sorted(shapes)],
                    "samples_with_changes": positive_masks,
                    "samples_with_small_objects": small_obj_pairs,
                }

            report["splits"][split] = {
                "pair_count": n,
                "stats": sample_stats,
            }

        return report

    def acquire_dataset(
        self,
        dataset_key: str = "cdd_real",
        force_download: bool = False,
        tile_to_256: bool = True,
    ) -> Dict[str, Any]:
        """Download, filter/extract genuine real imagery, and verify dataset."""
        if dataset_key not in TRAINING_DATASETS:
            raise ValueError(f"Unknown dataset '{dataset_key}'. Choose from: {list(TRAINING_DATASETS.keys())}")

        spec = TRAINING_DATASETS[dataset_key]
        target_dir = os.path.join(self.datasets_root, spec["folder_name"])
        os.makedirs(target_dir, exist_ok=True)

        print(f"Downloading {spec['name']} (~{spec['approx_size_gb']} GB)...")
        print(f"   Source: {spec['source_page']}")
        print(f"   Destination: {target_dir}")

        if dataset_key == "cdd_real":
            zip_path = os.path.join(self.archives_dir, "CDD.zip")
            self.download_file(spec["archives"]["all"], zip_path, label="CDD.zip", force=force_download)
            print("   Extracting strictly REAL Google Earth subset (filtering out synthetic pairs)...")
            extract_stats = self.extract_cdd_real_only(zip_path, target_dir)
        elif dataset_key == "levir_cd":
            extract_stats = {"train": 0, "val": 0, "test": 0}
            for split, url in spec["archives"].items():
                zip_path = os.path.join(self.archives_dir, f"LEVIR_CD_{split}.zip")
                self.download_file(url, zip_path, label=f"LEVIR-CD {split}", force=force_download)
                print(f"   Extracting {split} split...")
                res = self.extract_standard_split_zip(zip_path, target_dir, default_split=split)
                for k, v in res.items():
                    extract_stats[k] = extract_stats.get(k, 0) + v
                if tile_to_256:
                    self.tile_split_to_patches(os.path.join(target_dir, split), patch_size=256)
        elif dataset_key == "levir_mci":
            zip_path = os.path.join(self.archives_dir, "LEVIR-MCI-dataset.zip")
            self.download_file(spec["archives"]["all"], zip_path, label="LEVIR-MCI.zip", force=force_download)
            print("   Extracting LEVIR-MCI splits...")
            extract_stats = self.extract_standard_split_zip(zip_path, target_dir)
        else:
            raise ValueError(f"Unsupported dataset key: {dataset_key}")

        verification = self.verify_dataset_integrity(target_dir)
        manifest = {
            "dataset_key": dataset_key,
            "name": spec["name"],
            "resolution": spec["resolution"],
            "captures_vehicles": spec["captures_vehicles"],
            "source_page": spec["source_page"],
            "extract_stats": extract_stats,
            "verification": verification,
        }
        with open(os.path.join(target_dir, "dataset_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return manifest

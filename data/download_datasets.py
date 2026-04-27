"""
SKY-LINE — Dataset Download & Preparation
Downloads public aerial datasets for the 6 detection classes:
  bird, building, power_line, bus, human, landing_site

Organises them into YOLO-format directories for training.
"""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

# ============================================================================
# Dataset registry — public sources for each class
# ============================================================================
DATASETS = {
    "humans_aerial": {
        "description": "Aerial Person Detection (Stanford Drone Dataset subset + AU-AIR)",
        "url": "https://www.kaggle.com/datasets/kmader/aerial-view-of-vehicles-and-humans",
        "method": "kaggle",
        "kaggle_dataset": "kmader/aerial-view-of-vehicles-and-humans",
        "classes": ["human"],
    },
    "vehicles_aerial": {
        "description": "Aerial Vehicle and Bus Detection",
        "url": "https://universe.roboflow.com/roboflow-100/vehicles-q0x2v",
        "method": "roboflow",
        "roboflow_url": "https://universe.roboflow.com/roboflow-100/vehicles-q0x2v/dataset/2",
        "classes": ["bus"],
        "note": "Export in YOLOv8 format from Roboflow. Filter for bus/public-transport.",
    },
    "birds_aerial": {
        "description": "Bird Detection for UAV applications",
        "url": "https://universe.roboflow.com/brad-dwyer/bird-detection",
        "method": "roboflow",
        "roboflow_url": "https://universe.roboflow.com/brad-dwyer/bird-detection/2",
        "classes": ["bird"],
    },
    "buildings_aerial": {
        "description": "DOTA aerial image dataset — building class",
        "url": "https://captain-whu.github.io/DOTA/",
        "method": "manual",
        "classes": ["building"],
        "note": "Download DOTA v1.5/v2.0 from official site. Filter building annotations.",
    },
    "power_lines": {
        "description": "PLD-UAV Power Line Detection Dataset",
        "url": "https://github.com/SnorkerHeng/PLD-UAV",
        "method": "git",
        "git_url": "https://github.com/SnorkerHeng/PLD-UAV.git",
        "classes": ["power_line"],
    },
    "landing_pads": {
        "description": "Helipad / Landing Pad Detection",
        "url": "https://universe.roboflow.com/search?q=helipad+landing+pad",
        "method": "roboflow",
        "roboflow_url": "https://universe.roboflow.com/augmented-startups/helipad-detection",
        "classes": ["landing_site"],
        "note": "Best supplemented with custom data of YOUR specific landing marker.",
    },
}


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def download_kaggle(dataset_id: str, output_dir: str):
    """Download dataset from Kaggle using kaggle CLI."""
    ensure_dir(output_dir)
    print(f"  Downloading from Kaggle: {dataset_id}")
    print(f"  → Requires 'pip install kaggle' and ~/.kaggle/kaggle.json API key")
    try:
        subprocess.run([
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", dataset_id, "-p", output_dir, "--unzip"
        ], check=True)
        print(f"  ✓ Downloaded to {output_dir}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"  ✗ Kaggle download failed: {e}")
        print(f"  → Manual download: https://www.kaggle.com/datasets/{dataset_id}")


def download_git(git_url: str, output_dir: str):
    """Clone a git repository."""
    ensure_dir(os.path.dirname(output_dir))
    print(f"  Cloning: {git_url}")
    try:
        subprocess.run(["git", "clone", "--depth", "1", git_url, output_dir], check=True)
        print(f"  ✓ Cloned to {output_dir}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"  ✗ Git clone failed: {e}")


def print_roboflow_instructions(name: str, info: dict):
    """Print manual instructions for Roboflow downloads."""
    print(f"  Roboflow dataset: {info['description']}")
    print(f"  → Go to: {info.get('roboflow_url', info['url'])}")
    print(f"  → Select 'YOLOv8' format → Download")
    print(f"  → Extract to: data/raw/{name}/")
    if "note" in info:
        print(f"  ℹ Note: {info['note']}")


def download_all(base_dir: str = "data"):
    """Download / guide all dataset downloads."""
    raw_dir = os.path.join(base_dir, "raw")
    ensure_dir(raw_dir)

    print("=" * 60)
    print("SKY-LINE Dataset Downloader")
    print("=" * 60)

    for name, info in DATASETS.items():
        print(f"\n▸ {name}: {info['description']}")
        print(f"  Classes: {', '.join(info['classes'])}")
        output = os.path.join(raw_dir, name)

        if os.path.exists(output) and os.listdir(output):
            print(f"  ⊘ Already exists: {output} — skipping")
            continue

        method = info["method"]
        if method == "kaggle":
            download_kaggle(info["kaggle_dataset"], output)
        elif method == "git":
            download_git(info["git_url"], output)
        elif method == "roboflow":
            print_roboflow_instructions(name, info)
        elif method == "manual":
            print(f"  → Manual download required: {info['url']}")
            if "note" in info:
                print(f"  ℹ Note: {info['note']}")
            ensure_dir(output)

    # Print final structure
    print("\n" + "=" * 60)
    print("Expected final directory structure:")
    print("=" * 60)
    print(f"""
{base_dir}/
├── raw/                    ← Downloaded datasets (unprocessed)
│   ├── humans_aerial/
│   ├── vehicles_aerial/
│   ├── birds_aerial/
│   ├── buildings_aerial/
│   ├── power_lines/
│   └── landing_pads/
├── merged/                 ← Merged + remapped YOLO dataset
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
└── skyline_dataset.yaml    ← YOLO training config
""")
    print("After downloading, run: python -m data.prepare_dataset")
    print("Then train with:        python -m data.train_model")


def prepare_merged_dataset(base_dir: str = "data"):
    """
    Merge all raw datasets into a single YOLO-format dataset
    with unified class IDs: 0=bird, 1=building, 2=power_line, 3=bus, 4=human, 5=landing_site
    """
    merged = Path(base_dir) / "merged"
    for split in ["train", "val"]:
        (merged / "images" / split).mkdir(parents=True, exist_ok=True)
        (merged / "labels" / split).mkdir(parents=True, exist_ok=True)

    CLASS_MAP = {
        "bird": 0, "building": 1, "power_line": 2,
        "bus": 3, "human": 4, "landing_site": 5,
    }

    raw_dir = Path(base_dir) / "raw"
    file_counter = 0

    for ds_name, ds_info in DATASETS.items():
        ds_path = raw_dir / ds_name
        if not ds_path.exists():
            print(f"  Skipping {ds_name} — not downloaded")
            continue

        # Look for YOLO-format subdirectories
        for split in ["train", "val", "valid", "test"]:
            img_dir = None
            lbl_dir = None

            # Common layouts
            for layout in [
                (ds_path / split / "images", ds_path / split / "labels"),
                (ds_path / "images" / split, ds_path / "labels" / split),
                (ds_path / split, ds_path / split),
            ]:
                if layout[0].exists():
                    img_dir, lbl_dir = layout
                    break

            if img_dir is None or not img_dir.exists():
                continue

            target_split = "val" if split in ("val", "valid", "test") else "train"
            print(f"  Merging {ds_name}/{split} → {target_split}")

            for img_file in img_dir.iterdir():
                if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                    continue

                file_counter += 1
                new_name = f"{ds_name}_{file_counter:06d}"

                # Copy image
                import shutil
                dst_img = merged / "images" / target_split / f"{new_name}{img_file.suffix}"
                shutil.copy2(img_file, dst_img)

                # Copy + remap label
                lbl_file = lbl_dir / f"{img_file.stem}.txt"
                if lbl_file.exists():
                    dst_lbl = merged / "labels" / target_split / f"{new_name}.txt"
                    remap_labels(lbl_file, dst_lbl, ds_info["classes"], CLASS_MAP)

    print(f"\n  ✓ Merged dataset: {file_counter} images")


def remap_labels(src: Path, dst: Path, src_classes: list, class_map: dict):
    """Remap class IDs in a YOLO label file to the unified class map."""
    lines = src.read_text().strip().split("\n")
    new_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        # For single-class datasets, remap class 0 to our target
        target_class = class_map.get(src_classes[0], 0) if src_classes else 0
        parts[0] = str(target_class)
        new_lines.append(" ".join(parts))

    dst.write_text("\n".join(new_lines) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SKY-LINE Dataset Manager")
    parser.add_argument("action", choices=["download", "prepare", "all"],
                        default="all", nargs="?")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    if args.action in ("download", "all"):
        download_all(args.data_dir)
    if args.action in ("prepare", "all"):
        prepare_merged_dataset(args.data_dir)

"""
SKY-LINE — YOLO Model Training Script
Fine-tunes YOLOv8n on the merged SKY-LINE dataset (6 classes).
Exports to TensorRT engine for Jetson Nano deployment.
"""

import argparse
import os
from pathlib import Path


def train(args):
    """Train YOLOv8n on the SKY-LINE dataset."""
    from ultralytics import YOLO

    # Start from pretrained YOLOv8n
    model = YOLO(args.base_model)

    print("=" * 60)
    print("SKY-LINE YOLO Training")
    print("=" * 60)
    print(f"  Base model: {args.base_model}")
    print(f"  Dataset:    {args.data}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Image size: {args.imgsz}")
    print(f"  Batch size: {args.batch}")
    print(f"  Device:     {args.device}")
    print("=" * 60)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/train",
        name="skyline_yolov8n",
        patience=20,          # Early stopping
        save=True,
        save_period=10,
        plots=True,
        # Augmentation suited for aerial imagery
        flipud=0.5,           # Vertical flip (aerial views)
        mosaic=1.0,
        scale=0.5,
        degrees=15.0,         # Rotation augmentation
        translate=0.2,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
    )

    print(f"\n✓ Training complete. Best model: {results.save_dir}/weights/best.pt")
    return results


def export_tensorrt(args):
    """Export trained model to TensorRT engine for Jetson Nano."""
    from ultralytics import YOLO

    model_path = args.export_model or "runs/train/skyline_yolov8n/weights/best.pt"
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return

    model = YOLO(model_path)

    print(f"\nExporting {model_path} to TensorRT...")
    print("  ⚠ Run this ON the Jetson Nano for correct GPU optimisation!")

    model.export(
        format="engine",
        imgsz=args.imgsz,
        half=True,            # FP16 for Jetson Nano
        simplify=True,
        device=args.device,
    )

    print(f"\n✓ TensorRT engine exported. Copy to models/yolov8n_skyline.engine")


def validate(args):
    """Run validation on the trained model."""
    from ultralytics import YOLO

    model_path = args.export_model or "runs/train/skyline_yolov8n/weights/best.pt"
    model = YOLO(model_path)

    results = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )

    print(f"\n✓ Validation mAP@50: {results.box.map50:.4f}")
    print(f"  mAP@50-95: {results.box.map:.4f}")

    # Per-class metrics
    names = results.names
    for i, name in names.items():
        ap50 = results.box.ap50[i] if i < len(results.box.ap50) else 0
        print(f"  {name:15s}: AP@50 = {ap50:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SKY-LINE YOLO Training")
    parser.add_argument("action", choices=["train", "export", "validate", "all"],
                        default="train", nargs="?")
    parser.add_argument("--base-model", default="yolov8n.pt")
    parser.add_argument("--data", default="data/skyline_dataset.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--export-model", default=None,
                        help="Path to .pt model for export/validate")
    args = parser.parse_args()

    if args.action in ("train", "all"):
        train(args)
    if args.action in ("validate", "all"):
        validate(args)
    if args.action in ("export", "all"):
        export_tensorrt(args)

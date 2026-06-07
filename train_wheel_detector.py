"""
train_wheel_detector.py — Train a YOLOv8 model specifically for wheel detection.

Two stages supported:

  1) Pretrain on a public wheel dataset (Roboflow):
       python train_wheel_detector.py datasets/wheels-roboflow/data.yaml

  2) Fine-tune on your own labeled JDM-style shots, starting from the pretrained:
       python train_wheel_detector.py datasets/wheels-jdm/data.yaml ^
           --base runs/detect/wheels/weights/best.pt --epochs 50

After training, copy the best weights to the project root:
       Copy-Item runs\\detect\\wheels\\weights\\best.pt wheel_detector.pt
"""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for wheel detection")
    parser.add_argument("data", help="Path to data.yaml")
    parser.add_argument("--base", default="yolo11n.pt",
                        help="Starting weights. yolo11n.pt = YOLOv11 nano (default, best balance). "
                             "Other options: yolo11s.pt (small, more accurate), yolov8n.pt (older baseline), "
                             "or a path to a previous best.pt to fine-tune.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size — 16 fits a 4080 at imgsz=640. Drop if VRAM tight.")
    parser.add_argument("--name", default="wheels",
                        help="Run name (output ends up in runs/detect/<name>/)")
    parser.add_argument("--device", default="0",
                        help="GPU id (0) or 'cpu'")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: dataset file not found: {data_path}")
        print("If you're using a Roboflow download, unzip it into ./datasets/ first.")
        sys.exit(1)

    from ultralytics import YOLO

    print("=" * 60)
    print(f"Wheel Detector — Training")
    print("=" * 60)
    print(f"  Base weights : {args.base}")
    print(f"  Dataset       : {data_path}")
    print(f"  Epochs        : {args.epochs}")
    print(f"  Image size    : {args.imgsz}")
    print(f"  Batch         : {args.batch}")
    print(f"  Device        : {args.device}")
    print("=" * 60)

    model = YOLO(args.base)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        device=args.device,
        patience=20,            # early stop if no improvement for 20 epochs
        save=True,
        save_period=10,         # snapshot every 10 epochs
        cache=True,             # cache images in RAM for faster epochs
        plots=True,             # save training curves + sample predictions
        # Augmentations tuned for wheel detection on cars:
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=0.0,            # don't rotate — wheels stay upright
        translate=0.1,
        scale=0.5,
        fliplr=0.5,             # horizontal flip is fine (car can face either way)
        mosaic=1.0,
        mixup=0.0,
    )

    weights_dir = Path("runs") / "detect" / args.name / "weights"
    best = weights_dir / "best.pt"
    print()
    print("=" * 60)
    print("Training complete!")
    print(f"  Best weights : {best}")
    print()
    print("To use in the project, copy it to the root:")
    print(f"  Copy-Item {best} wheel_detector.pt")
    print("=" * 60)


if __name__ == "__main__":
    main()

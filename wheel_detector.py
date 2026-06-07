"""
wheel_detector.py — Auto-detect wheels with the custom YOLOv8 wheel model,
then refine to pixel-perfect masks with SAM.

Reads JSON from stdin (same protocol as masker.py):
    {"image": "data:image/png;base64,..."}

Outputs:
    {"mask": "data:image/png;base64,...", "boxes": [[x1,y1,x2,y2]...], "count": N}

This replaces the previous masker.py multi-strategy detection (YOLO-vehicle +
Hough circles + contour analysis) which was unreliable. The custom wheel YOLO
is purpose-trained on wheel boxes so it gets them right the first time.

Requires: wheel_detector.pt (the trained model) in the project root.
Train with train_wheel_detector.py.
"""

import sys
import os
import io
import json
import base64
import numpy as np
from PIL import Image
import cv2
import torch


# ---- Model loading ----

def find_wheel_model():
    """Find the trained wheel YOLO model."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "wheel_detector.pt"),
        os.path.join(here, "models", "wheel_detector.pt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def find_sam_checkpoint():
    """Find SAM checkpoint in common locations."""
    here = os.path.dirname(os.path.abspath(__file__))
    search_dirs = [here, os.path.expanduser("~/Downloads"), os.path.expanduser("~"), "."]
    for d in search_dirs:
        for fname in ("sam_vit_h_4b8939.pth", "sam_vit_l_0b3195.pth", "sam_vit_b_01ec64.pth"):
            p = os.path.join(d, fname)
            if os.path.exists(p):
                return p, fname
    return None, None


def get_sam_model_type(fname):
    if "vit_h" in fname: return "vit_h"
    if "vit_l" in fname: return "vit_l"
    return "vit_b"


# ---- Detection ----

def detect_wheels(image_np, conf_threshold=0.4):
    """Run the custom YOLOv8 wheel detector. Returns list of (x1,y1,x2,y2) boxes."""
    from ultralytics import YOLO

    model_path = find_wheel_model()
    if not model_path:
        raise FileNotFoundError(
            "Custom wheel detector not found. Train one with train_wheel_detector.py "
            "and copy the best.pt to wheel_detector.pt in the project root."
        )

    print(f"[detector] Loading wheel model: {os.path.basename(model_path)}", file=sys.stderr)
    model = YOLO(model_path)
    results = model(image_np, verbose=False)[0]

    boxes = []
    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        boxes.append((x1, y1, x2, y2, conf))

    # Sort by confidence, keep top 4 (a car has at most 4 visible wheels)
    boxes.sort(key=lambda b: b[4], reverse=True)
    boxes = boxes[:4]

    print(f"[detector] Found {len(boxes)} wheel(s)", file=sys.stderr)
    for i, (x1, y1, x2, y2, c) in enumerate(boxes):
        print(f"[detector]   wheel {i+1}: ({x1},{y1})-({x2},{y2}) conf={c:.2f}", file=sys.stderr)
    return [(b[0], b[1], b[2], b[3]) for b in boxes]


# ---- SAM mask refinement ----

def generate_sam_masks(image_np, boxes):
    """Use SAM to convert YOLO boxes into pixel-precise masks."""
    from segment_anything import sam_model_registry, SamPredictor

    sam_path, sam_fname = find_sam_checkpoint()
    if not sam_path:
        raise FileNotFoundError("SAM checkpoint not found.")

    model_type = get_sam_model_type(sam_fname)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[detector] Loading SAM ({model_type}) on {device}...", file=sys.stderr)

    sam = sam_model_registry[model_type](checkpoint=sam_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    predictor.set_image(image_np)

    h, w = image_np.shape[:2]
    combined_mask = np.zeros((h, w), dtype=np.uint8)

    for (x1, y1, x2, y2) in boxes:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        # Positive point at the center of the YOLO-detected wheel.
        # The YOLO box is tight on the wheel, so the center is reliably on it.
        positive_points = np.array([[cx, cy]])
        point_labels = np.array([1])

        masks, scores, _ = predictor.predict(
            point_coords=positive_points,
            point_labels=point_labels,
            box=np.array([x1, y1, x2, y2]),
            multimask_output=True,
        )

        # Pick the mask with the best (highest) score that isn't absurdly large
        box_area = (x2 - x1) * (y2 - y1)
        candidates = [(m, s) for m, s in zip(masks, scores) if int(m.sum()) <= box_area * 2.5]
        if not candidates:
            candidates = list(zip(masks, scores))  # fallback: take whatever we got
        best_mask = max(candidates, key=lambda c: c[1])[0]
        combined_mask = np.logical_or(combined_mask, best_mask).astype(np.uint8)

    return combined_mask


# ---- Output ----

def mask_to_rgba(mask_np, original_size):
    """Convert a binary mask to a transparent-bg RGBA PNG sized to the original image."""
    h, w = mask_np.shape
    alpha = (mask_np * 255).astype(np.uint8)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 255
    rgba[..., 2] = 255
    rgba[..., 3] = alpha
    img = Image.fromarray(rgba, mode="RGBA")
    return img.resize(original_size, Image.NEAREST)


def main():
    data = json.loads(sys.stdin.read())
    image_b64 = data["image"]
    raw = base64.b64decode(image_b64.split(",", 1)[1])
    image_pil = Image.open(io.BytesIO(raw)).convert("RGB")
    original_size = image_pil.size
    image_np = np.array(image_pil)
    print(f"[detector] Image size: {original_size}", file=sys.stderr)

    boxes = detect_wheels(image_np)
    if not boxes:
        print("[detector] No wheels detected", file=sys.stderr)
        sys.exit(1)

    mask = generate_sam_masks(image_np, boxes)
    mask_img = mask_to_rgba(mask, original_size)

    buf = io.BytesIO()
    mask_img.save(buf, format="PNG")
    mask_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    out = {
        "mask": mask_b64,
        "boxes": [[int(v) for v in b] for b in boxes],
        "count": len(boxes),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()

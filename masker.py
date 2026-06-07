import sys
import os
import numpy as np
from PIL import Image
import cv2
import torch
import base64
import json

def find_sam_checkpoint():
    """Find SAM checkpoint in common locations"""
    search_dirs = [
        os.path.dirname(os.path.abspath(__file__)),
        os.path.expanduser("~/Downloads"),
        os.path.expanduser("~"),
        ".",
    ]
    for d in search_dirs:
        for fname in ["sam_vit_h_4b8939.pth", "sam_vit_l_0b3195.pth", "sam_vit_b_01ec64.pth"]:
            path = os.path.join(d, fname)
            if os.path.exists(path):
                return path, fname
    return None, None

def get_sam_model_type(fname):
    if "vit_h" in fname: return "vit_h"
    if "vit_l" in fname: return "vit_l"
    return "vit_b"

def detect_wheels_yolo(image_np):
    """Use YOLOv8 + Hough circles to detect wheels, with strict sanity filtering"""
    from ultralytics import YOLO

    # Load model
    model_path = None
    for candidate in ["yolov8x.pt", "yolov8l.pt", "yolov8m.pt", "yolov8n.pt"]:
        search_dirs = [
            os.path.dirname(os.path.abspath(__file__)),
            os.path.expanduser("~/Downloads"),
            os.path.expanduser("~/.config/Ultralytics"),
            os.path.expanduser("~/AppData/Roaming/ultralytics"),
            ".",
        ]
        for d in search_dirs:
            p = os.path.join(d, candidate)
            if os.path.exists(p):
                model_path = p
                break
        if model_path:
            break

    model = YOLO(model_path or "yolov8x.pt")
    results = model(image_np, verbose=False)[0]

    h, w = image_np.shape[:2]

    # COCO classes: 2=car, 3=motorcycle, 7=truck, 5=bus
    vehicle_classes = {2, 3, 5, 7}
    vehicle_boxes = []
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if cls in vehicle_classes and conf > 0.4:
            vehicle_boxes.append((x1, y1, x2, y2))

    # Vehicle gates the search — wheels must be inside (or just below) a vehicle bbox
    if not vehicle_boxes:
        print("[masker] No vehicle detected — falling back to whole image", file=sys.stderr)
        vehicle_boxes = [(0, 0, w, h)]

    # Use the biggest vehicle bbox as the search region
    vehicle_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    vx1, vy1, vx2, vy2 = vehicle_boxes[0]
    vw = vx2 - vx1
    vh = vy2 - vy1
    print(f"[masker] Vehicle bbox: ({vx1},{vy1},{vx2},{vy2}) — {vw}x{vh}", file=sys.stderr)

    # ---- Find wheels by looking for dark circular blobs in the lower vehicle area ----
    # Tires are dark and roughly circular. Find connected dark regions and pick
    # the most wheel-like candidates.
    vehicle_roi = image_np[vy1:vy2, vx1:vx2]
    gray_v = cv2.cvtColor(vehicle_roi, cv2.COLOR_RGB2GRAY)

    # Threshold dark pixels — try multiple thresholds and combine
    _, dark1 = cv2.threshold(gray_v, 60, 255, cv2.THRESH_BINARY_INV)
    _, dark2 = cv2.threshold(gray_v, 90, 255, cv2.THRESH_BINARY_INV)
    dark = cv2.bitwise_or(dark1, dark2 // 2)  # weight darker pixels more

    # Only consider the bottom 60% of vehicle (wheels live here)
    mask_top = np.zeros_like(dark)
    mask_top[int(vh * 0.4):, :] = 1
    dark = dark * mask_top

    # Morphological close to fill in tire holes
    kernel = np.ones((7, 7), np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)

    # Find connected components
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Wheel size range
    min_r = int(vw * 0.045)
    max_r = int(vw * 0.14)
    min_area = np.pi * min_r * min_r * 0.5
    max_area = np.pi * max_r * max_r * 1.5

    wheel_candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        (cx_local, cy_local), r = cv2.minEnclosingCircle(cnt)
        r = int(r)
        if r < min_r or r > max_r:
            continue
        # Circularity check — wheel blobs should be reasonably circular
        circularity = area / (np.pi * r * r + 1e-6)
        if circularity < 0.35:
            continue
        full_cx = int(cx_local) + vx1
        full_cy = int(cy_local) + vy1
        # Reject anything in the upper half of the vehicle bbox
        if full_cy < vy1 + int(vh * 0.45):
            continue
        wheel_candidates.append({
            "cx": full_cx, "cy": full_cy, "r": r,
            "area": area, "circularity": circularity,
        })

    print(f"[masker] Found {len(wheel_candidates)} wheel candidates", file=sys.stderr)
    for wc in wheel_candidates:
        print(f"[masker]   candidate: ({wc['cx']},{wc['cy']}) r={wc['r']} circ={wc['circularity']:.2f}", file=sys.stderr)

    # If we found candidates, use them. Otherwise fall back to geometric anchors.
    anchor_wheel_r = int(vw * 0.07)

    if len(wheel_candidates) >= 1:
        # Sort by darkness*circularity score, take top 2
        wheel_candidates.sort(key=lambda c: c["circularity"] * c["area"], reverse=True)
        # Group by x position — keep wheels that are at least 25% of vehicle width apart
        chosen = [wheel_candidates[0]]
        for c in wheel_candidates[1:]:
            if all(abs(c["cx"] - ch["cx"]) > vw * 0.25 for ch in chosen):
                chosen.append(c)
            if len(chosen) >= 4:
                break
        # Sort left-to-right
        chosen.sort(key=lambda c: c["cx"])
        rear_c = (chosen[0]["cx"], chosen[0]["cy"], chosen[0]["r"])
        front_c = (chosen[-1]["cx"], chosen[-1]["cy"], chosen[-1]["r"]) if len(chosen) > 1 else rear_c

        # If only one wheel was found, mirror it across the vehicle
        if len(chosen) == 1:
            vehicle_center_x = (vx1 + vx2) // 2
            mirror_x = 2 * vehicle_center_x - rear_c[0]
            front_c = (mirror_x, rear_c[1], rear_c[2])
            print(f"[masker] Only 1 wheel found — mirroring across center", file=sys.stderr)
    else:
        # No candidates — pure geometric fallback
        anchor_y = vy1 + int(vh * 0.72)
        rear_c = (vx1 + int(vw * 0.20), anchor_y, anchor_wheel_r)
        front_c = (vx1 + int(vw * 0.80), anchor_y, anchor_wheel_r)
        print("[masker] No candidates — using geometric fallback", file=sys.stderr)

    print(f"[masker] Rear wheel: {rear_c} | Front wheel: {front_c}", file=sys.stderr)

    def circle_to_box(c):
        cx, cy, r = c
        pad = int(r * 0.30)
        return (
            max(0, cx - r - pad),
            max(0, cy - r - pad),
            min(w, cx + r + pad),
            min(h, cy + r + pad),
        )

    wheel_boxes = [circle_to_box(rear_c), circle_to_box(front_c)]

    # Sanity filter: each box must be (a) roughly square, (b) reasonable size
    filtered = []
    img_area = w * h
    for (x1, y1, x2, y2) in wheel_boxes:
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        aspect = bw / bh
        area_frac = (bw * bh) / img_area
        if 0.6 <= aspect <= 1.6 and 0.001 <= area_frac <= 0.08:
            filtered.append((x1, y1, x2, y2))

    # Deduplicate
    unique_boxes = []
    for box in filtered:
        is_dup = False
        for ub in unique_boxes:
            ox = max(0, min(box[2], ub[2]) - max(box[0], ub[0]))
            oy = max(0, min(box[3], ub[3]) - max(box[1], ub[1]))
            overlap = ox * oy
            a1 = (box[2] - box[0]) * (box[3] - box[1])
            a2 = (ub[2] - ub[0]) * (ub[3] - ub[1])
            if min(a1, a2) > 0 and overlap / min(a1, a2) > 0.4:
                is_dup = True
                break
        if not is_dup:
            unique_boxes.append(box)

    # Hard cap at 4 — a car has at most 4 visible wheels
    unique_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return unique_boxes[:4]

def generate_sam_masks(image_np, boxes):
    """Use SAM with point prompts to segment just the wheel (not the whole car)"""
    from segment_anything import sam_model_registry, SamPredictor

    sam_path, sam_fname = find_sam_checkpoint()
    if not sam_path:
        raise FileNotFoundError("SAM checkpoint not found. Please download sam_vit_h_4b8939.pth to your Downloads folder.")

    model_type = get_sam_model_type(sam_fname)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading SAM ({model_type}) on {device}...", file=sys.stderr)

    sam = sam_model_registry[model_type](checkpoint=sam_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    predictor.set_image(image_np)

    h, w = image_np.shape[:2]
    combined_mask = np.zeros((h, w), dtype=np.uint8)

    for (x1, y1, x2, y2) in boxes:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        box_w = x2 - x1
        box_h = y2 - y1

        # Positive point: dead center of the wheel
        # Negative points: just outside the wheel area (above/below) to push SAM away from the car body
        positive_points = np.array([[cx, cy]])
        negative_points = np.array([
            [cx, max(0, y1 - int(box_h * 0.4))],   # well above wheel — that's car body
            [cx, min(h - 1, y2 + int(box_h * 0.4))], # well below — that's ground
        ])

        point_coords = np.concatenate([positive_points, negative_points], axis=0)
        point_labels = np.array([1, 0, 0])  # 1 = include, 0 = exclude

        # multimask_output gives 3 masks at different scales — we want the SMALLEST one (just the wheel)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=np.array([x1, y1, x2, y2]),  # box constrains the search area
            multimask_output=True,
        )

        # Filter to only masks that are mostly inside the box and not absurdly large
        box_area = box_w * box_h
        candidates = []
        for m, s in zip(masks, scores):
            mask_area = int(m.sum())
            if mask_area == 0:
                continue
            # Mask must be reasonable size relative to the box
            if mask_area > box_area * 2.5:
                continue
            candidates.append((m, s, mask_area))

        if not candidates:
            print(f"[masker] No valid SAM mask for box ({x1},{y1},{x2},{y2})", file=sys.stderr)
            continue

        # Prefer the mask with the highest score among reasonable-sized candidates
        candidates.sort(key=lambda c: c[1], reverse=True)
        best_mask = candidates[0][0]
        combined_mask = np.logical_or(combined_mask, best_mask).astype(np.uint8)

    return combined_mask

def mask_to_image(mask_np, original_size):
    """Convert numpy mask to RGBA: opaque white where wheel, fully transparent elsewhere.

    The frontend uses 'source-in' compositing to tint the mask orange — that operation
    affects every opaque pixel. If we send back an RGB image with a black background,
    the whole frame gets tinted. RGBA with alpha=mask leaves the non-wheel area
    transparent so only the wheels are highlighted."""
    h_m, w_m = mask_np.shape
    alpha = (mask_np * 255).astype(np.uint8)
    rgba = np.zeros((h_m, w_m, 4), dtype=np.uint8)
    rgba[..., 0] = 255   # R
    rgba[..., 1] = 255   # G
    rgba[..., 2] = 255   # B
    rgba[..., 3] = alpha # A — transparent where mask is 0
    img = Image.fromarray(rgba, mode='RGBA')
    img = img.resize(original_size, Image.NEAREST)
    return img

def main():
    # Read base64 image from stdin
    input_data = json.loads(sys.stdin.read())
    image_b64 = input_data["image"]
    
    # Decode image
    image_bytes = base64.b64decode(image_b64.split(",")[1])
    image_pil = Image.open(__import__("io").BytesIO(image_bytes)).convert("RGB")
    original_size = image_pil.size
    image_np = np.array(image_pil)
    
    print(f"Image size: {original_size}", file=sys.stderr)
    
    # Step 1: Detect wheels with YOLO + Hough circles
    print("Detecting wheels...", file=sys.stderr)
    boxes = detect_wheels_yolo(image_np)
    print(f"Found {len(boxes)} wheel region(s): {boxes}", file=sys.stderr)
    
    if not boxes:
        print("No wheels detected", file=sys.stderr)
        sys.exit(1)
    
    # Step 2: Generate precise masks with SAM
    print("Generating SAM masks...", file=sys.stderr)
    mask = generate_sam_masks(image_np, boxes)
    
    # Step 3: Convert to image and encode as base64
    mask_img = mask_to_image(mask, original_size)
    
    import io
    buffer = io.BytesIO()
    mask_img.save(buffer, format="PNG")
    mask_b64 = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    
    # Convert numpy int64 to plain Python ints for JSON serialization
    boxes_serializable = [[int(v) for v in box] for box in boxes]

    # Output result
    print(json.dumps({
        "mask": mask_b64,
        "boxes": boxes_serializable,
        "count": len(boxes_serializable)
    }))

if __name__ == "__main__":
    main()

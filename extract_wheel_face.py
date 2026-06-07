"""
extract_wheel_face.py - SAM-based face extraction for wheels.

Takes any wheel photo and returns a PNG containing ONLY the front face of the
wheel (spokes + rim face), with everything else (tyre, side profile, background,
adjacent wheels) zeroed out.

Uses Segment Anything Model (SAM) with a center-point prompt. SAM returns three
masks at different scales; we score them on:
  - circularity     (wheel faces are circular)
  - centeredness    (face should be centered in the frame)
  - area_sanity     (should be a "wheel-sized" portion of the image)
  - SAM's own score
...and pick the best.

Reads JSON from stdin:
    {"image": "data:image/...;base64,..."}

Outputs JSON to stdout:
    {"result": "data:image/png;base64,...",
     "method": "sam" | "fallback",
     "picked": { circularity, centeredness, area_frac, sam_score, score }}
"""

import sys
import os
import io
import json
import base64
import numpy as np
import cv2
import torch
from PIL import Image


# ---- SAM loader (lazy, cached) ----

_SAM_PREDICTOR = None

def _sam_predictor():
    """Lazy-load SAM and cache the predictor for the lifetime of the process."""
    global _SAM_PREDICTOR
    if _SAM_PREDICTOR is not None:
        return _SAM_PREDICTOR

    from segment_anything import sam_model_registry, SamPredictor

    # Find the checkpoint
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "sam_vit_h_4b8939.pth"),
        os.path.join(here, "sam_vit_l_0b3195.pth"),
        os.path.join(here, "sam_vit_b_01ec64.pth"),
        os.path.expanduser("~/Downloads/sam_vit_h_4b8939.pth"),
    ]
    ckpt = next((p for p in candidates if os.path.exists(p)), None)
    if ckpt is None:
        raise FileNotFoundError(
            "SAM checkpoint not found. Place sam_vit_h_4b8939.pth in the project root."
        )

    if "vit_h" in ckpt:
        model_type = "vit_h"
    elif "vit_l" in ckpt:
        model_type = "vit_l"
    else:
        model_type = "vit_b"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[face] Loading SAM ({model_type}) on {device}...", file=sys.stderr)

    sam = sam_model_registry[model_type](checkpoint=ckpt)
    sam.to(device=device)
    _SAM_PREDICTOR = SamPredictor(sam)
    return _SAM_PREDICTOR


# ---- Background removal (reuses the same rembg model as prep_wheel_smart) ----

def remove_bg(img):
    """Strip the background. Skips if the image already has real transparency."""
    if img.mode == "RGBA":
        a = np.array(img.getchannel("A"))
        if (a < 200).sum() / a.size > 0.05:
            return img.convert("RGBA")
    from rembg import remove, new_session
    print("[face] rembg (isnet-general-use)...", file=sys.stderr)
    return remove(img.convert("RGBA"), session=new_session("isnet-general-use"))


# ---- Mask scoring (which SAM mask is the wheel face?) ----

def largest_connected_component(mask):
    """Return a binary mask containing only the largest connected component.

    Why: SAM sometimes returns fragmented masks (especially on low-contrast
    objects like black wheels) — a bunch of small specks instead of one
    cohesive shape. We want one clean blob, not confetti."""
    m = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    # stats[0] is background — skip it
    sizes = stats[1:, cv2.CC_STAT_AREA]
    if sizes.size == 0:
        return mask.astype(bool)
    largest_label = 1 + int(np.argmax(sizes))
    return (labels == largest_label)


def fragmentation_ratio(mask):
    """Return what fraction of the mask is in the largest connected component.
    1.0 = single cohesive blob. <0.7 = badly fragmented."""
    m = mask.astype(np.uint8)
    total = int(m.sum())
    if total < 1:
        return 0.0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0.0
    sizes = stats[1:, cv2.CC_STAT_AREA]
    if sizes.size == 0:
        return 0.0
    return float(sizes.max()) / float(total)


def score_mask(mask, img_h, img_w, sam_score):
    """Combine geometric + SAM signals into a 'looks like a wheel face' score.

    Bias: we want a SMALLER inner mask (the face), not the largest cohesive blob
    (the whole wheel). So we peak area_sanity at 50% of the frame and penalise
    masks that look like 'the whole image' (>80%) or fragmented confetti."""
    mask_u8 = mask.astype(np.uint8)
    area = int(mask_u8.sum())
    if area < 200:
        return None

    # Fragmentation check: a healthy wheel face is ONE cohesive blob.
    # Reject masks where the largest component is less than 70% of total —
    # that's the "confetti" case we saw on black wheels.
    frag = fragmentation_ratio(mask)
    if frag < 0.7:
        return None  # too fragmented, skip this candidate

    # Centroid
    ys, xs = np.where(mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    img_cx, img_cy = img_w / 2.0, img_h / 2.0

    # Distance from image centre, normalised by short side
    short = min(img_h, img_w)
    centeredness = max(0.0, 1.0 - (np.hypot(cx - img_cx, cy - img_cy) / short))

    # Area as a fraction of frame. Peak relaxed to 0.50 (was 0.35 — too tight).
    # Still penalize masks > 0.8 (whole frame) which are definitely wrong.
    area_frac = area / float(img_h * img_w)
    if area_frac > 0.85:
        area_sanity = 0.0
    elif area_frac < 0.05:
        area_sanity = 0.0
    else:
        # Wider, gentler curve around 0.50
        area_sanity = 1.0 - min(1.0, abs(area_frac - 0.50) * 2.0)

    # Circularity from contour
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 0.0
    if cnts:
        cnt = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(cnt, True)
        if peri > 0:
            circularity = float(4 * np.pi * area / (peri * peri))

    score = (
        circularity * 0.35 +
        centeredness * 0.25 +
        area_sanity * 0.30 +
        float(sam_score) * 0.10
    )
    return {
        "circularity": round(circularity, 3),
        "centeredness": round(centeredness, 3),
        "area_frac": round(area_frac, 4),
        "frag_ratio": round(frag, 3),
        "sam_score": round(float(sam_score), 3),
        "score": round(score, 4),
    }


def pick_best_mask(masks, scores, img_h, img_w):
    """Score each SAM mask and pick the one most likely to be the wheel face."""
    best_idx = -1
    best_score = -1.0
    best_info = None
    for i, (m, s) in enumerate(zip(masks, scores)):
        info = score_mask(m, img_h, img_w, s)
        if info is None:
            continue
        if info["score"] > best_score:
            best_score = info["score"]
            best_idx = i
            best_info = info
    return best_idx, best_info


# ---- SAM-driven face extraction ----

def extract_face_with_sam(rgba_img):
    """Run SAM with multi-point prompting to isolate just the wheel face.

    Key strategy: a single centre point gives us the whole wheel. To force SAM
    to return ONLY the face, we add a *ring of negative points* placed at ~92%
    of the visible bbox radius — telling SAM 'don't include anything out here'.
    This pushes the returned mask inward to the face only.

    Returns (face_mask, debug_info) or (None, None) on failure.
    """
    arr = np.array(rgba_img.convert("RGBA"))
    h, w = arr.shape[:2]
    rgb = arr[..., :3]
    alpha = arr[..., 3]

    visible = alpha > 40
    if visible.sum() < 200:
        return None, None

    # Visible-content bbox
    ys, xs = np.where(visible)
    bbox_x1, bbox_y1 = int(xs.min()), int(ys.min())
    bbox_x2, bbox_y2 = int(xs.max()), int(ys.max())
    bbox_w = bbox_x2 - bbox_x1
    bbox_h = bbox_y2 - bbox_y1
    cx = (bbox_x1 + bbox_x2) // 2
    cy = (bbox_y1 + bbox_y2) // 2
    inner_r = min(bbox_w, bbox_h) / 2.0

    print(f"[face] visible bbox=({bbox_x1},{bbox_y1})-({bbox_x2},{bbox_y2}) "
          f"r={inner_r:.0f}px centre=({cx},{cy})", file=sys.stderr)

    predictor = _sam_predictor()
    predictor.set_image(rgb)

    # --- POSITIVE cluster: 5 points right around the centre (wheel hub) ---
    # Tells SAM: "the thing I want is here, in the middle"
    nudge = max(4, int(inner_r * 0.15))
    positive_points = [
        [cx, cy],
        [cx - nudge, cy],
        [cx + nudge, cy],
        [cx, cy - nudge],
        [cx, cy + nudge],
    ]

    # --- NEGATIVE ring: 8 points JUST OUTSIDE the visible radius ---
    # Previously at 0.92 — too aggressive, cut into the face on dark wheels
    # where rim/tyre have similar intensity. At 1.05 the negatives sit clearly
    # outside the wheel so SAM keeps the full face but doesn't drift to the bg.
    ring_r = inner_r * 1.05
    negative_points = []
    for i in range(8):
        ang = 2 * np.pi * i / 8.0
        nx = cx + int(np.cos(ang) * ring_r)
        ny = cy + int(np.sin(ang) * ring_r)
        if 0 <= nx < w and 0 <= ny < h:
            negative_points.append([nx, ny])

    # --- NEGATIVE corners: 4 points at frame corners ---
    negative_points.extend([
        [5, 5], [w - 5, 5], [5, h - 5], [w - 5, h - 5],
    ])

    coords = np.array(positive_points + negative_points)
    labels = np.array([1] * len(positive_points) + [0] * len(negative_points))

    # Bounding box prompt at the visible bbox itself (not tighter).
    # Was 0.92 — too tight on dark wheels. 1.0 = exact bbox.
    box_pad = int(inner_r * 1.0)
    box = np.array([cx - box_pad, cy - box_pad, cx + box_pad, cy + box_pad])

    masks, sam_scores, _ = predictor.predict(
        point_coords=coords,
        point_labels=labels,
        box=box,
        multimask_output=True,
    )

    # Log every candidate so we can see what SAM is returning
    print(f"[face] SAM returned {len(masks)} masks:", file=sys.stderr)
    for i, (m, s) in enumerate(zip(masks, sam_scores)):
        a = int(m.sum())
        af = a / float(h * w)
        print(f"[face]   #{i}: area={a} ({af*100:.1f}% of frame) sam_score={float(s):.3f}",
              file=sys.stderr)

    best_idx, info = pick_best_mask(masks, sam_scores, h, w)
    if best_idx < 0:
        print("[face] no good mask candidate — falling back", file=sys.stderr)
        return None, None

    # Clean up: take only the largest connected component (removes any specks).
    clean_mask = largest_connected_component(masks[best_idx])
    chosen_area_frac = int(clean_mask.sum()) / float(h * w)
    print(f"[face] picked mask #{best_idx} (area {chosen_area_frac*100:.1f}%): {info}",
          file=sys.stderr)
    return clean_mask, info


# ---- Output helpers ----

def apply_mask_and_crop(rgba_img, face_mask, padding=8):
    """Zero out alpha outside the face mask, then crop tight + pad to square."""
    arr = np.array(rgba_img.convert("RGBA"))
    h, w = arr.shape[:2]
    new_alpha = (arr[..., 3].astype(np.float32) * face_mask.astype(np.float32)).astype(np.uint8)
    arr[..., 3] = new_alpha

    # Tight crop to non-transparent content
    rows = np.any(new_alpha > 10, axis=1)
    cols = np.any(new_alpha > 10, axis=0)
    if not rows.any() or not cols.any():
        return Image.fromarray(arr, "RGBA")
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    x1 = max(0, int(cmin) - padding)
    y1 = max(0, int(rmin) - padding)
    x2 = min(w, int(cmax) + padding + 1)
    y2 = min(h, int(rmax) + padding + 1)
    cropped = Image.fromarray(arr, "RGBA").crop((x1, y1, x2, y2))

    # Pad to square
    cw, ch = cropped.size
    if cw == ch:
        return cropped
    side = max(cw, ch)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(cropped, ((side - cw) // 2, (side - ch) // 2), cropped)
    return sq


def encode_png_data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def fallback_inscribed_bbox(rgba_img):
    """Used only if SAM is unavailable — soft circular mask via inscribed bbox."""
    print("[face] FALLBACK: SAM unavailable, using inscribed-bbox circle", file=sys.stderr)
    arr = np.array(rgba_img.convert("RGBA"))
    h, w = arr.shape[:2]
    alpha = arr[..., 3]
    rows = np.any(alpha > 30, axis=1)
    cols = np.any(alpha > 30, axis=0)
    if not rows.any():
        return np.zeros((h, w), dtype=bool)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cx = (cmin + cmax) / 2.0
    cy = (rmin + rmax) / 2.0
    r = min(cmax - cmin, rmax - rmin) / 2.0 * 0.95
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r


# ---- Entry point ----

def main():
    data = json.loads(sys.stdin.read())
    raw_url = data["image"]
    raw = base64.b64decode(raw_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    print(f"[face] input: {img.size} {img.mode}", file=sys.stderr)

    # 1. Remove background (or skip if already transparent)
    rgba = remove_bg(img)

    # 2. Try SAM; if it errors out for any reason, fall back to bbox circle
    face_mask = None
    info = None
    method = "sam"
    try:
        face_mask, info = extract_face_with_sam(rgba)
    except Exception as e:
        print(f"[face] SAM failed: {e}", file=sys.stderr)

    if face_mask is None:
        face_mask = fallback_inscribed_bbox(rgba)
        method = "fallback"

    # 3. Apply, crop, square
    result_img = apply_mask_and_crop(rgba, face_mask)

    # 4. Output
    out = {
        "result": encode_png_data_url(result_img),
        "method": method,
        "picked": info,
    }
    print(f"[face] output: {result_img.size}, method={method}", file=sys.stderr)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

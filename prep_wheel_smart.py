"""
prep_wheel_smart.py — Single-image wheel preprocessor for the Studio.

Takes a JPG/PNG of a wheel (possibly with background, possibly with multiple
wheels in the frame, possibly with the wheel viewed at an angle) and returns
a clean transparent PNG containing ONLY the front-facing wheel.

Pipeline:
  1. Background removal via rembg (isnet-general-use model)
  2. Connected-components analysis on the resulting alpha
  3. For each component, score by:
        - circularity   (front-on wheels are round)
        - aspect_ratio  (front-on wheels are ~square in bounding box)
        - size          (favor the main subject over noise)
  4. Keep only the highest-scoring component
  5. Crop tight + pad to square (matches the rest of wheels/catalog/)

Reads JSON from stdin:
    { "image": "data:image/...;base64,..." }

Outputs JSON to stdout:
    { "result": "data:image/png;base64,...",
      "candidates": <int>,
      "picked": { circularity, aspect, area_frac, score } }
"""

import sys
import io
import json
import base64
import numpy as np
from PIL import Image
import cv2


# ---- background removal -----------------------------------------------------

_REMBG_SESSION = None
def _rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        from rembg import new_session
        _REMBG_SESSION = new_session("isnet-general-use")
    return _REMBG_SESSION


def has_real_transparency(img, threshold_ratio=0.05):
    if img.mode != "RGBA":
        return False
    alpha = np.array(img.getchannel("A"))
    return (alpha < 200).sum() / alpha.size > threshold_ratio


def remove_bg_if_needed(img):
    """If the image already has meaningful transparency, leave it alone.
    Otherwise run rembg to isolate the foreground."""
    if has_real_transparency(img):
        print("[smart-prep] image already transparent — skipping rembg", file=sys.stderr)
        return img.convert("RGBA")
    print("[smart-prep] running rembg (isnet-general-use)...", file=sys.stderr)
    from rembg import remove
    return remove(img.convert("RGBA"), session=_rembg_session())


# ---- front-facing wheel detection -------------------------------------------

def score_component(contour, area, bbox, img_area):
    """Rank a connected component on how 'front-facing wheel' it looks.

    Higher score = more likely the face-on wheel we want to keep.
    Returns a dict so callers can inspect why it scored that way."""
    # Force every input to plain Python numbers up front — bbox values come
    # from OpenCV as np.intc which doesn't round-trip through json.dumps.
    x, y, w, h = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    area = float(area)
    img_area = float(img_area)
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter < 1:
        return None

    # Isoperimetric / circularity. 1.0 = perfect circle.
    # Side-on wheels and tyre slices have a much lower value.
    circularity = 4.0 * float(np.pi) * area / (perimeter * perimeter)

    # Aspect of the bbox. Front-on wheels sit in a near-square box.
    aspect = float(min(w, h)) / float(max(w, h))

    # Relative size in the frame. Slight bonus for being the main subject;
    # capped so a huge background blob doesn't dominate.
    area_frac = area / max(1.0, img_area)
    size_bonus = float(np.tanh(area_frac * 6.0))   # saturates near 1 for big

    # Weighted total. Circularity is the strongest signal.
    score = (circularity * 0.55) + (aspect * 0.30) + (size_bonus * 0.15)
    # Force everything to plain Python floats — round() on a numpy scalar
    # leaves it as a numpy type, which then chokes json.dumps later.
    return {
        "circularity": float(round(float(circularity), 3)),
        "aspect": float(round(float(aspect), 3)),
        "area_frac": float(round(float(area_frac), 4)),
        "score": float(round(float(score), 4)),
    }


def isolate_front_wheel(rgba_img, min_area_frac=0.005, padding_ratio=0.04):
    """Find the single front-facing wheel in an rgba image, return a tight
    crop containing only that wheel on a transparent background."""
    arr = np.array(rgba_img.convert("RGBA"))
    h, w = arr.shape[:2]
    img_area = w * h

    alpha = arr[..., 3]
    fg = (alpha > 40).astype(np.uint8)

    # Morphological close — fills tiny gaps in spokes so each wheel becomes
    # one connected component instead of a constellation of fragments.
    kernel = np.ones((5, 5), np.uint8)
    fg_closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_closed, connectivity=8)
    if n_labels <= 1:
        print("[smart-prep] no foreground after bg removal", file=sys.stderr)
        return rgba_img, 0, None

    min_pixel = max(200, int(img_area * min_area_frac))
    candidates = []

    for i in range(1, n_labels):
        x, y, bw, bh, area = stats[i]
        if area < min_pixel:
            continue
        comp_mask = (labels == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        scored = score_component(cnt, area, (x, y, bw, bh), img_area)
        if scored is None:
            continue
        # Cast to plain Python ints — np.intc doesn't survive json.dumps
        scored.update({"bbox": (int(x), int(y), int(bw), int(bh)), "label": int(i)})
        candidates.append(scored)

    if not candidates:
        print("[smart-prep] no candidates above min size", file=sys.stderr)
        return rgba_img, 0, None

    candidates.sort(key=lambda c: c["score"], reverse=True)
    print(f"[smart-prep] {len(candidates)} candidate(s):", file=sys.stderr)
    for c in candidates[:5]:
        print(f"  bbox={c['bbox']}  circ={c['circularity']}  asp={c['aspect']}  "
              f"area_frac={c['area_frac']}  score={c['score']}", file=sys.stderr)

    best = candidates[0]
    x, y, bw, bh = best["bbox"]

    # Wipe everything OUTSIDE the chosen component — set alpha to 0
    keep = (labels == best["label"])
    new_alpha = np.where(keep, alpha, 0).astype(np.uint8)
    arr[..., 3] = new_alpha

    # Crop with a small padding
    pad = max(4, int(max(bw, bh) * padding_ratio))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)
    cropped = Image.fromarray(arr, mode="RGBA").crop((x1, y1, x2, y2))

    return cropped, len(candidates), best


def make_square(rgba_img):
    """Pad the image with transparent pixels to make it square."""
    w, h = rgba_img.size
    if w == h:
        return rgba_img
    side = max(w, h)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba_img, ((side - w) // 2, (side - h) // 2), rgba_img)
    return canvas


def find_face_circle_via_hough(rgba_img):
    """Try to detect the wheel's RIM OUTER EDGE via Hough circle transform.

    Key trick — when a wheel photo includes a visible tyre, Hough finds TWO
    concentric circles: the outer (tyre edge) and the inner (rim edge). We
    want the rim edge so we can crop the tyre out. The strategy:

      1. Find ALL central circles, allowing multiple via small minDist.
      2. If 2+ are roughly concentric and the smallest is < 88% of the
         largest → use the smallest (rim inside tyre).
      3. Otherwise, use the most-central single circle (no tyre present).

    Returns (cx, cy, radius) or None if nothing useful was found.
    """
    arr = np.array(rgba_img.convert("RGBA"))
    h, w = arr.shape[:2]
    alpha = arr[..., 3]

    gray_rgb = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY)
    # Zero out the rembg-removed bg so Hough only sees the wheel
    gray = (gray_rgb * (alpha > 60).astype(np.uint8)).astype(np.uint8)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    short = min(w, h)
    # Wider radius range — catches both inner rim edges and outer tyre edges
    min_r = int(short * 0.18)
    max_r = int(short * 0.55)

    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=int(short * 0.08),    # allow multiple concentric returns
        param1=80, param2=22,         # slightly relaxed for more candidates
        minRadius=min_r, maxRadius=max_r,
    )
    if circles is None or len(circles[0]) == 0:
        return None

    cx_img, cy_img = w / 2.0, h / 2.0

    # Keep circles whose centres are within 18% of image centre — these are
    # the "concentric wheel circles" we care about.
    central = []
    for (cx, cy, r) in circles[0]:
        if cx < 0 or cy < 0 or cx > w or cy > h:
            continue
        d = ((cx - cx_img) ** 2 + (cy - cy_img) ** 2) ** 0.5
        if d > short * 0.18:
            continue
        central.append((float(cx), float(cy), float(r), float(d)))

    if not central:
        return None

    # Multi-circle disambiguation: when two roughly-concentric circles exist
    # and the inner one is materially smaller, prefer the inner (rim inside tyre)
    if len(central) >= 2:
        radii = sorted(central, key=lambda c: c[2])  # ascending by radius
        smallest = radii[0]
        largest = radii[-1]
        if smallest[2] < largest[2] * 0.88:
            print(f"[smart-prep] hough: two concentric circles "
                  f"(rim r={smallest[2]:.0f}, tyre r={largest[2]:.0f}) "
                  f"→ using inner rim", file=sys.stderr)
            return smallest[:3]

    # Otherwise pick the most-central circle (single rim, no tyre)
    central.sort(key=lambda c: c[3])
    chosen = central[0]
    return chosen[:3]


def crop_to_face_circle(rgba_img, inset_ratio=0.02, edge_softness=2.5):
    """Mask the image to a soft circle around the wheel's face.

    Two-tier detection:
      1. Hough circle transform — finds the rim's actual outer edge in the
         pixel data. Most accurate when the rim has clean contrast against
         the tyre or removed background.
      2. Bbox-inscribed circle (fallback) — uses the smaller dimension of
         the non-transparent bbox. Works even when Hough can't find anything.

    Either way the result is a soft-edged circular alpha mask isolating the
    face only — tyre bulges, side profile, stray fragments all get zeroed.
    """
    arr = np.array(rgba_img.convert("RGBA"))
    h_img, w_img = arr.shape[:2]
    alpha = arr[..., 3]

    # Bounding box of existing non-transparent content
    rows = np.any(alpha > 30, axis=1)
    cols = np.any(alpha > 30, axis=0)
    if not rows.any() or not cols.any():
        return rgba_img

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    bbox_w = float(cmax - cmin + 1)
    bbox_h = float(rmax - rmin + 1)
    bbox_cx = (cmin + cmax) / 2.0
    bbox_cy = (rmin + rmax) / 2.0
    inscribed_radius = min(bbox_w, bbox_h) / 2.0 * (1.0 - inset_ratio)

    # Try Hough first — usually tighter and more accurate
    hough = find_face_circle_via_hough(rgba_img)
    if hough is not None:
        cx, cy, radius = hough
        # Sanity: Hough radius shouldn't be wildly bigger than the inscribed one
        if radius > inscribed_radius * 1.15:
            radius = inscribed_radius * 1.05
        # Safety inset — guarantees we're INSIDE any visible tyre edge.
        # 5% on top of the basic inset_ratio. Without this, Hough that finds
        # only the outer (tyre) edge would leave a thin tyre ring in the crop.
        radius *= (1.0 - inset_ratio - 0.05)
        source = "hough"
    else:
        # No Hough match — fall back to inscribed bbox and shrink more
        # aggressively (8% extra) since we have no confidence about what
        # we're looking at.
        cx, cy, radius = bbox_cx, bbox_cy, inscribed_radius * 0.92
        source = "inscribed-bbox"

    # Soft circular alpha — full inside, fades to zero at the edge
    yy, xx = np.mgrid[0:h_img, 0:w_img].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    edge = max(0.5, float(edge_softness))
    circle_alpha = np.clip((radius - dist + edge) / (edge * 2.0), 0.0, 1.0)

    new_alpha = np.clip(alpha.astype(np.float32) * circle_alpha, 0, 255).astype(np.uint8)
    arr[..., 3] = new_alpha

    print(f"[smart-prep] face-circle ({source}): r={radius:.0f}px @ ({cx:.0f},{cy:.0f}) "
          f"(bbox {int(bbox_w)}x{int(bbox_h)})", file=sys.stderr)
    return Image.fromarray(arr, mode="RGBA")


def tight_crop_alpha(rgba_img, padding=2):
    """Re-crop tightly to the visible alpha — used after the circular mask
    knocks transparent regions off the corners."""
    arr = np.array(rgba_img.convert("RGBA"))
    alpha = arr[..., 3]
    rows = np.any(alpha > 5, axis=1)
    cols = np.any(alpha > 5, axis=0)
    if not rows.any() or not cols.any():
        return rgba_img
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    p = padding
    x1 = max(0, cmin - p); y1 = max(0, rmin - p)
    x2 = min(arr.shape[1], cmax + p + 1)
    y2 = min(arr.shape[0], rmax + p + 1)
    return rgba_img.crop((x1, y1, x2, y2))


# ---- entry point ------------------------------------------------------------

def main():
    data = json.loads(sys.stdin.read())
    raw_url = data["image"]
    raw = base64.b64decode(raw_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))

    print(f"[smart-prep] input: {img.size} {img.mode}", file=sys.stderr)

    # 1. Remove background (or skip if already transparent)
    rgba = remove_bg_if_needed(img)

    # 2. Find and keep only the front-facing wheel
    cropped, n_cands, picked = isolate_front_wheel(rgba)

    # 3. Pad to square so it fits the rest of the catalog convention.
    #    No circular face masking — we keep whatever the wheel looks like
    #    from the source photo, just cleaned of background and stray wheels.
    squared = make_square(cropped)

    # 4. Encode and return
    buf = io.BytesIO()
    squared.save(buf, format="PNG", optimize=True)
    result_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    print(f"[smart-prep] output: {squared.size}, candidates={n_cands}", file=sys.stderr)

    # Strip bbox/label from the returned debug info — keep just the score fields
    picked_clean = None
    if picked:
        picked_clean = {k: picked[k] for k in ("circularity", "aspect", "area_frac", "score") if k in picked}

    print(json.dumps({
        "result": result_url,
        "candidates": int(n_cands),
        "picked": picked_clean,
    }))


if __name__ == "__main__":
    main()

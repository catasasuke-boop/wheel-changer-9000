"""
composite_wheel.py — Overlay wheel PNGs onto a bare-hub car image.

Reads JSON from stdin:
    {
      "car_image": "data:image/png;base64,...",
      "wheel_image": "data:image/png;base64,...",
      "normalized": true,
      "positions": [
        {"cx": 0.42, "cy": 0.65, "r": 0.08, "angle": 0, "skew_x": 0.0, "skew_y": 0.0},
        ...
      ]
    }

Outputs JSON to stdout:
    {
      "result": "data:image/png;base64,..."
    }

`positions` contains one entry per wheel slot on the car. Each entry describes
where the wheel should land:
    - cx, cy: center coordinates of the wheel slot
    - r:      visible radius (the wheel is scaled to fit a 2r diameter)
    - angle:  rotation in degrees (clockwise, useful for matching wheel tilt)
    - skew_x, skew_y: optional perspective skew factors (0 = no skew)

If "normalized" is true, cx/cy/r are fractions of the car image dimensions
(cx/r relative to width, cy relative to height). This lets the frontend send
resolution-independent coordinates. If false/absent, they're raw pixels.
"""

import sys
import json
import base64
import io
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageEnhance
import cv2


def decode_image(b64_url):
    """Decode a 'data:image/...;base64,...' URL into a PIL Image."""
    if "," in b64_url:
        b64_url = b64_url.split(",", 1)[1]
    raw = base64.b64decode(b64_url)
    return Image.open(io.BytesIO(raw))


def encode_image(img, fmt="PNG"):
    """Encode a PIL Image as a 'data:image/png;base64,...' URL."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, optimize=True)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def add_drop_shadow(rgba, offset=(0, 4), blur_radius=12, opacity=0.30):
    """Return a new RGBA image with a soft drop shadow behind the wheel.

    Subtle offset (mostly downward) + wider blur + lower opacity = looks like
    the wheel is sitting in the arch rather than floating above it."""
    w, h = rgba.size
    pad = blur_radius * 2 + max(abs(offset[0]), abs(offset[1]))
    canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))

    # Shadow layer: silhouette of the wheel tinted black
    alpha = rgba.getchannel("A")
    shadow = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    shadow_alpha = Image.new("L", (w + pad * 2, h + pad * 2), 0)
    shadow_alpha.paste(alpha, (pad + offset[0], pad + offset[1]))
    shadow_alpha = shadow_alpha.filter(ImageFilter.GaussianBlur(blur_radius))
    shadow_arr = np.array(shadow_alpha)
    shadow_arr = (shadow_arr * opacity).astype(np.uint8)
    shadow = Image.merge("RGBA", [
        Image.new("L", shadow_alpha.size, 0),
        Image.new("L", shadow_alpha.size, 0),
        Image.new("L", shadow_alpha.size, 0),
        Image.fromarray(shadow_arr),
    ])

    canvas.alpha_composite(shadow)
    canvas.alpha_composite(rgba, (pad, pad))
    return canvas, pad


def transform_wheel(wheel_rgba, target_w, target_h, angle_deg=0.0, feather=2.5):
    """Scale a wheel to a target width/height (ellipse-aware), optionally rotate,
    and feather the alpha edges so the wheel doesn't look like a hard-cut paste.

    The catalog wheels are square PNGs with sharp rembg-cut alpha. A small
    Gaussian blur on the alpha channel makes the edges fade naturally into the
    wheel arch instead of showing a crisp silhouette outline."""
    target_w = max(1, int(target_w))
    target_h = max(1, int(target_h))
    wheel = wheel_rgba.resize((target_w, target_h), Image.LANCZOS)

    # Rotate around the wheel center
    if abs(angle_deg) > 0.01:
        wheel = wheel.rotate(angle_deg, resample=Image.BICUBIC, expand=True)

    # Feather the alpha edge — proportional to wheel size so it scales correctly
    if feather > 0:
        scaled_feather = max(1.0, feather * (max(target_w, target_h) / 200.0))
        r, g, b, a = wheel.split()
        a = a.filter(ImageFilter.GaussianBlur(scaled_feather))
        wheel = Image.merge("RGBA", (r, g, b, a))

    return wheel


# ======================================================================
# Smart compositing helpers — used by smart_composite_wheels below
# ======================================================================

def sample_arch_color(car_arr, cx, cy, rx, ry, ring_factor=1.6):
    """Sample the median colour in an annular region around the wheel slot.

    Used to figure out the scene's local tint so we can colour-match the wheel.
    We sample a ring (donut) around the wheel rather than a square so we don't
    catch ground/sky pixels far from the actual arch."""
    h, w = car_arr.shape[:2]
    rx = max(2.0, rx); ry = max(2.0, ry)
    outer_rx = rx * ring_factor
    outer_ry = ry * ring_factor

    # Build a ring mask
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx - cx) / outer_rx
    dy = (yy - cy) / outer_ry
    in_outer = (dx * dx + dy * dy) <= 1.0
    dx_inner = (xx - cx) / rx
    dy_inner = (yy - cy) / ry
    in_inner = (dx_inner * dx_inner + dy_inner * dy_inner) <= 1.0
    ring = in_outer & ~in_inner
    if ring.sum() < 50:
        # Fall back to a square crop if the ring lands off-frame
        x1 = max(0, int(cx - rx)); y1 = max(0, int(cy - ry))
        x2 = min(w, int(cx + rx)); y2 = min(h, int(cy + ry))
        sample = car_arr[y1:y2, x1:x2].reshape(-1, 3)
    else:
        sample = car_arr[ring]
    median = np.median(sample, axis=0)
    return tuple(int(v) for v in median[:3])


def color_match_wheel(wheel_rgba, scene_color, strength=0.35, desaturate=0.15):
    """Tint the wheel toward the scene colour and slightly desaturate.

    Product photos of wheels are usually shot under neutral studio light with
    high saturation. To plant one into a scene photo it needs:
      - colour cast pulled toward the scene's dominant tone
      - a touch less saturation so it doesn't look like a sticker"""
    arr = np.array(wheel_rgba).astype(np.float32)
    rgb = arr[..., :3]
    a = arr[..., 3:]

    sr, sg, sb = [c / 128.0 for c in scene_color]
    # Soft multiplicative tint
    rgb[..., 0] *= (1.0 - strength) + strength * sr
    rgb[..., 1] *= (1.0 - strength) + strength * sg
    rgb[..., 2] *= (1.0 - strength) + strength * sb

    # Desaturate slightly
    if desaturate > 0:
        gray = rgb.mean(axis=2, keepdims=True)
        rgb = rgb * (1.0 - desaturate) + gray * desaturate

    arr[..., :3] = np.clip(rgb, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def detect_light_direction(car_arr, cx, cy, rx, ry, ring_factor=1.8):
    """Estimate the direction the dominant light is coming FROM, by sampling
    brightness in 8 sectors around the wheel slot. The brightest sector is
    most likely where the light source is (sky / sun side of the car).

    Returns: (lx, ly, strength) where:
        - (lx, ly) is a unit vector in image coords pointing TOWARD the light
          (lx positive = light from the right, ly negative = light from above)
        - strength is a 0..1 measure of how directional the lighting is
          (brightest sector vs darkest sector, normalized)
    """
    h, w = car_arr.shape[:2]
    gray = cv2.cvtColor(car_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)

    sample_dist = max(rx, ry) * ring_factor
    sample_r = max(6, int(min(rx, ry) * 0.35))

    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    brightnesses = []
    for ang in angles:
        sx = int(cx + np.cos(ang) * sample_dist)
        sy = int(cy + np.sin(ang) * sample_dist)
        x1 = max(0, sx - sample_r); y1 = max(0, sy - sample_r)
        x2 = min(w, sx + sample_r); y2 = min(h, sy + sample_r)
        if x2 - x1 < 4 or y2 - y1 < 4:
            brightnesses.append(np.nan)
        else:
            brightnesses.append(gray[y1:y2, x1:x2].mean())

    arr = np.array(brightnesses, dtype=np.float32)
    if np.all(np.isnan(arr)):
        return (0.0, -1.0, 0.0)  # default: assume light from above
    # Replace NaNs with mean so they don't dominate
    arr = np.where(np.isnan(arr), np.nanmean(arr), arr)

    # Weighted-average direction vector pointing toward brighter sectors
    weights = arr - arr.min()
    if weights.sum() < 1e-6:
        return (0.0, -1.0, 0.0)
    weights = weights / weights.sum()
    vx = np.sum(np.cos(angles) * weights)
    vy = np.sum(np.sin(angles) * weights)
    mag = float(np.hypot(vx, vy))
    if mag < 1e-3:
        # No strong directional preference — assume above
        return (0.0, -1.0, 0.0)
    strength = float(np.clip((arr.max() - arr.min()) / 80.0, 0.0, 1.0))
    return (vx / mag, vy / mag, strength)


def apply_directional_lighting(wheel_rgba, light_dir, strength=0.25):
    """Apply a smooth brightness gradient across the wheel, light → dark
    along the direction OPPOSITE to the detected light source.

    Pixels facing the light are brightened, pixels facing away are darkened —
    same principle as a Lambertian shaded sphere, applied as a 2D gradient
    since the wheel image itself is 2D."""
    lx, ly, dir_strength = light_dir if len(light_dir) == 3 else (light_dir[0], light_dir[1], 1.0)
    effective = strength * dir_strength
    if effective < 0.02:
        return wheel_rgba

    arr = np.array(wheel_rgba).astype(np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Normalize so center = 0, edges = ±1
    nx = (xx - w / 2.0) / (w / 2.0)
    ny = (yy - h / 2.0) / (h / 2.0)
    # Dot with the light direction — high where the surface faces the light
    dot = nx * lx + ny * ly
    # Soft-clip to [-1, 1] then convert to brightness multiplier
    dot = np.clip(dot, -1.0, 1.0)
    factor = 1.0 + dot * effective  # range: 1-effective .. 1+effective

    arr[..., 0] *= factor
    arr[..., 1] *= factor
    arr[..., 2] *= factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def match_local_brightness(wheel_rgba, car_arr, cx, cy, rx, ry,
                           strength=0.30, max_shift=1.3):
    """Scale the wheel's overall brightness toward the surrounding scene's
    average brightness. Stops the wheel from looking like a studio cutout
    when the scene is dim, or like a flat dark blob when the scene is bright."""
    arr = np.array(wheel_rgba).astype(np.float32)
    a = arr[..., 3]
    mask = a > 50
    if mask.sum() < 100:
        return wheel_rgba

    rgb = arr[..., :3]
    wheel_brightness = float(rgb[mask].mean())
    if wheel_brightness < 1:
        return wheel_rgba

    # Scene brightness: sample a generous ring around the wheel
    h, w = car_arr.shape[:2]
    gray_car = cv2.cvtColor(car_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    inner = ((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2 <= 1.0
    outer = ((xx - cx) / max(rx * 2.0, 1)) ** 2 + ((yy - cy) / max(ry * 2.0, 1)) ** 2 <= 1.0
    ring = outer & ~inner
    if ring.sum() < 80:
        return wheel_rgba
    scene_brightness = float(gray_car[ring].mean())

    target = wheel_brightness * (1.0 - strength) + scene_brightness * strength
    factor = target / wheel_brightness
    factor = float(np.clip(factor, 2.0 - max_shift, max_shift))
    arr[..., :3] *= factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def add_arch_shadow(wheel_rgba, strength=0.30, gradient_height=0.55):
    """Darken the top portion of the wheel — simulates the arch occluding light."""
    arr = np.array(wheel_rgba).astype(np.float32)
    h, w = arr.shape[:2]
    grad_pixels = max(1, int(h * gradient_height))
    grad = np.zeros(h, dtype=np.float32)
    # Smooth (cosine) ease from full strength at top to 0 at gradient_height
    for y in range(grad_pixels):
        t = y / grad_pixels
        grad[y] = (0.5 + 0.5 * np.cos(t * np.pi))  # 1 -> 0
    darken = grad[:, None, None] * strength
    arr[..., :3] *= (1.0 - darken)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def render_tire_ring(rim_pil, outer_w, outer_h, tire_ratio=0.18,
                     tire_color=(18, 16, 18), feather_outer=2.0):
    """Build a wheel+tire composite — black tire ellipse with the rim inset.

    The catalog wheels are rim-only product shots. To make them look mounted
    we draw a dark tyre ellipse to the target outer size and inset the rim by
    `tire_ratio` of the radius. The tyre ring gives the visual mass and ground
    contact that a bare rim is missing."""
    outer_w = max(2, int(outer_w))
    outer_h = max(2, int(outer_h))

    canvas = Image.new("RGBA", (outer_w, outer_h), (0, 0, 0, 0))
    # Use a higher-res buffer so the ellipse edge is clean
    SS = 2  # supersample factor
    big = Image.new("RGBA", (outer_w * SS, outer_h * SS), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    # Outer tyre ellipse (slightly varying tones for depth)
    draw.ellipse([0, 0, outer_w * SS - 1, outer_h * SS - 1],
                 fill=tire_color + (255,))
    # Inner subtle highlight ring
    inset_px = int(min(outer_w, outer_h) * SS * 0.04)
    draw.ellipse([inset_px, inset_px,
                  outer_w * SS - 1 - inset_px, outer_h * SS - 1 - inset_px],
                 outline=(35, 32, 35, 255), width=max(1, SS))
    canvas = big.resize((outer_w, outer_h), Image.LANCZOS)

    # Soft feather the outer tyre edge
    if feather_outer > 0:
        r, g, b, a = canvas.split()
        a = a.filter(ImageFilter.GaussianBlur(feather_outer))
        canvas = Image.merge("RGBA", (r, g, b, a))

    # Inset and paste the rim
    inner_w = int(outer_w * (1.0 - tire_ratio))
    inner_h = int(outer_h * (1.0 - tire_ratio))
    if inner_w < 4 or inner_h < 4:
        return canvas  # too tiny to add rim — just tyre
    rim = rim_pil.resize((inner_w, inner_h), Image.LANCZOS)
    canvas.alpha_composite(rim, ((outer_w - inner_w) // 2, (outer_h - inner_h) // 2))
    return canvas


def hide_original_wheels(car_img, mask_img, blur=12, darken=0.30, feather=10):
    """Blur + darken the masked area on the car BEFORE pasting new wheels.

    Why: the new wheel composite might not fully cover the original wheel —
    factory spokes or rim edges peek out around the new wheel's silhouette,
    making the result look glitchy. Pre-darkening + blurring the masked area
    turns the original wheel into a soft dark blob, so any uncovered edges
    read as 'arch shadow' rather than 'old wheel poking through'.

    Args:
        car_img: PIL Image of the car (will be modified)
        mask_img: PIL Image with white = original wheel area
        blur: Gaussian blur radius for the original wheel (smudges spoke detail)
        darken: brightness multiplier inside the mask (0..1, lower = darker)
        feather: edge-softness so the dark patch fades into the body
    """
    if mask_img is None:
        return car_img

    car = car_img.convert("RGBA")
    img_w, img_h = car.size

    mask_l = mask_img.convert("L").resize((img_w, img_h), Image.BILINEAR)
    mask_arr = np.array(mask_l).astype(np.float32) / 255.0
    # Feather the mask edges so the patch blends smoothly into the car body
    if feather > 0:
        k = max(3, feather * 2 + 1)
        mask_arr = cv2.GaussianBlur(mask_arr, (k, k), max(1.0, feather / 3.0))

    car_arr = np.array(car)
    rgb = car_arr[..., :3].astype(np.float32)

    # Blur the RGB of the masked area to wipe out the original spoke detail
    if blur > 0:
        k = max(3, blur * 2 + 1)
        blurred = cv2.GaussianBlur(car_arr[..., :3], (k, k), max(1.0, blur / 3.0))
    else:
        blurred = car_arr[..., :3]

    # Darken it
    darkened = (blurred.astype(np.float32) * darken)

    # Blend: where mask=1 we use darkened, where mask=0 we keep original rgb
    m = mask_arr[..., None]
    out_rgb = rgb * (1.0 - m) + darkened * m

    car_arr[..., :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(car_arr, mode="RGBA")


def apply_disc_perspective(rgba_img, strength=0.10):
    """Apply a subtle vertical perspective taper to simulate a tilted disc.

    Reads the input image as the wheel's projected face. Squeezes the TOP edge
    horizontally by `strength` (e.g. 0.10 = 10% inset on each side at the top),
    leaving the BOTTOM at full width. The result is a trapezoid that reads as
    "wheel tilted away from camera at the top" — the most common car-shot
    perspective (camera roughly level, looking slightly down).

    For face-on wheels (square bbox) the calling code uses strength=0, which
    short-circuits this transform and returns the input unchanged.
    """
    if strength <= 0.01:
        return rgba_img

    arr = np.array(rgba_img.convert("RGBA"))
    h, w = arr.shape[:2]
    if w < 8 or h < 8:
        return rgba_img

    skew_px = int(w * strength * 0.5)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array([
        [skew_px,         0],          # top-left compressed inward
        [w - 1 - skew_px, 0],          # top-right compressed inward
        [w - 1,           h - 1],      # bottom-right unchanged
        [0,               h - 1],      # bottom-left unchanged
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        arr, M, (w, h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return Image.fromarray(warped, mode="RGBA")


def render_contact_shadow(size, cx, cy, rx, ry, opacity=0.35, blur=14):
    """A flat oval shadow on the ground beneath the wheel."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    sx = rx * 0.92
    sy = ry * 0.18  # very flat
    scy = cy + ry * 0.82
    draw = ImageDraw.Draw(layer)
    draw.ellipse([cx - sx, scy - sy, cx + sx, scy + sy],
                 fill=(0, 0, 0, int(255 * opacity)))
    return layer.filter(ImageFilter.GaussianBlur(blur))


def smart_composite_wheels(car_img, wheel_img, positions, normalized=True,
                           with_tire=True, tire_ratio=0.18,
                           tire_color=(18, 16, 18),
                           wheel_scale=1.0,
                           with_color_match=True, color_match_strength=0.35,
                           with_brightness_match=True, brightness_match_strength=0.30,
                           with_directional_light=True, directional_light_strength=0.28,
                           with_perspective=True, perspective_strength_max=0.18,
                           with_arch_shadow=True, arch_shadow_strength=0.30,
                           with_contact_shadow=True, contact_shadow_opacity=0.30,
                           feather=2.0):
    """Polished deterministic wheel compositor — the production path.

    Builds 3 layers in order:
      1. CAR     — original photo (already in place)
      2. SHADOW  — contact shadows under each wheel (multiply-darkens the
                   ground/body where the tyre would meet it)
      3. WHEELS  — for each slot: a tyre+rim composite with arch shadow,
                   colour-matched to the local scene tint, feathered

    Why this looks more "mounted" than a raw paste:
      - The tyre ring gives the rim a visual base and ground contact
      - Colour matching pulls the studio-lit wheel into the scene's tone
      - The arch shadow on the upper half mimics real occlusion
      - The contact shadow grounds it instead of letting it float
      - Edge feathering kills the rembg-cut silhouette
    """
    car = car_img.convert("RGBA")
    wheel = wheel_img.convert("RGBA")
    img_w, img_h = car.size
    car_arr_rgb = np.array(car.convert("RGB"))

    shadow_layer = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    wheels_layer = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))

    for pos in positions:
        r = pos.get("r")
        rx = pos.get("rx", r); ry = pos.get("ry", r)
        # Rotation derived from the fitted ellipse of the mask blob — captures
        # the wheel's apparent tilt in the photo (camber / 3-D-ish perspective).
        rot_deg = float(pos.get("angle", 0.0))

        if normalized:
            cx = float(pos["cx"]) * img_w
            cy = float(pos["cy"]) * img_h
            rx_px = float(rx) * img_w
            ry_px = float(ry) * img_h
        else:
            cx = float(pos["cx"]); cy = float(pos["cy"])
            rx_px = float(rx); ry_px = float(ry)

        # 1. Contact shadow on the ground (uses position only, not rotation)
        if with_contact_shadow:
            sh = render_contact_shadow((img_w, img_h), cx, cy, rx_px, ry_px,
                                       opacity=contact_shadow_opacity)
            shadow_layer = Image.alpha_composite(shadow_layer, sh)

        # 2. Build the wheel+tyre composite (axis-aligned, will rotate next).
        # wheel_scale lets the user nudge the wheel up/down a few percent for
        # the 12-19" size selector (combined with tire_ratio for the realistic
        # plus-sizing effect).
        outer_w = rx_px * 2 * wheel_scale
        outer_h = ry_px * 2 * wheel_scale
        if with_tire:
            piece = render_tire_ring(wheel, outer_w, outer_h, tire_ratio, tire_color)
        else:
            piece = wheel.resize((max(2, int(outer_w)), max(2, int(outer_h))),
                                 Image.LANCZOS)

        # 2b. Apply perspective rotation from the mask ellipse.
        # PIL rotates CCW; OpenCV's fitEllipse angle is image-clockwise, so we
        # negate. expand=True grows the canvas so we don't crop the corners.
        if abs(rot_deg) > 0.5:
            piece = piece.rotate(-rot_deg, resample=Image.BICUBIC, expand=True)

        # 2c. Tilted-disc perspective warp.
        # The mask's bbox aspect tells us how foreshortened the wheel is in
        # the photo. The more foreshortened (ry < rx), the more the camera is
        # looking at a tilted disc rather than a face-on circle — so apply a
        # proportional vertical taper. For a square (face-on) mask this is
        # ~0 strength and skips entirely.
        if with_perspective and outer_w > 0 and outer_h > 0:
            shorter = min(outer_w, outer_h)
            longer  = max(outer_w, outer_h)
            squash  = 1.0 - (shorter / longer)              # 0 = round, 1 = line
            persp_strength = min(perspective_strength_max, squash * 0.45)
            if persp_strength > 0.015:
                piece = apply_disc_perspective(piece, persp_strength)

        # 3. Feather the silhouette
        if feather > 0:
            scaled = max(1.0, feather * (max(outer_w, outer_h) / 200.0))
            r_, g_, b_, a_ = piece.split()
            a_ = a_.filter(ImageFilter.GaussianBlur(scaled))
            piece = Image.merge("RGBA", (r_, g_, b_, a_))

        # 4. Colour-match to the local scene
        if with_color_match:
            scene_color = sample_arch_color(car_arr_rgb, cx, cy, rx_px, ry_px)
            piece = color_match_wheel(piece, scene_color,
                                      strength=color_match_strength)

        # 5. Match overall brightness to surrounding scene (exposure correction)
        if with_brightness_match:
            piece = match_local_brightness(piece, car_arr_rgb, cx, cy, rx_px, ry_px,
                                           strength=brightness_match_strength)

        # 6. Apply directional lighting based on detected scene light direction
        if with_directional_light:
            light_dir = detect_light_direction(car_arr_rgb, cx, cy, rx_px, ry_px)
            piece = apply_directional_lighting(piece, light_dir,
                                               strength=directional_light_strength)

        # 7. Arch shadow (darken top portion — fender occlusion)
        if with_arch_shadow:
            piece = add_arch_shadow(piece, strength=arch_shadow_strength)

        # 6. Paste onto the wheels layer
        pw, ph = piece.size
        wheels_layer.alpha_composite(piece, (int(cx - pw / 2), int(cy - ph / 2)))

    # Final stack: car -> shadows -> wheels
    out = Image.alpha_composite(car, shadow_layer)
    out = Image.alpha_composite(out, wheels_layer)
    return out


# ======================================================================
# Legacy compositor (kept for backwards-compat with /api/compose)
# ======================================================================


def composite_wheels(car_img, wheel_img, positions, with_shadow=True,
                     normalized=False, mask_img=None):
    """Overlay wheel images onto the car, clipped to the wheel-arch mask.

    All wheels are composited onto a separate transparent layer first. If a
    mask is provided, that layer's alpha is multiplied by the (softened) mask
    so the wheel only shows inside the arch opening — the car body naturally
    occludes anything outside it. This is what makes the wheel sit *in* the
    arch instead of pasted on top of the fender."""
    car = car_img.convert("RGBA")
    wheel = wheel_img.convert("RGBA")
    img_w, img_h = car.size

    # Separate layer for all wheels + their shadows
    wheels_layer = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))

    for pos in positions:
        # rx/ry are the wheel's horizontal/vertical radii. Fall back to a
        # circular "r" if rx/ry aren't provided.
        r = pos.get("r")
        rx = pos.get("rx", r)
        ry = pos.get("ry", r)

        if normalized:
            cx = int(float(pos["cx"]) * img_w)
            cy = int(float(pos["cy"]) * img_h)
            rx_px = float(rx) * img_w
            ry_px = float(ry) * img_h
        else:
            cx = int(pos["cx"])
            cy = int(pos["cy"])
            rx_px = float(rx)
            ry_px = float(ry)

        angle = float(pos.get("angle", 0))

        sized_wheel = transform_wheel(wheel, rx_px * 2, ry_px * 2, angle)

        if with_shadow:
            sized_wheel, pad = add_drop_shadow(sized_wheel)

        sw, sh = sized_wheel.size
        paste_x = cx - sw // 2
        paste_y = cy - sh // 2
        wheels_layer.alpha_composite(sized_wheel, (paste_x, paste_y))

    # Clip the wheels layer to the wheel-arch mask
    if mask_img is not None:
        mask_l = mask_img.convert("L").resize((img_w, img_h), Image.BILINEAR)
        # Soften the mask edge slightly so the wheel fades into the arch
        # instead of showing a hard cut-off line
        mask_l = mask_l.filter(ImageFilter.GaussianBlur(2.5))
        mask_arr = np.array(mask_l).astype(np.float32) / 255.0

        layer_arr = np.array(wheels_layer)
        layer_arr[..., 3] = (layer_arr[..., 3].astype(np.float32) * mask_arr).astype(np.uint8)
        wheels_layer = Image.fromarray(layer_arr, "RGBA")
        print("Clipped wheels to arch mask", file=sys.stderr)

    car.alpha_composite(wheels_layer)
    return car


def auto_positions_from_mask(mask_img, target_size):
    """Find wheel positions from a painted mask by connected-components analysis.

    For each connected blob:
      - centre + bbox-aligned half-axes → cx, cy, rx, ry  (foreshortening)
      - fitted rotated ellipse          → angle           (camber / tilt)

    Returns positions in NORMALIZED coords:
      cx, rx normalized to image width
      cy, ry normalized to image height
      angle in degrees (rotation needed to align an upright wheel with the mask)
    """
    w, h = target_size
    mask = mask_img.convert("L").resize((w, h), Image.NEAREST)
    mask_np = (np.array(mask) > 128).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_np, connectivity=8)

    positions = []
    min_area = (w * h) * 0.0005  # ignore noise <0.05% of frame
    for i in range(1, n_labels):  # skip background (label 0)
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue

        # Fit a rotated ellipse to the blob to recover the rotation angle.
        # Only meaningful if the blob is reasonably elongated — for near-circular
        # masks the ellipse angle is unstable, so we clamp it to 0.
        angle_deg = 0.0
        comp_mask = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            if len(cnt) >= 5:
                try:
                    (_, _), (axis1, axis2), e_ang = cv2.fitEllipse(cnt)
                    major = max(axis1, axis2)
                    minor = min(axis1, axis2)
                    if major > 0:
                        eccentricity = 1.0 - (minor / major)
                        # Only honour the angle if the ellipse is clearly elongated.
                        # Below ~12% eccentricity the angle is basically random noise.
                        if eccentricity > 0.12:
                            # OpenCV returns angle of the FIRST axis. Convert to a small
                            # "tilt away from upright" value in the range [-90, 90].
                            a = float(e_ang)
                            if a > 90.0:
                                a -= 180.0
                            # Cap at ±35° — typical wheel rotations are tiny;
                            # huge values usually come from noisy mask edges.
                            angle_deg = max(-35.0, min(35.0, a))
                except cv2.error:
                    pass

        cx_n = (x + bw / 2) / w
        cy_n = (y + bh / 2) / h
        rx_n = (bw / 2) / w
        ry_n = (bh / 2) / h
        positions.append({
            "cx": float(cx_n), "cy": float(cy_n),
            "rx": float(rx_n), "ry": float(ry_n),
            "angle": float(angle_deg),
        })

    # Sort left-to-right (deterministic ordering)
    positions.sort(key=lambda p: p["cx"])
    return positions


def main():
    raw = sys.stdin.read()
    data = json.loads(raw)

    car = decode_image(data["car_image"])
    wheel = decode_image(data["wheel_image"])
    with_shadow = data.get("shadow", True)
    normalized = data.get("normalized", False)

    mask_img = None
    if data.get("mask_image"):
        mask_img = decode_image(data["mask_image"])

    # If `auto_from_mask` is true (or no explicit positions), derive positions
    # from the connected components of the painted mask.
    auto_from_mask = data.get("auto_from_mask", False)
    positions = data.get("positions", [])
    if (auto_from_mask or not positions) and mask_img is not None:
        positions = auto_positions_from_mask(mask_img, car.size)
        normalized = True
        print(f"Auto-derived {len(positions)} wheel position(s) from mask",
              file=sys.stderr)

    if not positions:
        print(json.dumps({"error": "No wheel positions provided and no mask to derive them from"}))
        sys.exit(1)

    # Mode select:
    #   - smart=True  (default for auto_from_mask flow): polished compositor with
    #     tyre ring, colour match, arch + contact shadows. This is the production
    #     render path for /api/render.
    #   - smart=False (legacy): used by /api/compose for the simple paste path.
    use_smart = bool(data.get("smart", auto_from_mask))

    if use_smart:
        # Hide the original wheels first so they don't peek around the new wheel's
        # silhouette. Blurs + darkens the masked area into an indistinct dark patch
        # that the new wheel covers. Off by default for non-mask flows; on by
        # default when we have a mask (which is the auto-from-mask render path).
        if mask_img is not None and bool(data.get("with_hide_original", True)):
            car = hide_original_wheels(
                car, mask_img,
                blur=int(data.get("hide_blur", 12)),
                darken=float(data.get("hide_darken", 0.30)),
                feather=int(data.get("hide_feather", 10)),
            )
            print("  Hid original wheel area (blur+darken under mask)", file=sys.stderr)

        print(f"Smart-compositing {len(positions)} wheel(s) (tyre, colour-match, shadows)...",
              file=sys.stderr)
        result = smart_composite_wheels(
            car, wheel, positions, normalized=normalized,
            with_tire=bool(data.get("with_tire", True)),
            tire_ratio=float(data.get("tire_ratio", 0.18)),
            tire_color=tuple(data.get("tire_color", (18, 16, 18))),
            wheel_scale=float(data.get("wheel_scale", 1.0)),
            with_color_match=bool(data.get("with_color_match", True)),
            color_match_strength=float(data.get("color_match_strength", 0.35)),
            with_brightness_match=bool(data.get("with_brightness_match", True)),
            brightness_match_strength=float(data.get("brightness_match_strength", 0.30)),
            with_directional_light=bool(data.get("with_directional_light", True)),
            directional_light_strength=float(data.get("directional_light_strength", 0.28)),
            with_perspective=bool(data.get("with_perspective", True)),
            perspective_strength_max=float(data.get("perspective_strength_max", 0.18)),
            with_arch_shadow=bool(data.get("with_arch_shadow", True)),
            arch_shadow_strength=float(data.get("arch_shadow_strength", 0.30)),
            with_contact_shadow=bool(data.get("with_contact_shadow", True)),
            contact_shadow_opacity=float(data.get("contact_shadow_opacity", 0.30)),
            feather=float(data.get("feather", 2.0)),
        )
    else:
        print(f"Legacy-compositing {len(positions)} wheel(s) (normalized={normalized}, "
              f"clip_to_mask={mask_img is not None and not auto_from_mask})...",
              file=sys.stderr)
        clip_mask = mask_img if not auto_from_mask else None
        result = composite_wheels(car, wheel, positions, with_shadow=with_shadow,
                                  normalized=normalized, mask_img=clip_mask)

    # Cap output to SDXL-friendly size to avoid VRAM blowup downstream.
    # SDXL is trained at 1024 — sending a 4000px phone photo would 9× the
    # activations and crash ComfyUI on a 16GB card.
    MAX_DIM = int(data.get("max_dim", 1024))
    rw, rh = result.size
    final_size = (rw, rh)
    if max(rw, rh) > MAX_DIM:
        scale = MAX_DIM / max(rw, rh)
        new_size = (int(rw * scale), int(rh * scale))
        # Round to multiple of 8 (SDXL requires this for clean VAE encoding)
        new_size = (new_size[0] - new_size[0] % 8, new_size[1] - new_size[1] % 8)
        result = result.resize(new_size, Image.LANCZOS)
        final_size = new_size
        print(f"Resized composite from {rw}x{rh} -> {new_size[0]}x{new_size[1]} (MAX_DIM={MAX_DIM})",
              file=sys.stderr)

    # Also resize the input mask to the final composite size so ComfyUI's
    # VAEEncodeForInpaint doesn't choke on a size mismatch.
    resized_mask_url = None
    if mask_img is not None:
        rm = mask_img.convert("L").resize(final_size, Image.NEAREST)
        # Back to RGB so it round-trips as a normal PNG
        rm_rgb = Image.merge("RGB", (rm, rm, rm))
        rb = io.BytesIO()
        rm_rgb.save(rb, format="PNG")
        resized_mask_url = "data:image/png;base64," + base64.b64encode(rb.getvalue()).decode()

    out = {"result": encode_image(result)}
    if resized_mask_url:
        out["mask"] = resized_mask_url
    print(json.dumps(out))


if __name__ == "__main__":
    main()

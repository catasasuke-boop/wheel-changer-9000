# Wheel Changer 9000

> Upload a car photo + a wheel image. Get a realistic preview of the car with the new wheels fitted.

An end-to-end computer-vision application that detects a car's wheels in a photo and renders a different wheel design onto them — perspective-matched, colour-corrected, and shadowed for realism. Built as a portfolio piece to demonstrate combining custom-trained object detection, foundation-model segmentation, and a hand-built deterministic compositing pipeline behind a clean web UI.

---

## How it works

```
                +-----------------+
   car photo ── │  YOLOv11        │ ── wheel bounding boxes
                │  (custom)       │
                +-----------------+
                         │
                         ▼
                +-----------------+
                │  SAM            │ ── precise wheel-area masks
                │  (segment-      │
                │   anything)     │
                +-----------------+
                         │
   new wheel ── rembg ──▶│
   (background-removed   │
    + face-isolated)     ▼
                +-------------------+
                │  Smart Compositor │
                │  (OpenCV / NumPy) │
                │                   │
                │  • mask original  │
                │  • perspective    │
                │  • colour match   │
                │  • directional    │
                │    lighting       │
                │  • arch + contact │
                │    shadows        │
                │  • alpha feather  │
                +-------------------+
                         │
                         ▼
                   final image
```

The frontend (single-page `wheel-studio.html`) talks to a Node.js / Express proxy (`server.js`), which orchestrates the Python scripts and returns the rendered image.

---

## The interesting engineering decision

The first prototype used **SDXL inpainting with IP-Adapter + ControlNet** to "AI-render" the new wheel into the car photo. It produced impressive results on cherry-picked images but:

- Couldn't reliably preserve wheel geometry (number of spokes, lip depth, exact rim style)
- Required a custom-trained ControlNet to match a production tool like WheelBlend (days of training, large curated dataset)
- Pushed VRAM past 16 GB at any reasonable resolution
- Was slow (10–30 s per render) and non-deterministic (same inputs → different outputs)

I pivoted to a **deterministic compositing pipeline** in OpenCV/NumPy. Trade-offs:

| Aspect          | SDXL + IP-Adapter | Deterministic compositor |
|-----------------|-------------------|--------------------------|
| Wheel fidelity  | Approximate       | Exact (uses input pixels)|
| Speed           | 10–30 s           | < 1 s                    |
| Same input → same output | No       | Yes                      |
| VRAM            | 12–18 GB          | None (CPU only)          |
| Explainability  | Black box         | Every step is inspectable|
| Realism ceiling | Higher (with effort) | Bounded by compositing tricks |

For a portfolio tool where the user wants to see *exactly the wheel they uploaded*, the deterministic path wins. The generative work isn't wasted — it lives in `composite_wheel.py` and `server.js` as a documented evaluation, ready to come back as an optional "AI polish" pass later.

---

## What's in the box

| File                       | Role                                                              |
|----------------------------|-------------------------------------------------------------------|
| `composite_wheel.py`       | Core deterministic compositor. Perspective, colour, lighting, shadows. |
| `extract_wheel_face.py`    | SAM-based wheel-face isolation with multi-point prompt engineering. |
| `prep_wheel_smart.py`      | Background removal + front-wheel selection via rembg + connected components. |
| `wheel_detector.py`        | YOLOv11 inference wrapper for wheel-bbox detection.               |
| `train_wheel_detector.py`  | Training script for the custom YOLO wheel detector.               |
| `masker.py`                | Mask-handling utilities (resize, crop, dilate, feather).          |
| `server.js`                | Node.js / Express API — routes `/api/render`, `/api/prep-wheel`, `/api/extract-face`, `/api/automask`. |
| `wheel-studio.html`        | Production UI: drag-and-drop, before/after slider, magnifier, render history, recent wheels (localStorage). |
| `launch-studio.ps1`        | One-click PowerShell launcher with prerequisite checks and orphaned-port reaping. |

---

## Tech stack

- **Computer vision:** OpenCV, NumPy, Pillow, PyTorch
- **Detection:** Ultralytics YOLOv11 (custom-trained on a wheel dataset)
- **Segmentation:** Segment Anything (SAM ViT-H), rembg (`isnet-general-use`)
- **Generative (evaluated, not in default flow):** SDXL via ComfyUI, IP-Adapter, ControlNet
- **Backend:** Node.js, Express
- **Frontend:** vanilla HTML/CSS/JS — no framework
- **Tooling:** PowerShell launcher, Python venv

---

## Running locally

This project has heavy external dependencies (multi-GB model weights, a ComfyUI install for the optional generative path). The deterministic path is what most people will want.

### Prerequisites

- **Node.js 18+**
- **Python 3.10+** with a venv containing: `torch`, `opencv-python`, `numpy`, `Pillow`, `ultralytics`, `segment-anything`, `rembg`
- **Model weights** (download separately):
  - SAM ViT-H: `sam_vit_h_4b8939.pth` ([Meta SAM release](https://github.com/facebookresearch/segment-anything#model-checkpoints)) — place in repo root
  - YOLOv11 wheel detector: train your own with `train_wheel_detector.py` on a labelled wheel dataset, or substitute a vehicle-part YOLO model and point `wheel_detector.py` at it
- Edit `PYTHON_EXE` at the top of `server.js` to point at your Python venv

### Start

```bash
npm install
# Windows:
./launch-studio.bat
# or directly:
node server.js
```

Then open `wheel-studio.html` in your browser.

---

## What's NOT in this repo (and why)

- **Model weights** — too large for git, and licences vary. Pointers in the prerequisites above.
- **Training datasets** — scraped wheel/car imagery I used during development is not licensed for redistribution.
- **`ComfyUI_windows_portable_nvidia/`** — a full multi-GB ComfyUI runtime. Install it separately if you want the generative path.
- **`node_modules/`** — standard `.gitignore`'d Node deps. Run `npm install`.

See `.gitignore` for the full list.

---

## Project status

This was a learning + portfolio project — the core pipeline is stable and the UI is polished, but it's not a maintained product. Issues and PRs welcome if you want to extend it (a "fitment offset" preview, a sticker-shop integration, an AI polish toggle, etc.).

---

## Author

**Catalin-Marian Hrincescu** — Automotive Engineer (M.Sc., Porsche Engineering) exploring the overlap between vehicle engineering, quality, and applied software.
[behance.net/hrincescatalin](https://www.behance.net/hrincescatalin)

## Licence

[MIT](./LICENSE)

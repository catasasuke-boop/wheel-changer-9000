const express = require("express");
const cors = require("cors");
const crypto = require("crypto");
const { spawn } = require("child_process");
const path = require("path");

const app = express();
app.use(cors());
app.use(express.json({ limit: "50mb" }));

const COMFYUI_URL = "http://127.0.0.1:8188";

// Path to the Python that has torch+CUDA installed (kohya venv)
const PYTHON_EXE = "C:\\Users\\Hrinca\\Downloads\\kohya_ss-master\\venv\\Scripts\\python.exe";

// ---- Settings → prompt builder ----

// Rough hex → color name so the diffusion model gets a word, not a hex code
function hexToColorName(hex) {
  if (!hex) return "silver";
  const h = hex.replace("#", "");
  const r = parseInt(h.substr(0, 2), 16);
  const g = parseInt(h.substr(2, 2), 16);
  const b = parseInt(h.substr(4, 2), 16);
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  const light = (max + min) / 2;
  // Bronze / gold-ish
  if (r > 130 && g > 80 && g < 190 && b < 110 && r > b + 40) return "bronze";
  // Near-grayscale
  if (max - min < 28) {
    if (light > 215) return "white";
    if (light > 155) return "silver";
    if (light > 95) return "grey";
    if (light > 45) return "dark grey";
    return "gloss black";
  }
  let name;
  if (r >= g && r >= b) name = g > 110 ? "orange" : "red";
  else if (g >= r && g >= b) name = "green";
  else if (b >= r && b >= g) name = (r > 90 ? "purple" : "blue");
  else name = "metallic";
  if (light < 75) name = "dark " + name;
  return name;
}

function buildRenderPrompt(settings) {
  const s = settings || {};
  const fitmentMap = {
    stock: "stock ride height, factory fitment",
    lowered: "lowered suspension, slammed low ride height",
    stanced: "aggressive stance, cambered wheels, stanced fitment",
    flush: "flush fitment, wheels sitting flush with the fenders",
    tucked: "tucked wheels, tires tucked under the fenders",
  };
  const tireMap = {
    stretched: "stretched tires with thin sidewalls",
    summer: "summer performance tires",
    winter: "winter snow tires with chunky tread",
    "semi-slick": "semi-slick track tires",
    "all-terrain": "all-terrain tires with aggressive tread",
  };
  // Toned-down finish terms — words like "reflective" / "mirror" / "polished"
  // make SDXL over-drive brightness. We just hint at the surface character.
  const finishMap = {
    polished: "smooth polished surface",
    matte: "matte surface",
    gloss: "glossy surface",
    brushed: "brushed surface",
    chrome: "chrome surface",
    bronze: "bronze tone",
    gunmetal: "gunmetal tone",
  };

  const wheelColor = hexToColorName(s.wheelColor);
  const caliperColor = hexToColorName(s.caliperColor);

  // Lead with the SCENE (tires, fitment, calipers — things NOT in the wheel reference image).
  // Wheel color/finish are placed last as a subtle tint hint — IP-Adapter dictates the design.
  return [
    "photorealistic automotive photography",
    tireMap[s.tires] || "stretched tires with thin sidewalls",
    fitmentMap[s.fitment] || "lowered suspension, slammed low ride height",
    `${caliperColor} brake calipers visible behind the wheels`,
    `${s.size || 15} inch wheels`,
    `with ${wheelColor} ${finishMap[s.finish] || "polished finish"} tones`,
    "correct perspective, sharp focus, natural lighting",
  ].join(", ");
}

// Specialised face-extraction tool — uses SAM (Segment Anything Model) to
// segment the wheel face precisely, then crops + squares the result.
// Triggered explicitly from the studio (button), not on every upload.
function extractWheelFace(imageDataUrl) {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(__dirname, "extract_wheel_face.py");
    const python = spawn(PYTHON_EXE, [scriptPath]);
    let stdout = "", stderr = "";
    python.stdout.on("data", d => stdout += d.toString());
    python.stderr.on("data", d => {
      stderr += d.toString();
      process.stdout.write("[face] " + d.toString());
    });
    python.on("close", code => {
      if (code !== 0) return reject(new Error("Face extraction failed: " + stderr.slice(-400)));
      try { resolve(JSON.parse(stdout.trim())); }
      catch (e) { reject(new Error("Failed to parse face-extract output: " + stdout.slice(-200))); }
    });
    python.stdin.write(JSON.stringify({ image: imageDataUrl }));
    python.stdin.end();
  });
}

// Run prep_wheel_smart.py to clean an uploaded wheel image:
//   - removes background
//   - keeps only the most front-facing wheel (highest circularity score)
//   - crops + squares the result
// Returns { result: "data:image/png;base64,...", candidates, picked }
function prepWheelSmart(imageDataUrl) {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(__dirname, "prep_wheel_smart.py");
    const python = spawn(PYTHON_EXE, [scriptPath]);
    let stdout = "", stderr = "";
    python.stdout.on("data", d => stdout += d.toString());
    python.stderr.on("data", d => {
      stderr += d.toString();
      process.stdout.write("[smart-prep] " + d.toString());
    });
    python.on("close", code => {
      if (code !== 0) return reject(new Error("Wheel prep failed: " + stderr.slice(-300)));
      try { resolve(JSON.parse(stdout.trim())); }
      catch (e) { reject(new Error("Failed to parse wheel-prep output: " + stdout.slice(-200))); }
    });
    python.stdin.write(JSON.stringify({ image: imageDataUrl }));
    python.stdin.end();
  });
}

// Run the wheel detector (prefers the custom YOLO model if trained) to auto-mask wheels
function autoMaskWheels(imageBase64) {
  return new Promise((resolve, reject) => {
    const fs = require("fs");
    // Prefer the custom wheel detector if its trained model is present
    const customModel = path.join(__dirname, "wheel_detector.pt");
    const scriptName = fs.existsSync(customModel) ? "wheel_detector.py" : "masker.py";
    const scriptPath = path.join(__dirname, scriptName);
    console.log(`[automask] Using ${scriptName}`);
    const python = spawn(PYTHON_EXE, [scriptPath]);

    let stdout = "";
    let stderr = "";

    python.stdout.on("data", d => stdout += d.toString());
    python.stderr.on("data", d => {
      stderr += d.toString();
      process.stdout.write(`[${scriptName.replace(".py","")}] ` + d.toString());
    });

    python.on("close", code => {
      if (code !== 0) {
        return reject(new Error("Wheel detection failed: " + stderr.slice(-300)));
      }
      try {
        const result = JSON.parse(stdout.trim());
        resolve(result);
      } catch (e) {
        reject(new Error("Failed to parse detector output: " + stdout.slice(-200)));
      }
    });

    python.stdin.write(JSON.stringify({ image: imageBase64 }));
    python.stdin.end();
  });
}

async function getCheckpoints(fetch) {
  const res = await fetch(`${COMFYUI_URL}/object_info/CheckpointLoaderSimple`);
  const data = await res.json();
  return data.CheckpointLoaderSimple.input.required.ckpt_name[0];
}

async function getControlNets(fetch) {
  const res = await fetch(`${COMFYUI_URL}/object_info/ControlNetLoader`);
  const data = await res.json();
  return data.ControlNetLoader.input.required.control_net_name[0];
}

// Run composite_wheel.py to overlay new wheels onto a bare-hub car image
function compositeWheels(carImage, wheelImage, positions, shadow = true, maskImage = null) {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(__dirname, "composite_wheel.py");
    const python = spawn(PYTHON_EXE, [scriptPath]);

    let stdout = "";
    let stderr = "";

    python.stdout.on("data", d => stdout += d.toString());
    python.stderr.on("data", d => {
      stderr += d.toString();
      process.stdout.write("[composite] " + d.toString());
    });

    python.on("close", code => {
      if (code !== 0) {
        return reject(new Error("Composite failed: " + stderr.slice(-300)));
      }
      try {
        resolve(JSON.parse(stdout.trim()));
      } catch (e) {
        reject(new Error("Failed to parse composite output: " + stdout.slice(-200)));
      }
    });

    python.stdin.write(JSON.stringify({
      car_image: carImage,
      wheel_image: wheelImage,
      positions,
      shadow,
      normalized: true,
      mask_image: maskImage,
    }));
    python.stdin.end();
  });
}

// Run composite_wheel.py in SMART mode — the production /api/render path.
// Returns { result: "data:image/png;base64,..." } with the polished final image.
function smartCompositePipeline(carImage, wheelImage, maskImage, opts = {}) {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(__dirname, "composite_wheel.py");
    const python = spawn(PYTHON_EXE, [scriptPath]);
    let stdout = "", stderr = "";
    python.stdout.on("data", d => stdout += d.toString());
    python.stderr.on("data", d => {
      stderr += d.toString();
      process.stdout.write("[smart-composite] " + d.toString());
    });
    python.on("close", code => {
      if (code !== 0) return reject(new Error("Smart composite failed: " + stderr.slice(-300)));
      try { resolve(JSON.parse(stdout.trim())); }
      catch (e) { reject(new Error("Failed to parse smart composite output: " + stdout.slice(-200))); }
    });
    python.stdin.write(JSON.stringify({
      car_image: carImage,
      wheel_image: wheelImage,
      mask_image: maskImage,
      auto_from_mask: true,
      smart: true,
      max_dim: opts.maxDim || 1024,
      with_tire: opts.with_tire !== false,
      tire_ratio: opts.tire_ratio || 0.18,
      tire_color: opts.tire_color || [18, 16, 18],
      wheel_scale: opts.wheel_scale || 1.0,
      with_color_match: opts.with_color_match !== false,
      color_match_strength: opts.color_match_strength || 0.35,
      with_brightness_match: opts.with_brightness_match !== false,
      brightness_match_strength: opts.brightness_match_strength || 0.30,
      with_directional_light: opts.with_directional_light !== false,
      directional_light_strength: opts.directional_light_strength || 0.28,
      with_perspective: opts.with_perspective !== false,
      perspective_strength_max: opts.perspective_strength_max || 0.18,
      with_arch_shadow: opts.with_arch_shadow !== false,
      arch_shadow_strength: opts.arch_shadow_strength || 0.30,
      with_contact_shadow: opts.with_contact_shadow !== false,
      contact_shadow_opacity: opts.contact_shadow_opacity || 0.30,
      feather: opts.feather || 2.0,
    }));
    python.stdin.end();
  });
}

// Rough-composite the wheel onto the car using the painted mask to derive positions.
// Wheels are pasted at the centroid of each mask blob, sized to the blob's bbox.
// Returns { result: "data:image/png;base64,..." }.
function roughCompositeFromMask(carImage, wheelImage, maskImage) {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(__dirname, "composite_wheel.py");
    const python = spawn(PYTHON_EXE, [scriptPath]);
    let stdout = "", stderr = "";
    python.stdout.on("data", d => stdout += d.toString());
    python.stderr.on("data", d => {
      stderr += d.toString();
      process.stdout.write("[rough-composite] " + d.toString());
    });
    python.on("close", code => {
      if (code !== 0) return reject(new Error("Rough composite failed: " + stderr.slice(-300)));
      try { resolve(JSON.parse(stdout.trim())); }
      catch (e) { reject(new Error("Failed to parse composite output: " + stdout.slice(-200))); }
    });
    python.stdin.write(JSON.stringify({
      car_image: carImage,
      wheel_image: wheelImage,
      mask_image: maskImage,
      auto_from_mask: true,
      shadow: false,   // Canny preprocessor doesn't need shadows; cleaner edges
      max_dim: 768,    // matches ComfyUI workflow resolution for VRAM
    }));
    python.stdin.end();
  });
}

// List available wheels in the catalog
app.get("/api/wheels", (req, res) => {
  const fs = require("fs");
  const catalogDir = path.join(__dirname, "wheels", "catalog");
  if (!fs.existsSync(catalogDir)) return res.json({ wheels: [] });
  const files = fs.readdirSync(catalogDir)
    .filter(f => f.toLowerCase().endsWith(".png"))
    .map(f => ({ name: f, url: `/wheels/${encodeURIComponent(f)}` }));
  res.json({ wheels: files });
});

// Serve wheel images directly from the catalog folder
app.get("/wheels/:filename", (req, res) => {
  const fs = require("fs");
  const filename = req.params.filename;
  const filePath = path.join(__dirname, "wheels", "catalog", filename);
  if (!fs.existsSync(filePath)) return res.status(404).send("Not found");
  res.set("Content-Type", "image/png");
  res.sendFile(filePath);
});

// Compose endpoint — overlays a chosen wheel onto the bare-hub image
app.post("/api/compose", async (req, res) => {
  const { carImage, wheelImage, positions, shadow, maskImage } = req.body;
  if (!carImage || !wheelImage || !positions || !Array.isArray(positions)) {
    return res.status(400).json({ error: "Missing carImage / wheelImage / positions" });
  }
  try {
    console.log(`Compositing ${positions.length} wheel(s)${maskImage ? " (arch-masked)" : ""}...`);
    const result = await compositeWheels(carImage, wheelImage, positions, shadow !== false, maskImage || null);
    res.json(result);
  } catch (err) {
    console.error("Composite error:", err.message);
    res.status(500).json({ error: err.message });
  }
});

// Specialised face-extract endpoint — uses SAM to isolate ONLY the wheel face.
// Called explicitly from the studio when the user clicks "Extract face".
// Heavier than /api/prep-wheel (SAM model load) but produces a tighter, more
// precise face-only output.
app.post("/api/extract-face", async (req, res) => {
  const { image } = req.body;
  if (!image) return res.status(400).json({ error: "Missing image" });
  try {
    const result = await extractWheelFace(image);
    console.log(`[extract-face] method=${result.method}, picked=`, result.picked);
    res.json(result);
  } catch (err) {
    console.error("Extract-face error:", err.message);
    res.status(500).json({ error: err.message });
  }
});

// Prep wheel endpoint — takes any wheel photo (JPG/PNG, may have bg, may have
// multiple wheels) and returns a clean transparent PNG of just the front-facing wheel.
app.post("/api/prep-wheel", async (req, res) => {
  const { image } = req.body;
  if (!image) return res.status(400).json({ error: "Missing image" });
  try {
    const result = await prepWheelSmart(image);
    console.log(`[prep-wheel] ${result.candidates} candidate(s); picked`, result.picked);
    res.json(result);
  } catch (err) {
    console.error("Prep-wheel error:", err.message);
    res.status(500).json({ error: err.message });
  }
});

// Auto-mask endpoint — called by the frontend before generating
app.post("/api/automask", async (req, res) => {
  const { carImage } = req.body;
  if (!carImage) return res.status(400).json({ error: "Missing carImage" });

  try {
    console.log("Running auto wheel detection...");
    const result = await autoMaskWheels(carImage);
    console.log(`Detected ${result.count} wheel(s)`);
    res.json(result);
  } catch (err) {
    console.error("Auto-mask error:", err.message);
    res.status(500).json({ error: err.message });
  }
});

app.post("/api/inpaint", async (req, res) => {
  const { carImage, maskImage, prompt } = req.body;

  if (!carImage || !maskImage || !prompt) {
    return res.status(400).json({ error: "Missing required fields" });
  }

  try {
    const fetch = (await import("node-fetch")).default;
    const FormData = (await import("form-data")).default;

    // Auto-detect models — prefer Juggernaut XL since the LoRA was trained on it
    const models = await getCheckpoints(fetch);
    const model =
      models.find(m => m.toLowerCase().includes("juggernaut")) ||
      models.find(m => m.toLowerCase().includes("inpainting")) ||
      models.find(m => m.toLowerCase().includes("inpaint")) ||
      models.find(m => m.toLowerCase().includes("sdxl")) ||
      models.find(m => m.toLowerCase().includes("xl")) ||
      models[0];

    if (!model) return res.status(500).json({ error: "No models found in ComfyUI." });
    console.log("Using model:", model);

    // LoRA — trained wheel removal model
    const LORA_NAME = "wheelremoval_v1.safetensors";
    const LORA_STRENGTH = 0.95;

    const controlnets = await getControlNets(fetch);
    const depthCN = controlnets.find(c => c.toLowerCase().includes("depth")) || controlnets[0];
    const cannyCN = controlnets.find(c => c.toLowerCase().includes("canny")) || controlnets[1] || depthCN;
    console.log("Depth CN:", depthCN, "| Canny CN:", cannyCN);

    // Upload car image
    const carBuffer = Buffer.from(carImage.split(",")[1], "base64");
    const carForm = new FormData();
    carForm.append("image", carBuffer, { filename: "car.png", contentType: "image/png" });
    carForm.append("type", "input");
    carForm.append("overwrite", "true");
    const carUpload = await fetch(`${COMFYUI_URL}/upload/image`, { method: "POST", body: carForm, headers: carForm.getHeaders() });
    const carFilename = (await carUpload.json()).name;
    console.log("Car uploaded:", carFilename);

    // Upload mask image
    const maskBuffer = Buffer.from(maskImage.split(",")[1], "base64");
    const maskForm = new FormData();
    maskForm.append("image", maskBuffer, { filename: "mask.png", contentType: "image/png" });
    maskForm.append("type", "input");
    maskForm.append("overwrite", "true");
    const maskUpload = await fetch(`${COMFYUI_URL}/upload/image`, { method: "POST", body: maskForm, headers: maskForm.getHeaders() });
    const maskFilename = (await maskUpload.json()).name;
    console.log("Mask uploaded:", maskFilename);

    const clientId = crypto.randomUUID();

    // Ensure the LoRA trigger word is in the prompt
    const promptWithTrigger = prompt.toUpperCase().includes("WHEELREMOVAL")
      ? prompt
      : `WHEELREMOVAL, ${prompt}`;

    const workflow = {
      "1": { class_type: "CheckpointLoaderSimple", inputs: { ckpt_name: model } },
      "50": {
        class_type: "LoraLoader",
        inputs: {
          model: ["1", 0],
          clip: ["1", 1],
          lora_name: LORA_NAME,
          strength_model: LORA_STRENGTH,
          strength_clip: LORA_STRENGTH
        }
      },
      "2": { class_type: "LoadImage", inputs: { image: carFilename } },
      "3": { class_type: "LoadImage", inputs: { image: maskFilename } },
      "10": { class_type: "ImageToMask", inputs: { image: ["3", 0], channel: "red" } },
      "20": { class_type: "DepthAnythingPreprocessor", inputs: { image: ["2", 0], resolution: 1024 } },
      "21": { class_type: "CannyEdgePreprocessor", inputs: { image: ["2", 0], low_threshold: 100, high_threshold: 200, resolution: 1024 } },
      "30": { class_type: "ControlNetLoader", inputs: { control_net_name: depthCN } },
      "31": { class_type: "ControlNetLoader", inputs: { control_net_name: cannyCN } },
      "4": {
        class_type: "CLIPTextEncode",
        inputs: {
          text: "WHEELREMOVAL, car with wheels removed, bare brake hub, exposed brake disc, dark metallic brake caliper, realistic suspension components, empty wheel well, no wheel, " + prompt + ", photorealistic, natural lighting, hyperdetailed, sharp focus, masterpiece, professional automotive photography",
          clip: ["50", 1]
        }
      },
      "5": {
        class_type: "CLIPTextEncode",
        inputs: {
          text: "wheel, tire, rim, spokes, alloy wheel, hubcap, round wheel shape, neon red, oversaturated, cartoonish, plastic looking, blurry, distorted, low quality, deformed, warped, watermark",
          clip: ["50", 1]
        }
      },
      "40": {
        class_type: "ControlNetApplyAdvanced",
        inputs: { positive: ["4", 0], negative: ["5", 0], control_net: ["30", 0], image: ["20", 0], strength: 0.30, start_percent: 0, end_percent: 0.40 }
      },
      // Canny removed — it was preserving the wheel outline and forcing SDXL to
      // generate new wheels instead of a bare hub. Depth-only keeps the car's
      // perspective without locking in the wheel shape.
      "41": {
        class_type: "ControlNetApplyAdvanced",
        inputs: { positive: ["40", 0], negative: ["40", 1], control_net: ["31", 0], image: ["21", 0], strength: 0.0, start_percent: 0, end_percent: 0.0 }
      },
      "6": { class_type: "VAEEncodeForInpaint", inputs: { pixels: ["2", 0], vae: ["1", 2], mask: ["10", 0], grow_mask_by: 8 } },
      "7": {
        class_type: "KSampler",
        inputs: {
          model: ["50", 0], positive: ["41", 0], negative: ["41", 1], latent_image: ["6", 0],
          seed: Math.floor(Math.random() * 999999999),
          steps: 40, cfg: 7, sampler_name: "dpmpp_2m", scheduler: "karras", denoise: 0.95
        }
      },
      "8": { class_type: "VAEDecode", inputs: { samples: ["7", 0], vae: ["1", 2] } },
      "9": { class_type: "SaveImage", inputs: { images: ["8", 0], filename_prefix: "wheelremoval_lora" } }
    };

    console.log("Queuing SDXL + ControlNet workflow...");
    const queueRes = await fetch(`${COMFYUI_URL}/prompt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: workflow, client_id: clientId }),
    });
    const queueData = await queueRes.json();

    if (queueData.error) {
      return res.status(500).json({ error: "Failed to queue: " + JSON.stringify(queueData) });
    }

    const promptId = queueData.prompt_id;
    console.log("Queued:", promptId);

    let outputFilename = null;
    // 600 polls × 2s = 20 min timeout — plenty of headroom for Ultra quality on slower passes
    for (let i = 0; i < 600; i++) {
      await new Promise(r => setTimeout(r, 2000));
      const history = await (await fetch(`${COMFYUI_URL}/history/${promptId}`)).json();
      if (history[promptId]?.outputs) {
        for (const nid of Object.keys(history[promptId].outputs)) {
          const imgs = history[promptId].outputs[nid].images;
          if (imgs?.length > 0) { outputFilename = imgs[0].filename; break; }
        }
        if (outputFilename) break;
      }
    }

    if (!outputFilename) return res.status(500).json({ error: "Timed out waiting for result" });

    const imgBuffer = await (await fetch(`${COMFYUI_URL}/view?filename=${outputFilename}&type=output`)).buffer();
    res.set("Content-Type", "image/png");
    res.send(imgBuffer);

  } catch (err) {
    console.error("Server error:", err.message);
    res.status(500).json({ error: err.message });
  }
});

// ---- Unified render endpoint (Wheel Studio UI) ----
// Accepts car + mask + wheel image + settings object. Builds the prompt from
// the settings and runs the wheel pipeline.
//
// NOTE: Until IP-Adapter is installed in ComfyUI, this runs the existing
// LoRA wheel-removal + prompt-driven regeneration workflow. Once IP-Adapter
// is in, the wheelImage will be wired in as image conditioning so the model
// renders the *exact* wheel design instead of a prompt-described one.
// The wheelImage is already uploaded below and ready for that step.
app.post("/api/render", async (req, res) => {
  const { carImage, maskImage, wheelImage, settings } = req.body;

  if (!carImage || !maskImage || !wheelImage) {
    return res.status(400).json({ error: "Missing carImage / maskImage / wheelImage" });
  }

  try {
    // Quality → max dimension for the output composite.
    const qualityToMaxDim = { standard: 1024, high: 1280, ultra: 1536 };
    const qName = (settings && settings.quality) || "standard";
    const maxDim = qualityToMaxDim[qName] || 1024;

    // ---- Wheel size (12–19") → scale + tyre-ratio ----
    // Bigger inch = bigger rim, thinner tyre, slightly larger overall.
    // The tyre_ratio is the FRACTION of the wheel that's rubber tyre;
    // the wheel_scale is a small multiplier on the outer disc dimensions.
    const sizeMap = {
      12: { scale: 0.95, tire_ratio: 0.30 },
      13: { scale: 0.97, tire_ratio: 0.27 },
      14: { scale: 0.98, tire_ratio: 0.24 },
      15: { scale: 0.99, tire_ratio: 0.21 },
      16: { scale: 1.00, tire_ratio: 0.18 },
      17: { scale: 1.01, tire_ratio: 0.15 },
      18: { scale: 1.02, tire_ratio: 0.12 },
      19: { scale: 1.03, tire_ratio: 0.09 },
    };
    const s = settings || {};
    const sizeInch = Math.max(12, Math.min(19, parseInt(s.wheelSize || 17, 10) || 17));
    const sizing = sizeMap[sizeInch] || sizeMap[17];
    console.log(`Render request — quality=${qName}, max_dim=${maxDim}, size=${sizeInch}" (scale=${sizing.scale}, tire_ratio=${sizing.tire_ratio})`);

    // Tyre stays dark; user-driven colour goes through the scene-match pass
    const tire_color = [18, 16, 18];

    // Bigger shadows for the "lowered/stanced" presets (if any settings come in)
    const fitment = s.fitment || "stock";
    const stancedLook = ["lowered", "stanced", "flush", "tucked"].includes(fitment);
    const arch_shadow_strength = stancedLook ? 0.36 : 0.28;
    const contact_shadow_opacity = stancedLook ? 0.36 : 0.30;

    // ---- Single stage: smart deterministic compositing ----
    // No GPU, no AI. composite_wheel.py reads the mask, finds wheel positions
    // via connected components, builds tyre+rim composites, colour-matches them
    // to the scene, adds arch + contact shadows, and returns the final image.
    // Fast (~2–5s), deterministic, wheel design 100% preserved.
    const result = await smartCompositePipeline(carImage, wheelImage, maskImage, {
      maxDim,
      // Procedural tire ring removed — the wheel image fills the arch slot directly.
      // Set with_tire: true to bring it back if you want the dark ring effect again.
      with_tire: false,
      tire_color,
      tire_ratio: sizing.tire_ratio,
      wheel_scale: sizing.scale,
      arch_shadow_strength,
      contact_shadow_opacity,
    });

    const buf = Buffer.from(result.result.split(",")[1], "base64");
    res.set("Content-Type", "image/png");
    res.send(buf);

  } catch (err) {
    console.error("Render error:", err.message);
    res.status(500).json({ error: err.message });
  }
});

app.listen(3001, () => {
  console.log("Proxy running on http://localhost:3001");
  console.log("Endpoints: /api/render · /api/prep-wheel · /api/extract-face · /api/automask · /api/inpaint · /api/compose · /api/wheels");
  console.log("Render pipeline: Smart deterministic compositing (no GPU)");
  console.log("Stack: tyre ring -> rotation (ellipse fit) -> perspective warp -> feather -> scene colour match -> exposure match -> directional lighting -> arch shadow -> contact shadow");
  console.log("Wheel prep: rembg -> connected components -> pick front-facing (highest circularity) -> crop + square");
});

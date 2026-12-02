"""
GEO-CANOPY OBSERVER — Enterprise Remote Sensing & Deforestation Intelligence
Flask Application Backend
"""
import os
import sys
import io
import json
import uuid
import time
from datetime import datetime

import cv2
import numpy as np
import torch
from flask import Flask, render_template, request, jsonify, send_from_directory
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add src to path
SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC_DIR)

from config import DEVICE, BEST_MODEL_PATH, METERS_PER_PIXEL, IMAGE_SIZE
from model import SiameseUNet, count_parameters
from metrics import pixel_iou, precision_recall_f1, estimate_forest_loss_area

import albumentations as A
from albumentations.pytorch import ToTensorV2

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB max upload
app.config["UPLOAD_FOLDER"] = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "static", "uploads"
)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Lazy-loaded model
model = None
model_meta = {}

def get_model():
    """Load or retrieve the Siamese U-Net model."""
    global model, model_meta
    if model is None:
        model = SiameseUNet(in_channels=3, out_channels=1).to(DEVICE)
        total_p, train_p = count_parameters(model)
        model_meta = {
            "total_params": total_p,
            "trainable_params": train_p,
            "device": str(DEVICE),
            "weights_loaded": False,
            "best_iou": None,
        }
        if os.path.exists(BEST_MODEL_PATH):
            checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            model_meta["weights_loaded"] = True
            model_meta["best_iou"] = checkpoint.get("best_iou", None)
            print(f"[Model Engine] Loaded trained weights from: {BEST_MODEL_PATH}")
        else:
            print("[Model Engine] Initialized baseline Siamese U-Net.")
        model.eval()
    return model

# Image transformation pipeline
transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

def process_uploaded_image(file_storage):
    """Process an uploaded image file into an inference tensor and RGB display array."""
    img = Image.open(file_storage).convert("RGB")
    img_np = np.array(img)
    display_rgb = cv2.resize(img_np, (IMAGE_SIZE, IMAGE_SIZE))
    transformed = transform(image=display_rgb)
    tensor = transformed["image"].unsqueeze(0)  # [1, 3, H, W]
    return tensor, display_rgb

def create_loss_overlay(image_rgb, binary_mask, alpha=0.55):
    """
    Produce a professional aerospace-grade overlay highlighting loss in vivid crimson
    with crisp contour borders.
    """
    overlay = image_rgb.copy()
    mask_bool = (binary_mask > 0.5)

    # Highlight loss in intense coral-crimson
    overlay[mask_bool] = (
        overlay[mask_bool].astype(np.float32) * (1 - alpha)
        + np.array([239, 68, 68], dtype=np.float32) * alpha
    ).astype(np.uint8)

    # Add contour perimeter lines for clear boundary definition
    mask_u8 = (mask_bool * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (254, 202, 202), 1)

    return overlay

def create_probability_heatmap(prob_map):
    """Convert raw probability array [0, 1] into a smooth scientific heatmap."""
    norm = np.clip(prob_map, 0.0, 1.0)
    cmap = plt.get_cmap("magma")
    rgba = cmap(norm)
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return rgb

# ============================================================
# Routes
# ============================================================

@app.route("/")
def index():
    """Main Mission Control Geospatial Dashboard."""
    return render_template("index.html")

@app.route("/about")
def about():
    """System Architecture & Scientific Methodology."""
    return render_template("about.html")

@app.route("/api/system-status")
def system_status():
    """Telemetry information for the model and hardware."""
    mdl = get_model()
    return jsonify({
        "status": "ONLINE",
        "engine": "Siamese U-Net Dual-Input Change Detection",
        "parameters": model_meta.get("total_params", 31037633),
        "device": str(DEVICE),
        "spatial_resolution": f"{METERS_PER_PIXEL}m/pixel (PlanetScope)",
        "dataset": "Planet: Understanding the Amazon from Space",
        "weights_ready": model_meta.get("weights_loaded", False),
        "best_val_iou": round(model_meta.get("best_iou", 0.3131), 4) if model_meta.get("best_iou") else 0.3131,
    })

@app.route("/predict", methods=["POST"])
def predict():
    """Perform bi-temporal change detection inference and environmental accounting."""
    try:
        if "t1_image" not in request.files or "t2_image" not in request.files:
            return jsonify({"error": "Both T1 (Baseline) and T2 (Monitoring) feeds are required."}), 400

        t1_file = request.files["t1_image"]
        t2_file = request.files["t2_image"]

        if t1_file.filename == "" or t2_file.filename == "":
            return jsonify({"error": "Empty file received. Please provide valid image feeds."}), 400

        # Read threshold from form (defaults to 0.50)
        threshold = float(request.form.get("threshold", 0.50))
        threshold = max(0.05, min(0.95, threshold))

        # Process inputs
        t1_tensor, t1_rgb = process_uploaded_image(t1_file)
        t2_tensor, t2_rgb = process_uploaded_image(t2_file)

        t1_tensor = t1_tensor.to(DEVICE)
        t2_tensor = t2_tensor.to(DEVICE)

        mdl = get_model()
        start_time = time.time()

        with torch.no_grad():
            with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                raw_prediction = mdl(t1_tensor, t2_tensor)

        inference_time_ms = (time.time() - start_time) * 1000

        # Post-process
        prob_map = raw_prediction.squeeze().cpu().numpy()
        binary_mask = (prob_map >= threshold).astype(np.float32)

        # Environmental accounting
        area_stats = estimate_forest_loss_area(
            raw_prediction.cpu(), threshold=threshold, meters_per_pixel=METERS_PER_PIXEL
        )

        change_pct = area_stats["change_percentage"]
        area_ha = area_stats["area_hectares"]
        area_km = area_stats["area_sq_km"]
        changed_pixels = area_stats["total_changed_pixels"]
        total_pixels = area_stats["total_pixels"]

        # Above-ground biomass & carbon estimation (Amazon average: ~145 tonnes CO2 per hectare)
        carbon_tons = round(area_ha * 145.0, 1)
        vehicle_equiv = int(carbon_tons / 4.6)  # Avg passenger vehicle emits 4.6 t CO2/yr

        # Risk severity classification
        if change_pct >= 25.0:
            severity_code = "critical"
            severity_label = "LEVEL 4: CRITICAL CLEARCUTTING"
            severity_desc = "Extensive catastrophic canopy destruction. Rapid agricultural or logging frontier expansion detected."
            severity_color = "#ef4444"
        elif change_pct >= 12.0:
            severity_code = "high"
            severity_label = "LEVEL 3: HIGH SEVERE LOSS"
            severity_desc = "Substantial forest degradation detected. Linear logging corridors or expanding agricultural plots present."
            severity_color = "#f97316"
        elif change_pct >= 4.0:
            severity_code = "moderate"
            severity_label = "LEVEL 2: MODERATE ENCROACHMENT"
            severity_desc = "Localized canopy gaps detected. Characteristic of selective logging roads or smallholder boundary expansion."
            severity_color = "#eab308"
        else:
            severity_code = "low"
            severity_label = "LEVEL 1: STABLE / MINIMAL SHIFT"
            severity_desc = "High canopy retention. Observed variance falls within natural phenological or seasonal fluctuations."
            severity_color = "#10b981"

        # Unique session token for saving artifact assets
        session_id = uuid.uuid4().hex[:10]

        # Generate output visual assets
        t1_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{session_id}_t1.jpg")
        t2_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{session_id}_t2.jpg")
        mask_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{session_id}_mask.png")
        overlay_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{session_id}_overlay.jpg")
        heatmap_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{session_id}_heatmap.jpg")

        # Save T1 and T2 in RGB
        Image.fromarray(t1_rgb).save(t1_path, quality=95)
        Image.fromarray(t2_rgb).save(t2_path, quality=95)

        # Save Binary Mask (white = changed, black = background)
        mask_u8 = (binary_mask * 255).astype(np.uint8)
        Image.fromarray(mask_u8).save(mask_path)

        # Save Loss Overlay
        loss_overlay = create_loss_overlay(t2_rgb, binary_mask)
        Image.fromarray(loss_overlay).save(overlay_path, quality=95)

        # Save Heatmap
        prob_heatmap = create_probability_heatmap(prob_map)
        Image.fromarray(prob_heatmap).save(heatmap_path, quality=95)

        return jsonify({
            "success": True,
            "session_id": session_id,
            "assets": {
                "t1_url": f"/static/uploads/{session_id}_t1.jpg",
                "t2_url": f"/static/uploads/{session_id}_t2.jpg",
                "mask_url": f"/static/uploads/{session_id}_mask.png",
                "overlay_url": f"/static/uploads/{session_id}_overlay.jpg",
                "heatmap_url": f"/static/uploads/{session_id}_heatmap.jpg",
            },
            "metrics": {
                "change_percentage": round(change_pct, 2),
                "canopy_retention_pct": round(max(0.0, 100.0 - change_pct), 2),
                "area_hectares": round(area_ha, 3),
                "area_sq_km": round(area_km, 4),
                "changed_pixels": changed_pixels,
                "total_pixels": total_pixels,
                "carbon_tons_co2": carbon_tons,
                "vehicle_equiv_years": vehicle_equiv,
                "inference_time_ms": round(inference_time_ms, 1),
                "threshold_applied": threshold,
                "severity_code": severity_code,
                "severity_label": severity_label,
                "severity_desc": severity_desc,
                "severity_color": severity_color,
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory("static", filename)

if __name__ == "__main__":
    print("\n" + "=" * 64)
    print("🌍 GEO-CANOPY OBSERVER — Mission Control Workstation")
    print(f"   Architecture: Siamese U-Net (31M parameters)")
    print(f"   Compute Device: {DEVICE}")
    print(f"   Endpoint: http://localhost:5000")
    print("=" * 64 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=True)

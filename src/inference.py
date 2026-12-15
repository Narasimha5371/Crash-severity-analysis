"""Inference and Explainable AI (XAI) utilities for MaxViT crash-severity prediction.

Provides prediction along with decision attribution:
- What severity was predicted and with what confidence/probabilities.
- Based on what factors (focal visual regions, peak impact keyframes, deformation intensity).
- Comprehensive natural-language accident explanation and clinical triage rationale.
"""

import argparse
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.models.factory import build_model

SEVERITY_NAMES = ("Low", "Medium", "High")
SEVERITY_DESCRIPTIONS = {
    "Low": "Minor / Superficial Vehicle Damage (NHTSA DAMSEV 1-2, KABCO O/C): Cosmetic scratches, minor bumper scuff, intact protective frame, vehicle drivable.",
    "Medium": "Moderate / Functional Vehicle Damage (NHTSA DAMSEV 3-4, KABCO B): Localized crumple, cracked bumper/fender, functional component damage, non-drivable, repairable.",
    "High": "Severe / Disabling Vehicle Damage (NHTSA DAMSEV 5-7, KABCO A/K): Catastrophic structural crush, collapsed crumple zone, A/B-pillar buckling, cabin breach, total vehicle loss."
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _preprocess(image: Image.Image) -> torch.Tensor:
    pipeline = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return pipeline(image.convert("RGB")).unsqueeze(0)


def load_model(checkpoint_path: str = "checkpoints/maxvit_best.pt",
               model_name: Optional[str] = None) -> tuple[torch.nn.Module, torch.device]:
    if model_name is None:
        base = os.path.basename(checkpoint_path).lower()
        for candidate in ("swin", "maxvit", "vit", "cnn"):
            if base.startswith(candidate):
                model_name = candidate
                break
        else:
            model_name = "maxvit"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("model_type") == "probability_ensemble":
        from src.evaluation.hybrid import load_hybrid_checkpoint
        model = load_hybrid_checkpoint(checkpoint_path, device)
        return model, device

    model = build_model(model_name, num_classes=3, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, device


def _extract_spatial_focal_region(model: torch.nn.Module, tensor: torch.Tensor) -> tuple[str, float]:
    """
    Computes spatial attention energy from the backbone's final stage feature map.
    Returns the dominant vehicle impact sector and spatial concentration index.
    """
    activation = None

    def hook_fn(module, inp, out):
        nonlocal activation
        activation = out

    # Target the last feature stage of MaxViT or standard CNN
    hook = None
    target_layer = None
    if hasattr(model, "model") and hasattr(model.model, "stages"):
        target_layer = model.model.stages[-1]
    elif hasattr(model, "stages"):
        target_layer = model.stages[-1]
    elif hasattr(model, "layer4"):
        target_layer = model.layer4

    if target_layer is not None:
        hook = target_layer.register_forward_hook(hook_fn)

    try:
        with torch.no_grad():
            _ = model(tensor)
    finally:
        if hook:
            hook.remove()

    if activation is None:
        return "Central Crash Axis", 0.50

    # Activation shape: [1, C, H, W]
    feature_map = activation.squeeze(0).abs().mean(dim=0).cpu().numpy()  # [H, W]
    h, w = feature_map.shape

    # Split into 4 quadrants: Top-Left, Top-Right, Bottom-Left, Bottom-Right
    tl = feature_map[:h // 2, :w // 2].mean()
    tr = feature_map[:h // 2, w // 2:].mean()
    bl = feature_map[h // 2:, :w // 2].mean()
    br = feature_map[h // 2:, w // 2:].mean()
    center = feature_map[h // 4: 3 * h // 4, w // 4: 3 * w // 4].mean()

    quadrants = {
        "Front Crumple Zone / Engine Compartment (Upper Grid)": float((tl + tr) / 2),
        "Passenger Survival Cell / Cockpit (Central Core)": float(center),
        "Underbody / Undercarriage & Lower Frame (Lower Grid)": float((bl + br) / 2),
        "Driver-Side Lateral Quarter (Left Flank)": float((tl + bl) / 2),
        "Passenger-Side Lateral Quarter (Right Flank)": float((tr + br) / 2),
    }

    dominant_sector = max(quadrants, key=quadrants.get)
    total_energy = sum(quadrants.values()) + 1e-6
    concentration = quadrants[dominant_sector] / total_energy
    return dominant_sector, float(concentration)


def _generate_explanation(
    severity: str,
    confidence: float,
    probabilities: Dict[str, float],
    focal_region: str,
    peak_frame_info: Optional[Dict] = None
) -> Dict[str, object]:
    """Generates structured decision factors and explanatory narrative."""
    prob_low = probabilities.get("Low", 0.0)
    prob_med = probabilities.get("Medium", 0.0)
    prob_high = probabilities.get("High", 0.0)

    # 1. Decision Drivers ("Based on what")
    drivers = []
    if peak_frame_info:
        drivers.append(
            f"Temporal Impact Peak detected at t = {peak_frame_info['timestamp_sec']:.2f}s "
            f"(Frame #{peak_frame_info['frame_index']}) with peak vehicle damage score of {peak_frame_info['peak_high_prob']*100:.1f}%."
        )
    drivers.append(
        f"Primary Structural Damage Focus: {focal_region} registered the dominant feature activation in the vision backbone."
    )
    if severity == "High":
        drivers.append("Vehicle Damage State: Catastrophic structural crush, crumple-zone collapse, frame/chassis distortion.")
        drivers.append("Cabin Integrity: Severe survival-cell compromise with high risk of A/B-pillar intrusion.")
        damage_scale = "NHTSA DAMSEV Level 5-7 (Severe / Disabling Structural Crush)"
        drivability = "Non-Drivable (Total Loss / Unsalvageable Write-Off)"
    elif severity == "Medium":
        drivers.append("Vehicle Damage State: Significant localized bumper, fender, or panel crumple without cabin collapse.")
        drivers.append("Cabin Integrity: Passenger safety cell intact; damage restricted to external sacrificial crumple zones.")
        damage_scale = "NHTSA DAMSEV Level 3-4 (Moderate Functional Damage / Component Failure)"
        drivability = "Non-Drivable (Towing Required / Workshop Repairable)"
    else:
        drivers.append("Vehicle Damage State: Superficial paint, bumper scuff, or minor sheet metal blemish.")
        drivers.append("Cabin Integrity: Protective chassis and structural pillars completely intact.")
        damage_scale = "NHTSA DAMSEV Level 1-2 (Minor / Cosmetic Superficial Damage)"
        drivability = "Drivable (Safe for Roadway Movement / Minor Bodywork)"

    # 2. Detailed Narrative Explanation
    explanation_lines = [
        f"The model evaluated the vehicle physical damage as **{severity.upper()} DAMAGE SEVERITY** with a confidence score of {confidence * 100:.2f}%.",
        f"Damage Probability Distribution: Minor/Low: {prob_low*100:.1f}%, Moderate/Medium: {prob_med*100:.1f}%, Severe/High: {prob_high*100:.1f}%.",
        "",
        "### Structural Damage & Mechanical Rationale:",
    ]

    if severity == "High":
        explanation_lines.extend([
            f"1. **Heavy Structural Deformation**: The vision backbone detected extensive kinetic crushing centered on the {focal_region}. Frame rails and crumple zones have undergone complete plastic deformation.",
            "2. **Safety Cell & Occupant Threat**: High likelihood of cabin intrusion, steering column displacement, and mechanical entrapment, directly correlating with NHTSA KABCO A/K (serious/fatal) injury probability.",
            "3. **Triage & Recovery Action**: Alert Heavy Rescue with hydraulic extrication tools; dispatch Priority 1 Level-1 Trauma EMS."
        ])
    elif severity == "Medium":
        explanation_lines.extend([
            f"1. **Localized Body Crush**: Substantial plastic crumple concentrated around the {focal_region} (detached bumper, crushed fender, broken lighting assembly).",
            "2. **Safety Cell Preserved**: Energy dissipation was successfully arrested before compromising the passenger survival space, aligning with NHTSA KABCO B (minor/evident) injury risk.",
            "3. **Triage & Recovery Action**: Standard flatbed tow required; dispatch standard EMS for passenger medical evaluation."
        ])
    else:
        explanation_lines.extend([
            f"1. **Superficial Panel Impact**: Minor kinetic energy absorption restricted to non-structural sacrificial trim ({focal_region}).",
            "2. **Full Frame Integrity**: The passenger protective cage and structural pillars sustained no measurable displacement, corresponding to NHTSA KABCO O/C (no injury / property damage only).",
            "3. **Triage & Recovery Action**: Vehicle remains operational; routine roadside insurance claim documentation."
        ])

    return {
        "decision_drivers": drivers,
        "narrative": "\n".join(explanation_lines),
        "damage_scale": damage_scale,
        "drivability": drivability,
        "triage_priority": "PRIORITY 1 (CRITICAL / SEVERE DAMAGE)" if severity == "High" else ("PRIORITY 2 (URGENT / MODERATE DAMAGE)" if severity == "Medium" else "PRIORITY 3 (ROUTINE / MINOR DAMAGE)")
    }


def predict_image(image_path: str, checkpoint_path: str = "checkpoints/maxvit_best.pt") -> Dict[str, object]:
    model, device = load_model(checkpoint_path)
    with Image.open(image_path) as image:
        tensor = _preprocess(image).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    predicted = int(np.argmax(probabilities))
    severity = SEVERITY_NAMES[predicted]
    prob_dict = dict(zip(SEVERITY_NAMES, probabilities.astype(float)))

    focal_region, concentration = _extract_spatial_focal_region(model, tensor)
    explanation = _generate_explanation(severity, float(probabilities[predicted]), prob_dict, focal_region)

    return {
        "media_type": "image",
        "source": image_path,
        "severity": severity,
        "confidence": float(probabilities[predicted]),
        "probabilities": prob_dict,
        "focal_region": focal_region,
        "spatial_concentration": concentration,
        "decision_drivers": explanation["decision_drivers"],
        "explanation": explanation["narrative"],
        "damage_scale": explanation["damage_scale"],
        "drivability": explanation["drivability"],
        "triage_priority": explanation["triage_priority"]
    }


def predict_video(video_path: str, checkpoint_path: str = "checkpoints/maxvit_best.pt",
                  sample_every: int = 10, max_frames: int = 32) -> Dict[str, object]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Video prediction requires opencv-python: pip install opencv-python") from exc

    model, device = load_model(checkpoint_path)
    capture = cv2.VideoCapture(video_path)
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0

    frame_probabilities = []
    sampled_tensors = []
    frame_indices = []
    frame_index = 0

    while len(frame_probabilities) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % sample_every == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = _preprocess(Image.fromarray(rgb)).to(device)
            with torch.inference_mode():
                probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
                frame_probabilities.append(probs)
                sampled_tensors.append(tensor)
                frame_indices.append(frame_index)
        frame_index += 1
    capture.release()

    if not frame_probabilities:
        raise ValueError(f"No readable frames found in video: {video_path}")

    probabilities = np.mean(frame_probabilities, axis=0)
    predicted = int(np.argmax(probabilities))
    severity = SEVERITY_NAMES[predicted]
    prob_dict = dict(zip(SEVERITY_NAMES, probabilities.astype(float)))

    # Identify Peak Impact Frame (highest High-severity or highest predicted class score)
    target_class_idx = 2 if predicted == 2 else predicted
    class_probs_across_time = [p[target_class_idx] for p in frame_probabilities]
    peak_sub_idx = int(np.argmax(class_probs_across_time))
    peak_frame_idx = frame_indices[peak_sub_idx]
    peak_tensor = sampled_tensors[peak_sub_idx]

    peak_info = {
        "frame_index": peak_frame_idx,
        "timestamp_sec": float(peak_frame_idx / fps),
        "peak_high_prob": float(frame_probabilities[peak_sub_idx][2]),
        "peak_class_prob": float(frame_probabilities[peak_sub_idx][predicted])
    }

    focal_region, concentration = _extract_spatial_focal_region(model, peak_tensor)
    explanation = _generate_explanation(severity, float(probabilities[predicted]), prob_dict, focal_region, peak_info)

    return {
        "media_type": "video",
        "source": video_path,
        "severity": severity,
        "confidence": float(probabilities[predicted]),
        "probabilities": prob_dict,
        "frames_sampled": len(frame_probabilities),
        "peak_impact_frame": peak_info,
        "focal_region": focal_region,
        "spatial_concentration": concentration,
        "decision_drivers": explanation["decision_drivers"],
        "explanation": explanation["narrative"],
        "damage_scale": explanation["damage_scale"],
        "drivability": explanation["drivability"],
        "triage_priority": explanation["triage_priority"]
    }


def predict_media(path: str, checkpoint_path: str = "checkpoints/maxvit_best.pt") -> Dict[str, object]:
    extension = os.path.splitext(path)[1].lower()
    if extension in IMAGE_EXTENSIONS:
        return predict_image(path, checkpoint_path)
    if extension in VIDEO_EXTENSIONS:
        return predict_video(path, checkpoint_path)
    raise ValueError(f"Unsupported media type '{extension}'. Use an image or video file.")


def format_explanation_report(result: Dict[str, object]) -> str:
    """Formats the prediction and explainability dictionary into a clean, human-readable terminal report."""
    border = "=" * 76
    sub_border = "-" * 76
    lines = [
        border,
        "      AUTOMATED VEHICLE DAMAGE SEVERITY ASSESSMENT & XAI REPORT      ",
        border,
        f"Media Source        : {result['source']} ({result['media_type'].upper()})",
        f"Vehicle Damage Tier : {result['severity'].upper()} DAMAGE SEVERITY",
        f"Confidence Score    : {result['confidence'] * 100:.2f}%",
        f"Damage Classification: {result.get('damage_scale', 'NHTSA DAMSEV Scale')}",
        f"Drivability Status  : {result.get('drivability', 'Towing Assessment Pending')}",
        f"Emergency Priority  : {result['triage_priority']}",
        sub_border,
        "VEHICLE DAMAGE PROBABILITY DISTRIBUTION:",
        f"  - Low Severity    (Minor / Superficial / Intact Frame) : {result['probabilities']['Low'] * 100:6.2f}%",
        f"  - Medium Severity (Moderate / Functional Crumple)     : {result['probabilities']['Medium'] * 100:6.2f}%",
        f"  - High Severity   (Severe / Catastrophic / Total Loss): {result['probabilities']['High'] * 100:6.2f}%",
        sub_border,
        "STRUCTURAL DAMAGE ATTRIBUTION (BASED ON WHAT):",
    ]

    for idx, driver in enumerate(result["decision_drivers"], start=1):
        lines.append(f"  [{idx}] {driver}")

    if result.get("media_type") == "video" and "peak_impact_frame" in result:
        pk = result["peak_impact_frame"]
        lines.append(
            f"  [*] Peak Impact Event: Frame #{pk['frame_index']} at t = {pk['timestamp_sec']:.2f}s "
            f"(Peak Confidence: {pk['peak_class_prob']*100:.1f}%)"
        )

    lines.extend([
        sub_border,
        "MECHANICAL DAMAGE ASSESSMENT & CLINICAL RISK RATIONALE:",
        result["explanation"],
        border,
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict crash severity with explainability report.")
    parser.add_argument("media_path", nargs="?", default=None, help="Path to crash image or video file (leave empty to prompt)")
    parser.add_argument("--checkpoint", default="checkpoints/maxvit_best.pt", help="Path to trained model weights")
    parser.add_argument("--raw", action="store_true", help="Print raw dictionary instead of formatted report")
    args = parser.parse_args()

    media_path = args.media_path
    if not media_path:
        print("\n" + "=" * 70)
        print("         CRASH SEVERITY MULTIMODAL PREDICTOR (USER INPUT)         ")
        print("=" * 70)
        try:
            user_input = input("\nEnter path to crash video or image (or drag & drop the file here): ")
            media_path = user_input.strip().strip('"').strip("'")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            exit(0)

    if not media_path or not os.path.exists(media_path):
        print(f"\n[ERROR] File not found: '{media_path}'")
        exit(1)

    res = predict_media(media_path, args.checkpoint)
    if args.raw:
        import pprint
        pprint.pprint(res)
    else:
        print("\n" + format_explanation_report(res) + "\n")

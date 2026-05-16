
!pip install timm --quiet

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import zipfile
import os
import shutil
from pathlib import Path
from google.colab import files

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("No GPU detected. Go to Runtime -> Change runtime type -> GPU")

# %%
print("\nLoading MiDaS depth model...")
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
midas.to(device).eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
midas_transform = midas_transforms.small_transform
print("MiDaS loaded on", device)


def estimate_depth(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    batch = midas_transform(rgb).to(device)

    with torch.no_grad():
        pred = midas(batch)
        pred = F.interpolate(
            pred.unsqueeze(1),
            size=rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    d = pred.cpu().numpy().astype(np.float32)
    d = d.max() - d
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    b = img_bgr[:, :, 0].astype(np.float32)
    r = img_bgr[:, :, 2].astype(np.float32)
    H = img_bgr.shape[0]

    sky_conf = (
        (hsv[:, :, 2] > 130).astype(np.float32) *
        (hsv[:, :, 1] < 60).astype(np.float32) *
        ((b - r) > -10).astype(np.float32)
    )

    sky_conf[int(H * 0.5):, :] = 0.0

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    sky_conf = cv2.morphologyEx(sky_conf, cv2.MORPH_OPEN, kern)
    sky_conf = cv2.GaussianBlur(sky_conf, (31, 31), 0)
    sky_conf = np.clip(sky_conf, 0.0, 1.0)

    d = d * (1.0 - sky_conf) + 1.0 * sky_conf

    return d.astype(np.float32)


def apply_depth_haze(img_bgr, depth, haze_intensity=0.65):
    img_f = img_bgr.astype(np.float32) / 255.0

    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    depth = np.power(depth, 0.7)

    beta_b = 2.8 * haze_intensity
    beta_g = 2.4 * haze_intensity
    beta_r = 2.0 * haze_intensity

    t_b = np.exp(-beta_b * depth).clip(0.05, 1.0)
    t_g = np.exp(-beta_g * depth).clip(0.05, 1.0)
    t_r = np.exp(-beta_r * depth).clip(0.05, 1.0)

    t = np.stack([t_b, t_g, t_r], axis=2)

    global_floor = 0.15 * haze_intensity
    t = t * (1.0 - global_floor)

    airlight = np.array([0.62, 0.60, 0.55], dtype=np.float32)

    hazy = img_f * t + airlight * (1.0 - t)

    gray_u8 = cv2.cvtColor((hazy * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    _, bright_mask = cv2.threshold(gray_u8, 185, 255, cv2.THRESH_BINARY)

    bloom = cv2.GaussianBlur(
        hazy * (bright_mask[:, :, np.newaxis] / 255.0),
        (51, 51),
        0
    )

    hazy = np.clip(hazy + bloom * 0.35, 0.0, 1.0)

    return np.clip(hazy * 255, 0, 255).astype(np.uint8)


def apply_lowlight(img_u8, gamma=1.8):
    img_f = img_u8.astype(np.float32) / 255.0

    dark_gamma = gamma * 1.1
    img_dark = np.power(np.clip(img_f, 1e-6, 1.0), dark_gamma)

    darkness = 1.0 - np.mean(img_dark)
    purkinje_shift = darkness * 0.05

    img_dark[:, :, 0] = np.clip(img_dark[:, :, 0] + purkinje_shift, 0, 1)
    img_dark[:, :, 1] = np.clip(img_dark[:, :, 1] + purkinje_shift * 0.4, 0, 1)
    img_dark[:, :, 2] = np.clip(img_dark[:, :, 2] - purkinje_shift * 0.2, 0, 1)

    gray_f = cv2.cvtColor(
        (img_dark * 255).astype(np.uint8),
        cv2.COLOR_BGR2GRAY
    ).astype(np.float32)[:, :, np.newaxis] / 255.0

    desat_strength = min(darkness * 0.35, 0.30)
    img_dark = img_dark * (1.0 - desat_strength) + gray_f * desat_strength

    return np.clip(img_dark * 255, 0, 255).astype(np.uint8)


def add_motion_blur(img_u8, kernel_size=7, angle_deg=None):
    if angle_deg is None:
        angle_deg = np.random.uniform(-25, 25)

    k = kernel_size
    kernel = np.zeros((k, k), dtype=np.float32)
    center = k // 2

    cos_a = np.cos(np.deg2rad(angle_deg))
    sin_a = np.sin(np.deg2rad(angle_deg))

    for i in range(-center, center + 1):
        x = int(round(center + i * cos_a))
        y = int(round(center + i * sin_a))
        if 0 <= x < k and 0 <= y < k:
            kernel[y, x] = 1.0

    kernel /= kernel.sum() + 1e-8

    return cv2.filter2D(img_u8, -1, kernel)


def add_sensor_noise(img_u8, iso_gain=1.0):
    img_f = img_u8.astype(np.float32) / 255.0
    h, w, c = img_f.shape

    shot_sigma = iso_gain * 0.018
    shot = np.random.normal(0, 1, (h, w, 1)).astype(np.float32)
    shot *= shot_sigma
    shot *= np.sqrt(np.clip(img_f.mean(axis=2, keepdims=True), 0.02, 1.0))
    shot = np.broadcast_to(shot, img_f.shape).copy()

    read_sigma = iso_gain * 0.008
    read = np.random.normal(0, read_sigma, (h, w, c)).astype(np.float32)
    read[:, :, 1] *= 0.7

    dark_sigma = iso_gain * 0.003
    dark_current = np.random.normal(0, dark_sigma, (h, w, 1)).astype(np.float32)
    dark_bias = np.array([0.005, 0.002, -0.001], dtype=np.float32)

    noisy = img_f + shot + read + dark_current + dark_bias

    return np.clip(noisy * 255, 0, 255).astype(np.uint8)




def synthesize(img_bgr, haze_intensity=0.65, iso_gain=1.0, gamma=1.8):
    depth = estimate_depth(img_bgr)
    img = apply_lowlight(img_bgr, gamma=gamma)
    img = apply_depth_haze(img, depth, haze_intensity)
    img = add_motion_blur(img, kernel_size=7)
    img = add_sensor_noise(img, iso_gain=iso_gain)
    img = add_vignette(img, strength=0.35)
    return img



HAZE_INTENSITY = 0.6
ISO_GAIN = 1.0
GAMMA = 2.2
JPEG_QUALITY = 95

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

input_dir = Path("/content/input_images")
output_dir = Path("/content/output_images")

input_dir.mkdir(exist_ok=True)
output_dir.mkdir(exist_ok=True)

print("Upload your ZIP file containing images:")
uploaded = files.upload()

zip_name = list(uploaded.keys())[0]
print(f"\nReceived: {zip_name}")

with zipfile.ZipFile(zip_name, "r") as zf:
    zf.extractall(input_dir)

print(f"Extracted to {input_dir}")

image_paths = sorted([
    p for p in input_dir.rglob("*")
    if p.suffix.lower() in SUPPORTED
    and not p.name.startswith(".")
    and "__MACOSX" not in str(p)
])

print(f"\nFound {len(image_paths)} image(s) to process\n")

if len(image_paths) == 0:
    raise ValueError("No supported images found in ZIP.")

for i, img_path in enumerate(image_paths, 1):
    print(f"[{i}/{len(image_paths)}] {img_path.name}")

    img_bgr = cv2.imread(str(img_path))

    if img_bgr is None:
        print("Could not read -- skipping")
        continue

    print(f"Dimensions : {img_bgr.shape[1]}×{img_bgr.shape[0]}")

    max_side = 1280
    h, w = img_bgr.shape[:2]

    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img_bgr = cv2.resize(
            img_bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )
        print(f"Resized to : {img_bgr.shape[1]}×{img_bgr.shape[0]}")

    result = synthesize(img_bgr, haze_intensity=HAZE_INTENSITY, iso_gain=ISO_GAIN, gamma=GAMMA)

    rel = img_path.relative_to(input_dir)
    out_path = output_dir / rel.parent / (img_path.stem + "_lowlight_hazy.jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_path), result, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    print(f"Saved -> {out_path.name}\n")

    if i % 10 == 0 and device.type == "cuda":
        torch.cuda.empty_cache()

out_zip = "/content/lowlight_hazy_results.zip"

with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in output_dir.rglob("*"):
        if f.is_file():
            zf.write(f, f.relative_to(output_dir))

zip_size_mb = Path(out_zip).stat().st_size / 1e6
print(f"\nOutput ZIP: {out_zip} ({zip_size_mb:.1f} MB)")
print(f"Contains {len(image_paths)} processed image(s)")

files.download(out_zip)
print("\nDone! Download started.")

shutil.rmtree(input_dir, ignore_errors=True)
shutil.rmtree(output_dir, ignore_errors=True)
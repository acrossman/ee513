import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rawpy
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isp.pipeline import black_level, lens_shading, white_balance_mosaic, color_correct, srgb_curve, unsharp_mask
from isp.defects import correct_defects
from isp.mhc import mhc
from isp.nlm import nlm
from isp.noise import sigma_mad
from isp.deploy import load_session, run_onnx

DERIVED = ROOT.parent / "captures" / "derived"
DARKS = {100: "dark_iso100_0.5s", 798: "dark_iso798_1-15s", 6399: "dark_iso6399_1-100s", 8980: "dark_iso8980_1-60s"}
MODELS = {"int8": "dncnn_fitted_int8.onnx", "float32": "dncnn_fitted.onnx"}
NLM_H = {100: 5.6 * 0.00270, 798: 5.6 * 0.00377, 6399: 4.0 * 0.01744, 8980: 4.0 * 0.01744}
M = np.mean([np.array([[0.382, 0.425, 0.073], [-0.044, 1.077, -0.097], [-0.086, -0.781, 1.610]]),
             np.array([[0.432, 0.471, 0.031], [-0.034, 1.165, -0.143], [-0.086, -0.827, 1.702]]),
             np.array([[0.426, 0.446, 0.054], [-0.037, 1.149, -0.131], [-0.079, -0.877, 1.732]])], axis=0)
ROTATIONS = {1: 0, 3: 2, 6: -1, 8: 1}
SATURATION = 1023
CHART_GAINS = {"fluorescent": np.array([1.601, 1.0, 2.577]), "daylight": np.array([2.078, 1.0, 1.537])}

parser = argparse.ArgumentParser(description="Run one raw file through the ISP and report what it finds.")
parser.add_argument("raw", help="path to a DNG from the Pixel 7a main camera")
parser.add_argument("--denoiser", choices=["int8", "float32", "nlm"], default="int8")
parser.add_argument("--wb", choices=["fluorescent", "daylight", "grayworld"], default="fluorescent")
STOPS = ["black_level", "defects", "denoise", "shading", "white_balance", "demosaic", "color", "tone", "sharpen"]
parser.add_argument("--stop_at", choices=STOPS, default="sharpen", help="last stage to run (default: the whole pipeline)")
args = parser.parse_args()
path = Path(args.raw).resolve()


def exif(tag):
    return subprocess.run(["exiftool", "-s3", "-n", f"-{tag}", str(path)], capture_output=True, text=True).stdout.strip()


def plane_noise(mosaic):
    g1 = mosaic[0::2, 1::2]
    return sigma_mad((g1[:, 1:] - g1[:, :-1]).ravel() / np.sqrt(2))


def gray_world_gains(mosaic, raw_dn):
    unclipped = np.all([raw_dn[r::2, c::2] < 0.98 * SATURATION for r, c in [(0, 0), (0, 1), (1, 0), (1, 1)]], axis=0)
    red, blue = mosaic[0::2, 0::2][unclipped].mean(), mosaic[1::2, 1::2][unclipped].mean()
    green = (mosaic[0::2, 1::2][unclipped].mean() + mosaic[1::2, 0::2][unclipped].mean()) / 2
    return np.array([green / red, 1.0, green / blue]), unclipped.mean()


def black_from_darks(dark_name):
    means = []
    for f in sorted((ROOT.parent / "captures" / dark_name).glob("*.dng")):
        with rawpy.imread(str(f)) as raw:
            m = raw.raw_image_visible.astype(np.float64)
        means.append([m[r::2, c::2].mean() for r, c in [(0, 0), (0, 1), (1, 0), (1, 1)]])
    return np.mean(means, axis=0) if means else None


times = {}


def stage(name, function, *a):
    t0 = time.perf_counter()
    result = function(*a)
    times[name] = time.perf_counter() - t0
    print(f"  done: {name:22s} {1000 * times[name]:8.0f} ms", flush=True)
    return result


iso, shutter = int(float(exif("ISO"))), float(exif("ExposureTime"))
rotation = ROTATIONS.get(int(exif("Orientation") or 1), 0)
nearest = min(DARKS, key=lambda d: abs(np.log(d / iso)))

with rawpy.imread(str(path)) as raw:
    dng_black = np.array(raw.black_level_per_channel, dtype=np.float64)
print(f"Running {path.name} through the pipeline ({args.denoiser} denoiser, {args.wb} white balance)", flush=True)
t_start = time.perf_counter()
raw_dn = stage("read raw file", lambda p: rawpy.imread(str(p)).raw_image_visible.astype(np.float32), path)
black = black_from_darks(DARKS[nearest])
black_source = f"dark frames at ISO {nearest}" if black is not None else "the DNG tag"
black = dng_black if black is None else black
defect_path = DERIVED / f"defects_{DARKS[nearest]}.npy"
defective = np.load(defect_path) if defect_path.exists() else np.zeros(raw_dn.shape, bool)
flat_path = DERIVED / "flat_planes.npy"
flat_planes = np.load(flat_path) if flat_path.exists() else None

noise_after, gains = None, None
if args.denoiser != "nlm":
    session = load_session(ROOT / "models" / MODELS[args.denoiser])


def dncnn(mosaic):
    out = np.zeros(mosaic.shape, dtype=np.float32)
    for row, col in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        out[row::2, col::2] = run_onnx(session, mosaic[row::2, col::2])
    return np.clip(out, 0, 1)


def run_pipeline():
    global noise_after, gains, gray_world_share
    m = stage("black level", black_level, raw_dn, black)
    if args.stop_at == "black_level":
        return m, "mosaic"
    m = stage("defect correction", correct_defects, m, defective)
    if args.stop_at == "defects":
        return m, "mosaic"
    if args.denoiser != "nlm":
        m = stage(f"DnCNN ({args.denoiser}, ONNX)", dncnn, m)
        noise_after = plane_noise(m)
        if args.stop_at == "denoise":
            return m, "mosaic"
    if flat_planes is not None:
        m = stage("lens shading", lens_shading, m, flat_planes)
    if args.stop_at == "shading":
        return m, "mosaic"
    if args.wb == "grayworld":
        gains, gray_world_share = gray_world_gains(m, raw_dn)
    else:
        gains = CHART_GAINS[args.wb]
    m = stage("white balance", white_balance_mosaic, m, gains)
    if args.stop_at == "white_balance":
        return m, "mosaic"
    rgb = stage("MHC demosaicing", mhc, m)
    if args.stop_at == "demosaic":
        return rgb, "linear"
    if args.denoiser == "nlm":
        rgb = stage("non-local means", nlm, rgb, NLM_H[nearest])
        if args.stop_at == "denoise":
            return rgb, "linear"
    rgb = stage("color matrix", color_correct, rgb, M)
    if args.stop_at == "color":
        return rgb, "linear"
    rgb = stage("sRGB curve", srgb_curve, rgb)
    if args.stop_at == "tone":
        return rgb, "display"
    return stage("unsharp mask", unsharp_mask, rgb), "display"


noise_before = plane_noise(black_level(raw_dn, black))
result, kind = run_pipeline()
total = time.perf_counter() - t_start

if kind == "mosaic":
    out = srgb_curve(np.clip(np.stack([result[0::2, 0::2], (result[0::2, 1::2] + result[1::2, 0::2]) / 2, result[1::2, 1::2]], axis=-1), 0, 1))
elif kind == "linear":
    out = srgb_curve(np.clip(result, 0, 1))
else:
    out = result
full = args.stop_at == "sharpen"
suffix = "" if full else f"_{args.stop_at}"
png = path.with_name(path.stem + f"_isp{suffix}.png")
cv2.imwrite(str(png), cv2.cvtColor((np.rot90(np.clip(out, 0, 1), rotation) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))

signal = np.median(raw_dn[0::2, 1::2]) - black[1]
noise_dn = noise_before * (SATURATION - black[1])
print(f"\nRaw file: {path.name}")
print(f"  ISO {iso}, shutter 1/{1 / shutter:.0f} s, {raw_dn.shape[1]} x {raw_dn.shape[0]} sites, RGGB, 10 bit")
print(f"  black level {black.mean():.2f} DN (from {black_source}; DNG tag {dng_black.mean():.0f}), saturation {SATURATION} DN")
print(f"  clipped sites: {100 * (raw_dn >= SATURATION).mean():.2f} %")
print(f"  median green signal: {signal:.1f} DN above black ({100 * signal / (SATURATION - black[1]):.1f} % of full scale)")
print(f"  noise estimate (green neighbours, MAD): {noise_dn:.2f} DN, SNR at the median {signal / noise_dn:.1f}")
print(f"  defective sites corrected: {int(defective.sum())} (map from dark frames at ISO {nearest})" if defect_path.exists() else "  no defect map found: skipped")
print(f"  lens shading: {'flat field applied' if flat_planes is not None else 'flat field not found: skipped'}")
print(f"\nAfter the pipeline ({args.denoiser} denoiser" + ("" if full else f", stopped after {args.stop_at}") + "):")
if noise_after is not None:
    print(f"  noise estimate after denoising: {noise_after * (SATURATION - black[1]):.2f} DN ({noise_before / noise_after:.1f} x lower)")
if gains is None:
    print("  white balance: not reached")
elif args.wb == "grayworld":
    print(f"  white balance: gray world, gains R {gains[0]:.2f}, G 1, B {gains[2]:.2f} (from the {100 * gray_world_share:.0f} % of 2 x 2 blocks with no site near saturation)")
else:
    print(f"  white balance: {args.wb} chart gains (HW4 ColorChecker), R {gains[0]:.2f}, G 1, B {gains[2]:.2f}")
print(f"  {'display image' if full else 'image shown (through the sRGB curve where still linear)'}: mean brightness {out.mean():.2f} (0 to 1), clipped pixels {100 * (out >= 1).any(axis=2).mean():.2f} %")
print(f"\nTiming (one run, {raw_dn.shape[1]} x {raw_dn.shape[0]}):")
for name, t in times.items():
    print(f"  {name:22s} {1000 * t:9.0f} ms  {100 * t / total:5.1f} %")
print(f"  {'total':22s} {1000 * total:9.0f} ms")
raw_view = srgb_curve(np.clip(np.stack([raw_dn[0::2, 0::2], (raw_dn[0::2, 1::2] + raw_dn[1::2, 0::2]) / 2, raw_dn[1::2, 1::2]], axis=-1)[::2, ::2] / SATURATION, 0, 1))
panels = [("raw DNG (no processing)", np.rot90(raw_view, rotation))]
jpeg = path.with_suffix(".jpg")
if not jpeg.exists():
    jpeg = path.with_suffix(".JPG")
if jpeg.exists():
    panels.append(("phone JPEG", cv2.cvtColor(cv2.imread(str(jpeg)), cv2.COLOR_BGR2RGB)[::4, ::4]))
label = f"{args.denoiser} DnCNN" if args.denoiser != "nlm" else "non-local means"
panels.append((f"my pipeline ({label}, {args.wb} white balance)" if full else f"my pipeline, stopped after {args.stop_at}",
               np.rot90(np.clip(out, 0, 1), rotation)[::(2 if kind == "mosaic" else 4), ::(2 if kind == "mosaic" else 4)]))
H, W = panels[-1][1].shape[:2]
fig, axs = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5 * H / W + 0.6))
for ax, (title, img) in zip(np.atleast_1d(axs), panels):
    ax.imshow(img)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
fig.suptitle(f"{path.name}: ISO {iso}, 1/{1 / shutter:.0f} s, pipeline {total:.1f} s", fontsize=12)
fig.tight_layout()
comparison = path.with_name(path.stem + f"_compare{suffix}.png")
fig.savefig(comparison, dpi=150)
print(f"\nSaved {png}")
print(f"Saved {comparison}" + ("" if jpeg.exists() else " (no JPEG with the same name found)"))

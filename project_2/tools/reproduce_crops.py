import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "figures"))
from common import display
from isp.burst import split_planes, merge_planes, measure_shifts, shift_plane
from isp.rawio import normalize_per_channel
from isp.pipeline import lens_shading, white_balance_mosaic
from isp.mhc import mhc
from isp.nlm import nlm
from isp.noise import frame_difference, sigma_mad
from isp.metrics import psnr
from isp.deploy import load_session, run_onnx, time_onnx

ROOT = Path(__file__).resolve().parents[1]
GAINS = np.array([1.601, 1.0, 2.577])
BORDER = 16
RUNS = 20
BURSTS = {"ISO 100, 1/15 s": ("burst_iso100_1-15s_crop.npy", 64.029, 4.0),
          "ISO 6399, 1/100 s": ("burst_iso6399_1-100s_crop.npy", 64.47, 4.0)}
MODELS = {"DnCNN float32": "dncnn_fitted.onnx", "DnCNN int8": "dncnn_fitted_int8.onnx"}

flat = np.load(ROOT / "data" / "flat_planes_crop.npy")
sessions = {name: load_session(ROOT / "models" / path) for name, path in MODELS.items()}


def aligned_frames(raw, black):
    frames = np.stack([normalize_per_channel(f.astype(np.float32), [black] * 4) for f in raw])
    shifts = measure_shifts(np.stack([split_planes(f)[1] for f in frames]).astype(np.float32))
    out = [frames[0]]
    for frame, (dx, dy) in zip(frames[1:], shifts[1:]):
        out.append(merge_planes(np.stack([shift_plane(p, dx, dy) for p in split_planes(frame)])))
    return np.clip(np.stack(out), 0, 1)


def back(mosaic):
    return mhc(white_balance_mosaic(lens_shading(mosaic, flat), GAINS))


def onnx_planes(session, mosaic):
    out = np.zeros(mosaic.shape, dtype=np.float32)
    for row, col in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        out[row::2, col::2] = run_onnx(session, mosaic[row::2, col::2])
    return np.clip(out, 0, 1)


inside = np.s_[BORDER:-BORDER, BORDER:-BORDER]
results = {}
for label, (path, black, h_over_sigma) in BURSTS.items():
    frames = aligned_frames(np.load(ROOT / "data" / path), black)
    noisy, reference = frames[0], frames[1:].mean(axis=0)
    sigma = sigma_mad(frame_difference(split_planes(frames[1])[1], split_planes(frames[2])[1]))
    target = back(reference)
    outputs = {"noisy input": back(noisy), "non-local means": nlm(back(noisy), h_over_sigma * sigma)}
    for name, session in sessions.items():
        outputs[name] = back(onnx_planes(session, noisy))
    results[label] = {"noise_one_frame": round(float(sigma), 5),
                      "psnr_db": {name: round(psnr(display(img[inside]), display(target[inside])), 2) for name, img in outputs.items()}}

plane = np.ascontiguousarray(np.load(ROOT / "data" / BURSTS["ISO 6399, 1/100 s"][0])[0].astype(np.float32) / 1023)
results["latency_512x512_plane_ms"] = {}
for name, session in sessions.items():
    times = time_onnx(session, plane, runs=RUNS)
    results["latency_512x512_plane_ms"][name] = [round(float(times.mean()), 1), round(float(times.std(ddof=1)), 1)]

names = ["noisy input", "non-local means", "DnCNN float32", "DnCNN int8"]
print(f"PSNR (dB) on the 512 x 512 crop against the average of frames 2 to 16, display image (color matrix and sRGB curve), {BORDER}-pixel border left out")
print(f"{'':20s}" + "".join(f"{n:>18s}" for n in names))
for label in BURSTS:
    print(f"{label:20s}" + "".join(f"{results[label]['psnr_db'][n]:18.2f}" for n in names))
print(f"\nONNX latency, one 512 x 512 plane, mean +/- standard deviation of {RUNS} runs after one discarded run (CPU)")
for name, (mean, std) in results["latency_512x512_plane_ms"].items():
    print(f"  {name:16s} {mean:8.1f} +/- {std:.1f} ms")
(ROOT / "outputs").mkdir(exist_ok=True)
json.dump(results, open(ROOT / "outputs" / "reproduce_results.json", "w"), indent=2)
print("\nwrote outputs/reproduce_results.json")

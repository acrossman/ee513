import glob
import subprocess
import sys
from pathlib import Path

import numpy as np
import rawpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from isp.pipeline import color_correct, srgb_curve
from isp.deploy import run_onnx

CAPTURES = ROOT.parent / "captures"
DERIVED = CAPTURES / "derived"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
SKIP = {"IMG_20261116_144725.dng"}

M = np.mean([np.array([[0.382, 0.425, 0.073], [-0.044, 1.077, -0.097], [-0.086, -0.781, 1.610]]),
             np.array([[0.432, 0.471, 0.031], [-0.034, 1.165, -0.143], [-0.086, -0.827, 1.702]]),
             np.array([[0.426, 0.446, 0.054], [-0.037, 1.149, -0.131], [-0.079, -0.877, 1.732]])], axis=0)
GAINS_FLUORESCENT = np.array([np.mean([1.6042, 1.6018, 1.5959]), 1.0, np.mean([2.5774, 2.5792, 2.5753])])
GAINS_DAYLIGHT = np.array([2.078, 1.0, 1.537])

BURSTS = {"ISO 100, 1/15 s": {"folder": "burst_iso100_1-15s", "dark": "dark_iso100_0.5s", "sigma": 0.00270, "h_after": 5.6},
          "ISO 798, 1/15 s": {"folder": "burst_iso798_1-15s", "dark": "dark_iso798_1-15s", "sigma": 0.00377, "h_after": 5.6},
          "ISO 6399, 1/100 s": {"folder": "burst_iso6399_1-100s", "dark": "dark_iso6399_1-100s", "sigma": 0.01744, "h_after": 4.0}}
ROTATIONS = {1: 0, 3: 2, 6: -1, 8: 1}


def read_raw(path):
    with rawpy.imread(str(path)) as raw:
        return raw.raw_image_visible.astype(np.float32)


def first_frame(folder):
    return [f for f in sorted(glob.glob(str(CAPTURES / folder / "*.dng"))) if Path(f).name not in SKIP][0]


def black_of(dark_folder):
    means = []
    for f in sorted(glob.glob(str(CAPTURES / dark_folder / "*.dng"))):
        m = read_raw(f).astype(np.float64)
        means.append([m[r::2, c::2].mean() for r, c in [(0, 0), (0, 1), (1, 0), (1, 1)]])
    return np.mean(means, axis=0)


def display(rgb):
    return srgb_curve(color_correct(rgb, M))


def onnx_planes(session, mosaic):
    out = np.zeros(mosaic.shape, dtype=np.float32)
    for row, col in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        out[row::2, col::2] = run_onnx(session, mosaic[row::2, col::2])
    return np.clip(out, 0, 1)


def binned(mosaic, step=3):
    return np.stack([mosaic[0::2, 0::2], (mosaic[0::2, 1::2] + mosaic[1::2, 0::2]) / 2, mosaic[1::2, 1::2]], axis=-1)[::step, ::step]


def jpeg_rotation(jpeg_path):
    return ROTATIONS[int(subprocess.run(["exiftool", "-s3", "-n", "-Orientation", str(jpeg_path)], capture_output=True, text=True).stdout)]


def gray_world_gains(mosaic):
    red, blue = mosaic[0::2, 0::2].mean(), mosaic[1::2, 1::2].mean()
    green = (mosaic[0::2, 1::2].mean() + mosaic[1::2, 0::2].mean()) / 2
    return np.array([green / red, 1.0, green / blue])

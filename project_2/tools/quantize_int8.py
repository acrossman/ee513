import sys
from pathlib import Path

import numpy as np
from onnxruntime.quantization import quantize_static, CalibrationDataReader

sys.path.insert(0, str(Path(__file__).resolve().parent / "figures"))
from common import CAPTURES, DERIVED, MODELS, BURSTS, GAINS_FLUORESCENT, read_raw, first_frame, black_of, onnx_planes, display
from isp.rawio import normalize_per_channel
from isp.pipeline import black_level, lens_shading, white_balance_mosaic
from isp.defects import correct_defects
from isp.burst import split_planes
from isp.synth import add_poisson_gaussian, bin_2x2, FULL_SCALE
from isp.mhc import mhc
from isp.metrics import psnr
from isp.deploy import load_session

FLOAT_PATH, INT8_PATH = MODELS / "dncnn_fitted.onnx", MODELS / "dncnn_fitted_int8.onnx"
HELD_OUT = CAPTURES / "scenes" / "IMG_20261116_154641.dng"
FITTED = {100: (0.193, 0.80), 798: (1.303, 1.60), 6399: (8.749, 19.07)}
PER_ISO, SIZE = 16, 256
REGION = np.s_[200:3272, 264:4360]
TILE, BORDER = 512, 16
SCORE_TILES = [(i, j) for i in range(3072 // TILE) for j in range(4096 // TILE) if (i + j) % 2 == 1]

m = correct_defects(black_level(read_raw(HELD_OUT), [64.009] * 4), np.load(DERIVED / "defects_dark_iso100_0.5s.npy"))
planes = [bin_2x2(p).astype(np.float32) for p in split_planes(m)]


class NoisyPatches(CalibrationDataReader):
    def __init__(self):
        rng = np.random.default_rng(19)
        batches = []
        for iso, (gain_dn, read_dn) in FITTED.items():
            for _ in range(PER_ISO):
                plane = planes[rng.integers(len(planes))]
                r, c = rng.integers(0, plane.shape[0] - SIZE), rng.integers(0, plane.shape[1] - SIZE)
                patch = plane[r:r + SIZE, c:c + SIZE] * np.exp(rng.uniform(np.log(0.05), np.log(1)))
                batches.append({"noisy": add_poisson_gaussian(patch, gain_dn / FULL_SCALE, read_dn / FULL_SCALE, rng)[None, None]})
        self.batches = iter(batches)

    def get_next(self):
        return next(self.batches, None)


quantize_static(str(FLOAT_PATH), str(INT8_PATH), NoisyPatches())
print(f"wrote {INT8_PATH.name}: {FLOAT_PATH.stat().st_size / 1024:.0f} kB float32 -> {INT8_PATH.stat().st_size / 1024:.0f} kB int8")

flat_region = np.load(DERIVED / "flat_planes.npy")[:, 100:1636, 132:2180]
sessions = {"float32": load_session(FLOAT_PATH), "int8": load_session(INT8_PATH)}
inside = np.s_[BORDER:-BORDER, BORDER:-BORDER]
print("PSNR (dB) against the average of frames 2 to 16, display image (color matrix and sRGB curve), mean over 24 tiles; int8 - float32 +/- spread / sqrt(24)")
for label, burst in BURSTS.items():
    black = black_of(burst["dark"])
    frame = normalize_per_channel(read_raw(first_frame(burst["folder"])), black)
    reference = (16 * np.load(DERIVED / f"reference_{burst['folder']}.npy") - frame) / 15
    defective = np.load(DERIVED / f"defects_{burst['dark']}.npy")[REGION]
    frame = correct_defects(np.clip(frame[REGION], 0, 1), defective)
    target = mhc(white_balance_mosaic(lens_shading(correct_defects(np.clip(reference[REGION], 0, 1), defective), flat_region), GAINS_FLUORESCENT))
    tiles = {}
    for name, session in sessions.items():
        out = mhc(white_balance_mosaic(lens_shading(onnx_planes(session, frame), flat_region), GAINS_FLUORESCENT))
        tiles[name] = np.array([psnr(display(out[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE][inside]), display(target[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE][inside]))
                                for i, j in SCORE_TILES])
    cost = tiles["int8"] - tiles["float32"]
    print(f"{label:18s} float32 {tiles['float32'].mean():6.2f}  int8 {tiles['int8'].mean():6.2f}  int8 - float32 {cost.mean():+.3f} +/- {cost.std(ddof=1) / np.sqrt(len(cost)):.3f}")

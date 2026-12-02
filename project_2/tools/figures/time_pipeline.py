import sys
import time

import numpy as np

from common import CAPTURES, DERIVED, MODELS, BURSTS, GAINS_FLUORESCENT, M, read_raw, first_frame, black_of, onnx_planes
from isp.pipeline import black_level, lens_shading, white_balance_mosaic, color_correct, srgb_curve, unsharp_mask
from isp.defects import correct_defects
from isp.mhc import mhc
from isp.nlm import nlm
from isp.deploy import load_session

RUNS = 5
DENOISER = sys.argv[1]
burst = BURSTS["ISO 6399, 1/100 s"]
path = first_frame(burst["folder"])
black = black_of(burst["dark"])
defective = np.load(DERIVED / f"defects_{burst['dark']}.npy")
flat_planes = np.load(DERIVED / "flat_planes.npy")
h = burst["h_after"] * burst["sigma"]
session = load_session(MODELS / {"float32": "dncnn_fitted.onnx", "int8": "dncnn_fitted_int8.onnx"}[DENOISER]) if DENOISER != "nlm" else None


def timed_pipeline():
    times = {}

    def stage(name, function, *args):
        t0 = time.perf_counter()
        result = function(*args)
        times[name] = time.perf_counter() - t0
        return result

    m = stage("read raw file", read_raw, path)
    m = stage("black level", black_level, m, black)
    m = stage("defect correction", correct_defects, m, defective)
    if session is not None:
        m = stage("DnCNN (ONNX)", onnx_planes, session, m)
    m = stage("lens shading", lens_shading, m, flat_planes)
    m = stage("white balance", white_balance_mosaic, m, GAINS_FLUORESCENT)
    rgb = stage("MHC demosaicing", mhc, m)
    if session is None:
        rgb = stage("non-local means", nlm, rgb, h)
    rgb = stage("color matrix", color_correct, rgb, M)
    rgb = stage("sRGB curve", srgb_curve, rgb)
    stage("unsharp mask", unsharp_mask, rgb)
    return times


timed_pipeline()
runs = [timed_pipeline() for _ in range(RUNS)]
totals = np.array([sum(r.values()) for r in runs])
print(f"{DENOISER} pipeline, {path.split('/')[-1]}, {RUNS} runs after one discarded warm-up, mean +/- standard deviation")
for name in runs[0]:
    t = np.array([r[name] for r in runs]) * 1000
    print(f"  {name:20s} {t.mean():9.0f} +/- {t.std(ddof=1):6.0f} ms   {100 * t.mean() / (1000 * totals.mean()):5.1f} %")
print(f"  total {totals.mean():.2f} +/- {totals.std(ddof=1):.2f} s")

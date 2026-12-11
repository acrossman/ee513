import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import CAPTURES, DERIVED, FIGURES, MODELS, BURSTS, GAINS_FLUORESCENT, read_raw, first_frame, black_of, display, onnx_planes
from isp.rawio import normalize_per_channel
from isp.pipeline import lens_shading, white_balance_mosaic
from isp.defects import correct_defects
from isp.mhc import mhc
from isp.nlm import nlm
from isp.metrics import psnr
from isp.deploy import load_session

REGION = np.s_[200:3272, 264:4360]
TILE, BORDER = 512, 16
SCORE_TILES = [(i, j) for i in range(3072 // TILE) for j in range(4096 // TILE) if (i + j) % 2 == 1]
CROP = np.s_[640:896, 2176:2432]
FAILURE_CROP = np.s_[2752:2880, 2176:2304]
flat_region = np.load(DERIVED / "flat_planes.npy")[:, 100:1636, 132:2180]
session = load_session(MODELS / "dncnn_fitted.onnx")


def back(mosaic):
    return mhc(white_balance_mosaic(lens_shading(mosaic, flat_region), GAINS_FLUORESCENT))


def tile_psnr(img, target):
    inside = np.s_[BORDER:-BORDER, BORDER:-BORDER]
    return np.mean([psnr(display(img[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE][inside]), display(target[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE][inside]))
                    for i, j in SCORE_TILES])


rows = {}
for label, burst in BURSTS.items():
    black = black_of(burst["dark"])
    frame = normalize_per_channel(read_raw(first_frame(burst["folder"])), black)
    reference = (16 * np.load(DERIVED / f"reference_{burst['folder']}.npy") - frame) / 15
    defective = np.load(DERIVED / f"defects_{burst['dark']}.npy")[REGION]
    frame = correct_defects(np.clip(frame[REGION], 0, 1), defective)
    reference = correct_defects(np.clip(reference[REGION], 0, 1), defective)
    target = back(reference)
    outputs = {"Noisy input": back(frame)}
    outputs["NLM"] = nlm(outputs["Noisy input"], burst["h_after"] * burst["sigma"])
    outputs["DnCNN"] = back(onnx_planes(session, frame))
    rows[label] = {"target": target, "outputs": outputs, "psnr": {name: tile_psnr(img, target) for name, img in outputs.items()}}
    print(label, "  ".join(f"{name} {value:.2f} dB" for name, value in rows[label]["psnr"].items()), flush=True)

COLUMNS = ["Noisy input", "Target average", "NLM", "DnCNN"]
fig, axs = plt.subplots(3, 4, figsize=(10, 7.9))
for r, (label, row) in enumerate(rows.items()):
    for k, name in enumerate(COLUMNS):
        ax = axs[r, k]
        img = row["target"] if name == "Target average" else row["outputs"][name]
        ax.imshow(np.clip(display(img[CROP]), 0, 1), interpolation="nearest")
        if name != "Target average":
            ax.set_title(f"{name}, {row['psnr'][name]:.1f} dB", fontsize=10)
        elif r == 0:
            ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axs[r, 0].set_ylabel(label.split(",")[0], fontsize=11)
fig.subplots_adjust(left=0.03, right=0.995, top=0.96, bottom=0.005, wspace=0.03, hspace=0.12)
fig.savefig(FIGURES / "denoise_crops.pdf", dpi=200)

row = rows["ISO 6399, 1/100 s"]
fig, axs = plt.subplots(1, 4, figsize=(10, 2.75))
for ax, name in zip(axs, COLUMNS):
    img = row["target"] if name == "Target average" else row["outputs"][name]
    ax.imshow(np.clip(display(img[FAILURE_CROP]), 0, 1), interpolation="nearest")
    ax.set_title(name, fontsize=11); ax.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.01, wspace=0.03)
fig.savefig(FIGURES / "failure_blue_cover.pdf", dpi=200)
print("wrote figures/denoise_crops.pdf and figures/failure_blue_cover.pdf")

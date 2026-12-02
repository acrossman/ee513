import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import CAPTURES, DERIVED, FIGURES, BURSTS, GAINS_FLUORESCENT, GAINS_DAYLIGHT, M, read_raw, binned, jpeg_rotation
from isp.pipeline import black_level, lens_shading, white_balance_mosaic, color_correct, srgb_curve, unsharp_mask
from isp.defects import correct_defects
from isp.mhc import mhc
from isp.nlm import nlm
import rawpy

SCENES = [("IMG_20261111_134239", "outdoor, flowers", GAINS_DAYLIGHT), ("IMG_20261111_135144", "outdoor, leaves at a window", GAINS_DAYLIGHT),
          ("IMG_20261116_154440", "indoor, balloons", GAINS_FLUORESCENT), ("IMG_20261116_154615", "indoor, books", GAINS_FLUORESCENT)]
h = BURSTS["ISO 100, 1/15 s"]["h_after"] * BURSTS["ISO 100, 1/15 s"]["sigma"]
flat_planes = np.load(DERIVED / "flat_planes.npy")
defective = np.load(DERIVED / "defects_dark_iso100_0.5s.npy")

fig, axs = plt.subplots(2, 4, figsize=(12, 6.4), gridspec_kw={"hspace": 0.06, "wspace": 0.03})
for c, (name, label, gains) in enumerate(SCENES):
    path = CAPTURES / "scenes" / f"{name}.dng"
    with rawpy.imread(str(path)) as raw:
        black = np.array(raw.black_level_per_channel, dtype=np.float64)
    raw_dn = read_raw(path)
    m = white_balance_mosaic(lens_shading(correct_defects(black_level(raw_dn, black), defective), flat_planes), gains)
    out = unsharp_mask(srgb_curve(color_correct(nlm(mhc(m), h), M)))
    k = jpeg_rotation(path.with_suffix(".jpg"))
    axs[0, c].imshow(np.rot90(srgb_curve(np.clip(binned(raw_dn / 1023), 0, 1)), k))
    axs[0, c].set_title(label, fontsize=12)
    axs[1, c].imshow(np.clip(np.rot90(out[::6, ::6], k), 0, 1))
    for ax in axs[:, c]:
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    print(name, "done", flush=True)
axs[0, 0].set_ylabel("raw", fontsize=12)
axs[1, 0].set_ylabel("after the pipeline", fontsize=12)
fig.subplots_adjust(left=0.03, right=0.99, top=0.95, bottom=0.01)
fig.savefig(FIGURES / "four_scenes.pdf", dpi=200)
print("wrote figures/four_scenes.pdf")

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import CAPTURES, DERIVED, FIGURES, BURSTS, GAINS_FLUORESCENT, M, read_raw, first_frame, black_of, binned
from isp.pipeline import black_level, lens_shading, white_balance_mosaic, color_correct, srgb_curve, unsharp_mask
from isp.defects import correct_defects
from isp.mhc import mhc
from isp.nlm import nlm

burst = BURSTS["ISO 6399, 1/100 s"]
raw_dn = read_raw(first_frame(burst["folder"]))
flat_planes = np.load(DERIVED / "flat_planes.npy")

m0 = raw_dn / 1023
m1 = correct_defects(black_level(raw_dn, black_of(burst["dark"])), np.load(DERIVED / f"defects_{burst['dark']}.npy"))
m2 = lens_shading(m1, flat_planes)
m3 = white_balance_mosaic(m2, GAINS_FLUORESCENT)
rgb4 = mhc(m3)
rgb5 = nlm(rgb4, burst["h_after"] * burst["sigma"])
out6 = unsharp_mask(srgb_curve(color_correct(rgb5, M)))

panels = [("Raw input", binned(m0)), ("1. Black level, defects", binned(m1)), ("2. Lens shading", binned(m2)),
          ("3. White balance", binned(m3)), ("4. Demosaicing (MHC)", rgb4[::6, ::6]), ("5. Denoising (NLM)", rgb5[::6, ::6])]
fig, axs = plt.subplots(2, 4, figsize=(12, 4.9), gridspec_kw={"hspace": 0.14, "wspace": 0.03})
for k, ax in enumerate(axs.ravel()):
    ax.axis("off")
    if k < len(panels):
        title, img = panels[k]
        ax.imshow(srgb_curve(np.clip(img, 0, 1)))
        ax.set_title(title, fontsize=13)
    elif k == len(panels):
        ax.imshow(np.clip(out6[::6, ::6], 0, 1))
        ax.set_title("6. Color, tone, sharpening", fontsize=13)
fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01)
fig.savefig(FIGURES / "six_stages.pdf", dpi=200)
print("wrote figures/six_stages.pdf")

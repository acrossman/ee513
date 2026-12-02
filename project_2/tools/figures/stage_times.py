import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FIGURES

NLM = {"read raw file": (79, 28), "black level": (87, 20), "defect correction": (91, 27), "lens shading": (191, 214),
       "white balance": (113, 26), "MHC demosaicing": (3786, 990), "non-local means": (388782, 81190),
       "color matrix": (601, 142), "sRGB curve": (809, 180), "unsharp mask": (343, 51)}
DNCNN = {"read raw file": (61, 11), "black level": (75, 1), "defect correction": (81, 15), "DnCNN (ONNX)": (5466, 237),
         "lens shading": (52, 3), "white balance": (109, 2), "MHC demosaicing": (2973, 75),
         "color matrix": (536, 111), "sRGB curve": (835, 40), "unsharp mask": (311, 6)}
INT8 = {"read raw file": (69, 10), "black level": (74, 1), "defect correction": (74, 6), "DnCNN (ONNX)": (2388, 166),
        "lens shading": (47, 3), "white balance": (97, 4), "MHC demosaicing": (3104, 37),
        "color matrix": (593, 102), "sRGB curve": (1231, 99), "unsharp mask": (313, 7)}
ORDER = ["read raw file", "black level", "defect correction", "DnCNN (ONNX)", "lens shading", "white balance",
         "MHC demosaicing", "non-local means", "color matrix", "sRGB curve", "unsharp mask"]
SERIES = [("pipeline with non-local means, 394.9 $\\pm$ 82.6 s", NLM, "#2a78d6"),
          ("pipeline with the DnCNN, 10.5 $\\pm$ 0.4 s", DNCNN, "#eb6834"),
          ("pipeline with the int8 DnCNN, 8.0 $\\pm$ 0.3 s", INT8, "#1baf7a")]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"

y = np.arange(len(ORDER))[::-1]
h = 0.27
fig, ax = plt.subplots(figsize=(7.5, 5.0))
for k, (label, times, color) in enumerate(SERIES):
    for yi, stage in zip(y, ORDER):
        if stage in times:
            mean, std = times[stage]
            ax.barh(yi + (1 - k) * (h + 0.02), mean / 1000, height=h, color=color, xerr=std / 1000,
                    error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2}, label=label if stage == "read raw file" else None)
ax.set_xscale("log")
ax.set_xlim(0.02, 1000)
ax.set_yticks(y, ORDER, fontsize=9, color=INK)
ax.set_xlabel("time per full frame, 4624 x 3472 (s, log scale)", fontsize=9, color=INK)
ax.xaxis.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.tick_params(colors=MUTED, labelsize=8.5)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "stage_times.pdf")
print("wrote figures/stage_times.pdf")

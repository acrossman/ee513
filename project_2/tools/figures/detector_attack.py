import numpy as np
import torch
import rawpy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights

from common import CAPTURES, DERIVED, FIGURES, MODELS, M, read_raw, onnx_planes, jpeg_rotation, gray_world_gains
from isp.pipeline import black_level, lens_shading, white_balance_mosaic, color_correct, srgb_curve, unsharp_mask
from isp.defects import correct_defects
from isp.mhc import mhc
from isp.metrics import psnr
from isp.deploy import load_session

SCENE = CAPTURES / "scenes" / "IMG_20261116_154421.dng"
THRESHOLD = 0.5
EPSILON, STEP, STEPS = 2 / 255, 0.5 / 255, 10
weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
detector = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=THRESHOLD).eval()
names = weights.meta["categories"]


def my_pipeline(path):
    with rawpy.imread(str(path)) as raw:
        black = raw.black_level_per_channel
    m = correct_defects(black_level(read_raw(path), black), np.load(DERIVED / "defects_dark_iso100_0.5s.npy"))
    flat_planes = np.load(DERIVED / "flat_planes.npy")
    gains = gray_world_gains(lens_shading(m, flat_planes))
    rgb = mhc(white_balance_mosaic(lens_shading(onnx_planes(load_session(MODELS / "dncnn_fitted.onnx"), m), flat_planes), gains))
    out = unsharp_mask(srgb_curve(color_correct(rgb, M)))
    return np.ascontiguousarray(np.rot90(out, jpeg_rotation(path.with_suffix(".jpg"))), dtype=np.float32)


def detect(img):
    with torch.no_grad():
        found = detector([torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))])[0]
    return {key: value.numpy() for key, value in found.items()}


def describe(found):
    return ", ".join(f"{names[label]} {score:.2f}" for label, score in zip(found["labels"], found["scores"]))


image = my_pipeline(SCENE)
clean = detect(image)
random_image = np.clip(image + EPSILON * np.random.default_rng(17).choice([-1.0, 1.0], image.shape).astype(np.float32), 0, 1)
x0 = torch.from_numpy(image.transpose(2, 0, 1).copy())
targets = [{"boxes": torch.from_numpy(clean["boxes"]), "labels": torch.from_numpy(clean["labels"]).long()}]
x = x0.clone()
torch.manual_seed(0)
detector.train()
for step in range(STEPS):
    x.requires_grad_(True)
    loss = sum(detector([x], targets).values())
    grad, = torch.autograd.grad(loss, x)
    with torch.no_grad():
        x = torch.min(torch.max(x + STEP * grad.sign(), x0 - EPSILON), x0 + EPSILON).clamp(0, 1)
detector.eval()
attacked = x.numpy().transpose(1, 2, 0).copy()
attacked_found = detect(attacked)
print("clean:", describe(clean))
print("random +/-2/255:", describe(detect(random_image)), f"(PSNR {psnr(random_image, image):.1f} dB)")
print("aimed +/-2/255:", describe(attacked_found), f"(PSNR {psnr(attacked, image):.1f} dB)")

H, W = image.shape[:2]
fig, axs = plt.subplots(1, 2, figsize=(10, 10 * H / W / 2 + 0.5))
for ax, img, found, title in [(axs[0], image, clean, "my pipeline"), (axs[1], attacked, attacked_found, "tampered")]:
    ax.imshow(np.clip(img[::2, ::2], 0, 1))
    for (x_0, y_0, x_1, y_1), label, score in zip(found["boxes"] / 2, found["labels"], found["scores"]):
        ax.add_patch(Rectangle((x_0, y_0), x_1 - x_0, y_1 - y_0, fill=False, edgecolor="#ff3b30", linewidth=1.5))
        ax.text(x_0 + 8, y_0 + 8, f"{names[label]} {score:.2f}", color="white", fontsize=7.5, va="top",
                bbox={"facecolor": "#ff3b30", "edgecolor": "none", "pad": 1.2})
    ax.set_title(f"{title}: {len(found['scores'])} objects", fontsize=11)
    ax.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.005, wspace=0.03)
fig.savefig(FIGURES / "detector_attack.pdf", dpi=200)
print("wrote figures/detector_attack.pdf")

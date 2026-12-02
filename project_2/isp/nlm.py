import numpy as np
import cv2

PATCH = 7
SEARCH = 21


def nlm(img, h, patch=PATCH, search=SEARCH):
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 2:
        return nlm(img[:, :, None], h, patch, search)[:, :, 0]

    H, W, C = img.shape
    reach = search // 2
    padded = np.pad(img, ((reach, reach), (reach, reach), (0, 0)), mode="reflect")

    total = np.zeros_like(img)
    weight_sum = np.zeros((H, W), dtype=np.float32)

    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            neighbor = padded[reach + dy:reach + dy + H, reach + dx:reach + dx + W]
            pixel_distance = ((img - neighbor) ** 2).mean(axis=2)
            patch_distance = cv2.blur(pixel_distance, (patch, patch), borderType=cv2.BORDER_REFLECT)
            weight = np.exp(-patch_distance / h ** 2)
            total += weight[:, :, None] * neighbor
            weight_sum += weight

    return total / weight_sum[:, :, None]


def nlm_planes(mosaic, h, patch=PATCH, search=SEARCH):
    out = np.zeros(mosaic.shape, dtype=np.float32)
    for row, col in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        out[row::2, col::2] = nlm(mosaic[row::2, col::2], h, patch, search)
    return out

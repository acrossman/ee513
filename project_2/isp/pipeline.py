import cv2
import numpy as np

from isp.burst import merge_planes, split_planes
from isp.rawio import SATURATION, normalize_per_channel


def black_level(mosaic, black):
    return np.clip(normalize_per_channel(mosaic, black), 0, 1)


def normalized_flat(flat_mosaic):
    planes = split_planes(flat_mosaic)
    H, W = planes.shape[1:]
    center = planes[:, H // 2 - H // 20:H // 2 + H // 20, W // 2 - W // 20:W // 2 + W // 20]
    return planes / center.mean(axis=(1, 2))[:, None, None]


def lens_shading(mosaic, flat_planes):
    return merge_planes(split_planes(mosaic) / flat_planes)


def white_balance_mosaic(mosaic, gains):
    out = mosaic.astype(np.float64).copy()
    out[0::2, 0::2] *= gains[0]
    out[0::2, 1::2] *= gains[1]
    out[1::2, 0::2] *= gains[1]
    out[1::2, 1::2] *= gains[2]
    return np.clip(out, 0, 1)


SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])
XYZ_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ)

BRADFORD = np.array([[ 0.8951, 0.2664, -0.1614],
                     [-0.7502, 1.7135,  0.0367],
                     [ 0.0389, -0.0685, 1.0296]])
D50 = np.array([0.9642, 1.0, 0.8249])
D65 = np.array([0.95047, 1.0, 1.08883])
D50_TO_D65 = np.linalg.inv(BRADFORD) @ np.diag((BRADFORD @ D65) / (BRADFORD @ D50)) @ BRADFORD


def color_correct(rgb, camera_to_xyz, adapt=True):
    xyz = rgb @ camera_to_xyz.T
    if adapt:
        xyz = xyz @ D50_TO_D65.T
    return np.clip(xyz @ XYZ_TO_SRGB.T, 0, 1)


def srgb_curve(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def s_curve(x):
    x = np.clip(x, 0, 1)
    s = 1 / (1 + np.exp(-8 * (x - 0.5)))
    s0 = 1 / (1 + np.exp(4))
    s1 = 1 / (1 + np.exp(-4))
    return (s - s0) / (s1 - s0)


def unsharp_mask(img, sigma=1.2, amount=0.6):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img + amount * (img - blur), 0, 1)

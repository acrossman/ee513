import cv2
import numpy as np

from isp.nlm import nlm, nlm_planes


def step_image():
    img = np.full((96, 96), 0.3, dtype=np.float32)
    img[:, 48:] = 0.7
    img[30:60, 15:30] = 0.5
    return img


def test_nlm_keeps_a_constant_image():
    img = np.full((40, 40, 3), 0.4, dtype=np.float32)
    assert np.allclose(nlm(img, 0.05), img)


def test_nlm_reduces_noise_and_keeps_the_edge():
    rng = np.random.default_rng(0)
    clean = step_image()
    noisy = clean + rng.normal(0, 0.05, clean.shape).astype(np.float32)
    out = nlm(noisy, 0.05)
    assert np.sqrt(np.mean((out - clean) ** 2)) < np.sqrt(np.mean((noisy - clean) ** 2)) / 3
    assert abs(out[45, 44] - 0.3) < 0.05 and abs(out[45, 51] - 0.7) < 0.05


def test_nlm_matches_opencv():
    rng = np.random.default_rng(1)
    noisy = np.clip(step_image() + rng.normal(0, 0.05, (96, 96)), 0, 1)
    as_bytes = np.round(noisy * 255).astype(np.uint8)
    theirs = cv2.fastNlMeansDenoising(as_bytes, None, h=0.05 * 255, templateWindowSize=7, searchWindowSize=21) / 255
    mine = nlm(as_bytes / 255, 0.05)
    inside = np.s_[16:-16, 16:-16]
    assert np.mean(np.abs(mine - theirs)[inside]) < 0.05 / 20


def test_nlm_planes_keeps_the_bayer_planes_apart():
    mosaic = np.zeros((40, 40), dtype=np.float32)
    mosaic[0::2, 0::2], mosaic[0::2, 1::2], mosaic[1::2, 0::2], mosaic[1::2, 1::2] = 0.1, 0.4, 0.5, 0.9
    assert np.allclose(nlm_planes(mosaic, 0.05), mosaic)

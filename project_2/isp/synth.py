import numpy as np

from isp.rawio import SATURATION

K_ISO45 = 0.07024
READ_NOISE_E = 7.09
BLACK = 64.009
FULL_SCALE = SATURATION - BLACK


def conversion_gain(iso):
    return K_ISO45 * iso / 45


def add_poisson_gaussian(clean, shot_gain, read_std, rng):
    counts = rng.poisson(np.clip(clean, 0, None) / shot_gain)
    noisy = shot_gain * counts + rng.normal(0, read_std, clean.shape)
    return np.clip(noisy, 0, 1).astype(np.float32)


def project1_model(iso):
    K = conversion_gain(iso)
    return K / FULL_SCALE, K * READ_NOISE_E / FULL_SCALE


def add_sensor_noise(clean, iso, rng):
    return add_poisson_gaussian(clean, *project1_model(iso), rng)


def model_variance(level, shot_gain, read_std):
    return shot_gain * np.clip(level, 0, None) + read_std ** 2


def predicted_variance(level, iso):
    return model_variance(level, *project1_model(iso))


def bin_2x2(plane):
    H, W = plane.shape[0] // 2 * 2, plane.shape[1] // 2 * 2
    p = plane[:H, :W]
    return (p[0::2, 0::2] + p[0::2, 1::2] + p[1::2, 0::2] + p[1::2, 1::2]) / 4

import numpy as np

from isp.pipeline import D50, D50_TO_D65, D65, color_correct, s_curve, srgb_curve, unsharp_mask


def test_bradford_takes_d50_white_to_d65_white():
    assert np.allclose(D50_TO_D65 @ D50, D65, atol=1e-4)


def test_color_correct_keeps_d50_white_neutral_after_adaptation():
    camera_to_xyz = np.diag(D50)
    out = color_correct(np.ones((1, 1, 3)) * 0.5, camera_to_xyz, adapt=True)
    assert np.allclose(out, 0.5, atol=2e-3)


def test_srgb_curve_ends_and_join():
    assert srgb_curve(0.0) == 0 and np.isclose(srgb_curve(1.0), 1)
    below, above = srgb_curve(0.0031308 - 1e-9), srgb_curve(0.0031308 + 1e-9)
    assert abs(above - below) < 1e-6


def test_s_curve_ends_middle_and_order():
    x = np.linspace(0, 1, 101)
    y = s_curve(x)
    assert np.isclose(y[0], 0) and np.isclose(y[-1], 1) and np.isclose(y[50], 0.5)
    assert np.all(np.diff(y) > 0)


def test_unsharp_mask_keeps_a_constant_image():
    img = np.full((32, 32, 3), 0.4)
    assert np.allclose(unsharp_mask(img), img)

import numpy as np

from isp.synth import FULL_SCALE, add_sensor_noise, bin_2x2, conversion_gain, predicted_variance


def test_conversion_gain_scales_with_iso():
    assert np.isclose(conversion_gain(450), 10 * conversion_gain(45))


def test_added_noise_matches_the_model():
    rng = np.random.default_rng(0)
    clean = np.full((400, 400), 0.2)
    noisy = add_sensor_noise(clean, 798, rng)
    assert abs(noisy.mean() - 0.2) < 1e-3
    assert abs(noisy.var() / predicted_variance(0.2, 798) - 1) < 0.03


def test_zero_signal_gives_read_noise_only_before_clipping():
    expected = (conversion_gain(6399) * 7.09 / FULL_SCALE) ** 2
    assert np.isclose(predicted_variance(0.0, 6399), expected)


def test_bin_2x2_averages_blocks():
    plane = np.arange(16, dtype=float).reshape(4, 4)
    assert np.allclose(bin_2x2(plane), [[2.5, 4.5], [10.5, 12.5]])

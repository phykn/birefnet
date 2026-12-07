import numpy as np
import pytest

from src.data.augment import (
    apply_blur,
    apply_gamma,
    apply_noise,
    apply_shading,
    hide_edges,
    rotate_flip,
)


def test_hidden_edges():
    x = np.zeros((200, 200), np.uint8)
    mask = np.ones_like(x)
    for _ in range(10):
        _, m = hide_edges(x, mask)
        assert (m != 255).sum() >= mask.size / 2


@pytest.mark.parametrize("rotation", range(4))
@pytest.mark.parametrize("horizontal", range(2))
def test_rotate_flip_applies_same_transform(monkeypatch, rotation, horizontal):
    image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    mask = np.arange(8 * 8, dtype=np.uint8).reshape(8, 8, 1)
    cut = np.eye(8, dtype=np.uint8)
    values = iter((rotation, horizontal))
    monkeypatch.setattr(np.random, "randint", lambda *_: next(values))
    for got, source in zip(rotate_flip(image, mask, cut), (image, mask, cut)):
        expected = np.rot90(source, k=rotation, axes=(0, 1))
        if horizontal:
            expected = np.flip(expected, axis=1)
        assert np.array_equal(got, expected) and got.flags["C_CONTIGUOUS"]


def test_gamma_bends_midtones_and_keeps_ends(monkeypatch):
    monkeypatch.setattr("random.uniform", lambda low, high: np.log(2.0))
    result = apply_gamma(np.array([0, 128, 255], np.uint8), (2.0, 2.0))
    assert result.tolist() == [0, 64, 255]


def test_illumination_ramps_across_the_image(monkeypatch):
    values = iter((0.0, 0.3))
    monkeypatch.setattr("random.uniform", lambda low, high: next(values))
    result = apply_shading(np.full((4, 5), 100, np.uint8), 0.3)
    assert np.all(result[:, 0] == 70) and np.all(result[:, -1] == 130)
    assert np.all(result[:, 2] == 100)


def test_blur_softens_a_step_edge(monkeypatch):
    monkeypatch.setattr("random.uniform", lambda low, high: 1.0)
    image = np.zeros((9, 9), np.uint8)
    image[:, 5:] = 200
    result = apply_blur(image, 1.0)
    assert 0 < result[4, 4] < result[4, 5] < 200
    assert result[4, 0] == 0 and result[4, -1] == 200


def test_noise_adds_grain_of_the_drawn_strength(monkeypatch):
    monkeypatch.setattr("random.uniform", lambda low, high: 0.05)
    result = apply_noise(np.full((200, 200), 128, np.uint8), 0.05).astype(np.float32)
    assert abs(result.mean() - 128) < 1
    assert abs(result.std() - 0.05 * 255) < 0.5


def test_zero_blur_and_noise_keep_the_image():
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    np.testing.assert_array_equal(apply_blur(image, 0.0), image)
    np.testing.assert_array_equal(apply_noise(image, 0.0), image)

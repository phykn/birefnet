import cv2
import numpy as np

from src.data.model_input import fit_image, restore_logits, stretch_contrast


def test_stretch_ignores_gain_and_offset():
    rng = np.random.default_rng(0)
    image = rng.normal(120, 20, (64, 80)).clip(0, 255).astype(np.uint8)
    changed = np.rint(image * 0.8 + 30).astype(np.uint8)
    diff = stretch_contrast(image).astype(int) - stretch_contrast(changed).astype(int)
    assert np.abs(diff).max() <= 3


def test_fit_and_restore_keep_shape_and_position():
    image = np.zeros((300, 500), np.uint8)
    tensor, fit = fit_image(image)
    assert tensor.shape == (3, 1024, 1024)
    source = np.zeros((300, 500), np.float32)
    source[100:150, 200:260] = 1
    padded = fit.pad(fit.resize(source, cv2.INTER_LINEAR))
    logits = np.stack([padded, 1 - padded])
    restored = restore_logits(logits, fit)[0]
    assert restored.shape == (300, 500)
    assert restored[110:140, 210:250].min() > 0.9
    assert restored[:90].max() < 0.1 and restored[:, :190].max() < 0.1

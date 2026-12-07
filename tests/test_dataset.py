import random

import numpy as np
from PIL import Image

from src.config import load_config
from src.data.augment import pick_crop
from src.data.dataset import MaskDataset
from src.data.io import pair_files, read_sample
from src.data.model_input import fit_image
from tests.helpers import write, write_labels


def test_dataset_and_crop(tmp_path):
    write(tmp_path)
    data = pair_files(tmp_path / "image", tmp_path / "mask")
    cfg = load_config()
    cfg.train.crop = 1024
    cfg.augment.zoom = [1, 1]
    for k in ("gamma", "shading", "blur", "noise", "hide_edges"):
        getattr(cfg.augment, k).p = 0
    sample = MaskDataset(data, cfg)[0]
    image, _ = read_sample(data[0], 4)
    expected, _ = fit_image(image)
    variants = [np.rot90(expected, k, axes=(1, 2)) for k in range(4)]
    variants += [x[:, :, ::-1] for x in variants]
    assert any(np.max(abs(sample["image"] - v)) <= 1.0e-5 for v in variants)
    for crop in (512, 1024):
        _, _, side = pick_crop(image.shape, [1, 1], crop, None)
        assert crop / side == 1024 / max(image.shape)
    cfg.train.crop = 512
    assert MaskDataset(data, cfg)[0]["image"].shape == (3, 512, 512)
    gray = np.arange(80 * 120, dtype=np.uint8).reshape(80, 120)
    Image.fromarray(gray).save(data[0][0])
    Image.fromarray(np.zeros_like(gray)).save(data[0][1])
    cfg.train.crop = 1024
    assert (MaskDataset(data, cfg)[0]["mask"] == 255).any()


def test_label_crop_and_shared_transforms(tmp_path):
    write(tmp_path)
    write_labels(tmp_path, lambda mask: mask > 0)
    data = pair_files(tmp_path / "image", tmp_path / "mask", tmp_path / "label")
    cfg = load_config()
    cfg.train.crop = 256
    cfg.augment.hide_edges.p = 0.5
    for seed in range(10):
        random.seed(seed)
        np.random.seed(seed)
        sample = MaskDataset(data, cfg)[seed % len(data)]
        painted = sample["label"] != 255
        assert (sample["label"][painted] == sample["mask"][painted]).all()
    single = np.full((256, 256), 255, np.uint8)
    single[200, 30] = 2
    Image.fromarray(single).save(data[0][2])
    for key in ("shading", "blur", "noise", "hide_edges"):
        getattr(cfg.augment, key).p = 0
    cfg.augment.zoom = [2.0, 2.0]
    for seed in range(20):
        random.seed(seed)
        np.random.seed(seed)
        assert (MaskDataset(data, cfg)[0]["label"] != 255).any()

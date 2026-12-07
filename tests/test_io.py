import numpy as np
import pytest
from PIL import Image

from src.data.io import pair_files, read_image, read_sample
from tests.helpers import write, write_labels


def test_io(tmp_path):
    write(tmp_path)
    (tmp_path / "image/.DS_Store").write_bytes(b"")
    (tmp_path / "image/._sample_01.png").write_bytes(b"")
    data = pair_files(tmp_path / "image", tmp_path / "mask")
    assert len(data) == 4
    image, mask = read_sample(data[0], 4)
    assert image.ndim == 2 and mask.max() == 3
    p = tmp_path / "deep.tif"
    Image.fromarray(np.array([[0, 32768, 65535]], np.uint16)).save(p)
    assert read_image(p).tolist() == [[0, 128, 255]]
    Image.fromarray(np.full(image.shape, 7, np.uint8)).save(data[0][1])
    with pytest.raises(ValueError, match="sample_01"):
        read_sample(data[0], 4)
    Image.fromarray(np.zeros((2, 2), np.uint8)).save(data[0][1])
    with pytest.raises(ValueError, match="sample_01"):
        read_sample(data[0], 4)
    Image.fromarray(np.zeros((*image.shape, 3), np.uint8)).save(data[0][1])
    with pytest.raises(ValueError, match="mode RGB"):
        read_sample(data[0], 4)
    Image.fromarray(image).save(tmp_path / "image/sample_01.jpg")
    with pytest.raises(ValueError, match="Duplicate"):
        pair_files(tmp_path / "image", tmp_path / "mask")
    (tmp_path / "image/sample_01.jpg").unlink()
    (tmp_path / "mask/sample_01.png").unlink()
    with pytest.raises(ValueError, match="sample_01"):
        pair_files(tmp_path / "image", tmp_path / "mask")


def test_three_folders(tmp_path):
    write(tmp_path)
    write_labels(tmp_path, lambda mask: np.ones(mask.shape, bool))
    data = pair_files(tmp_path / "image", tmp_path / "mask", tmp_path / "label")
    assert len(data) == 4 and all(len(pair) == 3 for pair in data)
    (tmp_path / "label/sample_02.png").unlink()
    with pytest.raises(ValueError, match=r"missing_labels=\['sample_02'\]"):
        pair_files(tmp_path / "image", tmp_path / "mask", tmp_path / "label")
    mask = np.asarray(Image.open(tmp_path / "mask/sample_01.png"))
    Image.fromarray(np.full(mask.shape, 9, np.uint8)).save(
        tmp_path / "label/sample_02.png"
    )
    data = pair_files(tmp_path / "image", tmp_path / "mask", tmp_path / "label")
    with pytest.raises(ValueError, match="sample_02"):
        read_sample(data[1], 4)

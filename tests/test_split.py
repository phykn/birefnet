import pytest

from src.data import split
from src.data.io import pair_files
from tests.helpers import write, write_labels


def test_split_restore(tmp_path):
    write(tmp_path)
    data = pair_files(tmp_path / "image", tmp_path / "mask")
    s = split.split_pairs(data, 0.25)
    split.write_split_csv(s, tmp_path)
    assert split.read_split_csv(data, tmp_path) == s
    with pytest.raises(RuntimeError):
        split.read_split_csv(data[:-1], tmp_path)


def test_label_split_columns(tmp_path):
    write(tmp_path)
    write_labels(tmp_path, lambda mask: mask > 0)
    two = pair_files(tmp_path / "image", tmp_path / "mask")
    three = pair_files(tmp_path / "image", tmp_path / "mask", tmp_path / "label")
    s2, s3 = split.split_pairs(two, 0.25), split.split_pairs(three, 0.25)
    for name in ("train", "valid"):
        assert [p[0] for p in s2[name]] == [p[0] for p in s3[name]]
    split.write_split_csv(s3, tmp_path)
    assert (tmp_path / "train.csv").read_text().splitlines()[0] == "image,mask,label"
    assert split.read_split_csv(three, tmp_path) == s3
    with pytest.raises(RuntimeError, match="label"):
        split.read_split_csv(two, tmp_path)

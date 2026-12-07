import numpy as np
import pytest
import torch

from src.predict import plan_tiles, predict, weigh_tile
from tests.helpers import Tiny


@pytest.mark.parametrize("shape", [(1, 3), (17, 29), (64, 64)])
def test_tiles_cover_every_pixel_with_positive_weight(shape):
    height, width = shape
    weight = np.zeros(shape, dtype=np.float32)
    for tile in plan_tiles(height, width, 4):
        assert 0 <= tile.top < tile.bottom <= height
        assert 0 <= tile.left < tile.right <= width
        blend = weigh_tile(tile)
        assert np.isfinite(blend).all() and (blend > 0).all()
        weight[tile.top : tile.bottom, tile.left : tile.right] += blend
    assert (weight > 0).all()


def test_tile_blending_preserves_constant_logits():
    model = Tiny()
    with torch.no_grad():
        model.decoder.weight.zero_()
        model.decoder.bias.copy_(torch.tensor([-2.0, 0.0, 1.0, 3.0]))
    image = np.arange(17 * 29, dtype=np.uint8).reshape(17, 29)
    result = predict(model, image, tiles=(1, 3))
    expected = np.broadcast_to(np.array([-2, 0, 1, 3])[:, None, None], (4, 17, 29))
    np.testing.assert_allclose(result["logits"], expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result["probs"].sum(axis=0), 1, atol=1e-6)
    assert (result["classes"] == 3).all()

import pytest
import torch

from src.config import load_config, resolve
from src.model.checkpoint import (
    SEGMENTATION_HEADS,
    build_model,
    load_base,
    load_model,
    load_trained,
    select_trained,
)
from src.train.loss import TrainLoss
from src.train.schedule import cosine_schedule
from src.train.trainer import Trainer

needs_weight = pytest.mark.skipif(
    not resolve(load_config().model.weight).is_file(), reason="base weight unavailable"
)


@needs_weight
def test_real_model_keys_step_and_roundtrip(tmp_path):
    cfg = load_config()
    cfg.model.classes = 3
    cfg.loss.boundary = 0.5
    cfg.loss.label_blur = 1.0
    cfg.loss.teacher_start = 1
    cfg.train.steps = 4
    cfg.train.warmup = 0
    cfg.train.accum = 1
    cfg.train.crop = 64
    model = build_model(cfg.model.classes, cfg.model.weight, auxiliary=True)
    base = torch.load(resolve(cfg.model.weight), weights_only=True, map_location="cpu")
    current = model.state_dict()
    replaced = []
    for key, value in base.items():
        if key.rsplit(".", 1)[0] in SEGMENTATION_HEADS:
            assert value.shape[0] == 1 and current[key].shape[0] == cfg.model.classes
            replaced.append(key)
        else:
            torch.testing.assert_close(current[key], value, atol=0, rtol=0)
    assert len(replaced) == 8
    key = "bb.patch_embed.proj.weight"
    broken = dict(base)
    broken.pop(key)
    with pytest.raises(RuntimeError, match=key):
        load_base(model, broken)
    broken[key] = base[key][:1]
    with pytest.raises(RuntimeError, match=key):
        load_base(model, broken)
    del base, broken
    trained = select_trained(current)
    trained.pop(next(iter(trained)))
    with pytest.raises(RuntimeError):
        load_trained(model, trained)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.train.lr)
    sch = cosine_schedule(opt, 4, cfg.train.min_lr)
    batch = {
        "image": torch.randn(1, 3, 64, 64),
        "mask": torch.randint(0, 3, (1, 64, 64)),
        "cut": torch.zeros(1, 1, 64, 64),
    }
    batch["mask"][:, :4] = 255
    t = Trainer(model, [batch], [], TrainLoss(cfg), opt, sch, tmp_path, cfg)
    t.global_step = 2
    values, updated = t.step()
    assert updated and t.global_step == 3
    assert all(torch.isfinite(torch.tensor(v)) for v in values.values())
    assert values["aux"] > 0 and values["boundary"] > 0
    assert model.decoder.gdt_convs_pred_2[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.bb.parameters())
    t.save()
    model.eval()
    with t.ema.applied(), torch.no_grad():
        expected = model(batch["image"]).logits[-1]
    del t, opt, sch, model
    restored = load_model(tmp_path / "weights/last.pth", torch.device("cpu"))
    with torch.no_grad():
        actual = restored(batch["image"]).logits[-1]
    torch.testing.assert_close(actual, expected)

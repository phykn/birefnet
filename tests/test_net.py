import torch

from src.model import BiRefNet
from tests.helpers import TinyBackbone, make_loss


def test_auxiliary_is_optional_and_backpropagates(monkeypatch):
    monkeypatch.setattr("src.model.net.build_large", TinyBackbone)
    m = BiRefNet(4, channels=[32, 16, 8, 4])
    x = torch.randn(1, 3, 64, 64)
    torch.manual_seed(19)
    plain = m(x)
    assert plain.gdt is None
    m.auxiliary = True
    torch.manual_seed(19)
    aux = m(x)
    assert aux.gdt is not None
    for a, b in zip(plain.logits, aux.logits):
        torch.testing.assert_close(a, b)
    _, loss = make_loss(aux=1)(aux, {"mask": torch.zeros(1, 64, 64, dtype=torch.long)})
    loss.backward()
    assert m.decoder.gdt_convs_pred_2[0].weight.grad.abs().sum() > 0
    assert all(not t.requires_grad for t in aux.gdt[1])
    m.eval()
    assert m(x).gdt is None

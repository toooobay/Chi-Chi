import torch

from model import EmotionHead


def test_head_shapes_and_pooling_equivalence():
    head = EmotionHead().eval()
    hs = torch.randn(2, 13, 50, 768)
    # pooling per layer first (cached features) == pooling after the weighted sum (live model)
    a = head(hs.mean(dim=2))
    w = head.layer_weights().view(1, -1, 1, 1)
    b = head.mlp((w * hs).sum(dim=1).mean(dim=1))
    assert a.shape == (2, 6)
    assert torch.allclose(a, b, atol=1e-5)

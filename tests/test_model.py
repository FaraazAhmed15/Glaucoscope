import torch
import torch.nn as nn

from src.models.cnn import GlaucoCNN, count_params


def test_output_shape_and_finite():
    m = GlaucoCNN().eval()
    out = m(torch.rand(2, 3, 512, 512))
    assert out.shape == (2,)
    assert torch.isfinite(out).all()


def test_eval_is_deterministic():
    m = GlaucoCNN().eval()
    x = torch.rand(2, 3, 512, 512)
    assert torch.equal(m(x), m(x))


def test_gradients_flow_to_all_parameters():
    m = GlaucoCNN().train()
    loss = nn.BCEWithLogitsLoss()(m(torch.rand(4, 3, 512, 512)), torch.tensor([0., 1., 0., 1.]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_model_is_small():
    assert count_params(GlaucoCNN()) < 3_000_000


def test_can_overfit_tiny_batch():
    torch.manual_seed(0)
    m = GlaucoCNN(dropout=0.0).train()
    x, y = torch.rand(4, 3, 128, 128), torch.tensor([0., 1., 0., 1.])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    first = None
    for _ in range(40):
        opt.zero_grad()
        loss = loss_fn(m(x), y)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5, "model can't even fit 4 images"
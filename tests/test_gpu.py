import pytest


@pytest.mark.gpu
def test_cuda_available():
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available()

"""BatchNorm folding must reproduce the PyTorch network exactly, or the export is wrong."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.torch_mlp import TorchMLP, fold_batchnorm  # noqa: E402


def test_folded_layers_match_torch_eval_output():
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(6, 8), torch.nn.BatchNorm1d(8), torch.nn.ReLU(), torch.nn.Dropout(0.5),
        torch.nn.Linear(8, 3),
    )
    net.train()
    net(torch.randn(64, 6) * 3 + 1)  # populate running stats
    net.eval()

    x = torch.randn(10, 6)
    expected = net(x).detach().double().numpy()

    out = x.double().numpy()
    layers = fold_batchnorm(net)
    for i, (W, b) in enumerate(layers):
        out = out @ W + b
        if i < len(layers) - 1:
            out = np.maximum(out, 0)
    np.testing.assert_allclose(out, expected, atol=1e-5)


def test_torch_mlp_learns_a_separable_problem():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (100, 4)), rng.normal(2, 1, (100, 4))]).astype(np.float32)
    y = np.repeat([0, 1], 100)
    model = TorchMLP(hidden=(16,), epochs=30, batch_size=32).fit(X, y)
    assert np.mean(model.predict(X) == y) > 0.95

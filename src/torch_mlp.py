"""
Optional PyTorch trainer for the gesture MLP (`train_gesture_model.py --backend torch`).

Trains Linear -> BatchNorm -> ReLU -> Dropout blocks with AdamW and a one-cycle
schedule, then folds each BatchNorm into the Linear before it. The result is a
plain dense ReLU network, so it saves to the same dense-mlp-v2 JSON and runs on
the existing numpy / browser forward pass with no runtime change.

PyTorch is only needed to train: `pip install torch`.
"""

from __future__ import annotations

import numpy as np

from src.model_io import DenseMLP


class TorchMLP:
    """sklearn-style fit / predict_proba around a PyTorch MLP."""

    def __init__(
        self,
        hidden: tuple[int, ...] = (256, 256),
        *,
        dropout: float = 0.2,
        epochs: int = 50,
        batch_size: int = 256,
        max_lr: float = 3e-3,
        weight_decay: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_lr = max_lr
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLP":
        try:
            import torch
            from torch import nn
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("--backend torch needs PyTorch: pip install torch") from exc

        torch.manual_seed(self.random_state)
        self.classes_ = np.unique(y)
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale < 1e-8] = 1.0
        Xt = torch.tensor((X - mean) / scale, dtype=torch.float32)
        yt = torch.tensor(np.searchsorted(self.classes_, y), dtype=torch.long)

        blocks: list[nn.Module] = []
        width = X.shape[1]
        for size in self.hidden:
            blocks += [nn.Linear(width, size), nn.BatchNorm1d(size), nn.ReLU(), nn.Dropout(self.dropout)]
            width = size
        net = nn.Sequential(*blocks, nn.Linear(width, len(self.classes_)))

        steps = self.epochs * -(-len(yt) // self.batch_size)
        opt = torch.optim.AdamW(net.parameters(), lr=self.max_lr / 3, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.max_lr, total_steps=steps)
        loss_fn = nn.CrossEntropyLoss()
        net.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(yt))
            for start in range(0, len(yt), self.batch_size):
                batch = order[start : start + self.batch_size]
                if len(batch) < 2:  # BatchNorm cannot train on one row
                    continue
                loss = loss_fn(net(Xt[batch]), yt[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()

        net.eval()
        self.dense_ = DenseMLP(fold_batchnorm(net), list(self.classes_), mean=mean, scale=scale)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.dense_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def fold_batchnorm(net) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Eval-mode Linear(+BatchNorm) pairs -> [(W, b)] with W shaped (in, out).

    BatchNorm in eval mode is y = (x - mu) / sqrt(var + eps) * gamma + beta,
    an affine map, so it merges into the preceding Linear exactly.
    """
    from torch import nn

    layers: list[tuple[np.ndarray, np.ndarray]] = []
    modules = list(net)
    for i, module in enumerate(modules):
        if not isinstance(module, nn.Linear):
            continue
        W = module.weight.detach().double().numpy().T.copy()
        b = module.bias.detach().double().numpy().copy()
        nxt = modules[i + 1] if i + 1 < len(modules) else None
        if isinstance(nxt, nn.BatchNorm1d):
            k = (nxt.weight / (nxt.running_var + nxt.eps).sqrt()).detach().double().numpy()
            W *= k
            b = (b - nxt.running_mean.detach().double().numpy()) * k + nxt.bias.detach().double().numpy()
        layers.append((W, b))
    return layers

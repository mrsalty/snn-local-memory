"""Convergent linear probe: multinomial logistic regression with bias (L-BFGS).

Fixed recipe (predeclared in ``docs/experiments/team_cifar_standard_layer_local.md``):

* features standardised with the training split's mean / std (std < 1e-6 -> 1);
* loss = mean cross-entropy(X W + b) + (lam / 2) ||W||^2 (bias not penalised);
* full-batch L-BFGS (strong Wolfe, history 20, lr 1), up to ``max_iter`` iterations,
  tolerance_grad 1e-5, tolerance_change 1e-9, fp32;
* lam in ``LAMBDAS``, fitted from the largest to the smallest with warm start;
  lam chosen by validation accuracy; every other split is reported at that lam.
"""

import time

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

LAMBDAS = (1e-2, 1e-3, 1e-4)
MAX_ITER = 500
RECIPE = {"probe": "multinomial logistic regression + bias, standardised, L-BFGS full batch",
          "lambdas": list(LAMBDAS), "max_iter_per_lambda": MAX_ITER,
          "select": "val accuracy", "warm_start": "largest lam first"}


def _acc(x: Tensor, y: Tensor, w: Tensor, b: Tensor) -> float:
    correct = 0
    for xs, ys in zip(x.split(5000), y.split(5000)):
        correct += int(((xs @ w + b).argmax(1) == ys).sum())
    return 100 * correct / len(x)


def logistic_probe(h_train: Tensor, y_train: Tensor, evals: dict[str, tuple[Tensor, Tensor]],
                   *, device="cpu", lambdas=LAMBDAS, max_iter: int = MAX_ITER,
                   select: str = "val") -> dict:
    t0 = time.time()
    s1 = torch.zeros(h_train.shape[1], dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    for part in h_train.split(5000):
        s1 += part.double().sum(0)
        s2 += part.double().pow(2).sum(0)
    n = len(h_train)
    mean = s1 / n
    std = ((s2 - n * mean * mean).clamp_min(0) / (n - 1)).sqrt()
    std = torch.where(std > 1e-6, std, torch.ones_like(std))
    mean, std = mean.float().to(device), std.float().to(device)

    def prep(h: Tensor) -> Tensor:  # chunked to keep the peak memory at one fp32 copy
        out = torch.empty(h.shape, dtype=torch.float32, device=device)
        for i in range(0, len(h), 5000):
            out[i:i + 5000] = (h[i:i + 5000].to(device).float() - mean) / std
        return out

    x = prep(h_train)
    y = y_train.to(device)
    ev = {k: (prep(h), t.to(device)) for k, (h, t) in evals.items()}
    w = torch.zeros(x.shape[1], 10, device=device, requires_grad=True)
    b = torch.zeros(10, device=device, requires_grad=True)
    per_lam = []
    best = None
    for lam in lambdas:
        opt = torch.optim.LBFGS([w, b], lr=1, max_iter=max_iter, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-5,
                                tolerance_change=1e-9)

        def closure():
            opt.zero_grad()
            loss = cross_entropy(x @ w + b, y) + 0.5 * lam * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            loss = float(cross_entropy(x @ w + b, y) + 0.5 * lam * (w * w).sum())
            gnorm = float(torch.cat([w.grad.flatten(), b.grad.flatten()]).norm())
            row = {"lam": lam, "loss": loss, "grad_norm": gnorm,
                   "n_iter": opt.state[opt._params[0]]["n_iter"],
                   "train": _acc(x, y, w, b)}
            for k, (hx, hy) in ev.items():
                row[k] = _acc(hx, hy, w, b)
        per_lam.append(row)
        if best is None or row[select] > best[select]:
            best = row
    out = {k: v for k, v in best.items()}
    out["per_lambda"] = per_lam
    out["lam_at_grid_edge"] = best["lam"] in (max(lambdas), min(lambdas))
    out["probe_seconds"] = time.time() - t0
    del x, ev
    return out

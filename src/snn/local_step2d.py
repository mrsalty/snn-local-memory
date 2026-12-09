"""Step 2D: moving input (EMA target copy) and alternative local objectives (CIFAR-10).

See ``docs/experiments/team_cifar_step2d_protocol.md``.  Builds on ``snn.local_std`` and
``snn.local_joint`` without changing them.  Everything runs under ``torch.no_grad``; a
layer's filters only ever receive an error computed from its own output and its own local
head / objective (no autograd, no cross-layer gradient).

Local objectives (``objective``), all with one linear F -> 10 head per layer:

* ``pred``       the step-2B rule (``local_joint.layer_step``, called unchanged);
* ``frozenhead`` the head H is a fixed random projection ``N(0, 1) / sqrt(F)`` (never
                 updated); the layer receives ``d_fs = e H^T`` (B = H^T, fixed);
* ``predsim``    ``L = (1 - beta) CE + beta L_sim`` (Nokland & Eidnes 2019) with the
                 similarity term on the layer's standardised readout features ``fs``;
                 ``d_fs = (1 - beta) e B + beta * batch * dL_sim/dfs`` (B: KP feedback;
                 ``dL_sim/dfs`` analytic, see ``sim_loss_grad``).  Head and B updates as
                 in ``pred``.

Regimes: ``train_greedy_obj`` (step-2B greedy cosine recipe with an objective) and
``train_joint_ema`` (step-2B joint regime; with ``tau`` set, layer l > 1 is fed by an EMA
copy of layers < l, filters and running statistics, updated after every step).
"""

import math
import time

import torch
from torch import Tensor
from torch.nn.functional import conv2d, normalize, one_hot

from snn.cifar import onoff
from snn.cifar_ladder import readout_pool
from snn.local_joint import (
    LayerState,
    calibrate_stack,
    cosine_eta,
    epoch_batches,
    init_state,
    layer_step,
    sampled_stack,
)
from snn.local_ladder import grid_unpool
from snn.local_std import (
    LayerInputCache,
    StdConfig,
    StdLayer,
    block_forward,
    calibrate,
    code_input,
    local_weight_grad,
    sampled_dictionary,
)

OBJECTIVES = ("pred", "frozenhead", "predsim")
BETA = 0.99
FROZEN_SEED_OFFSET = 9000
SIM_EPS = 1e-8


# ------------------------------------------------------------------ similarity loss
def sim_matrix(x: Tensor) -> Tensor:
    """Correlation matrix of the rows of ``x`` (row-centred, row-normalised)."""
    c = x - x.mean(1, keepdim=True)
    n = c / (c.norm(dim=1, keepdim=True) + SIM_EPS)
    return n @ n.T


def sim_target(t: Tensor, n_classes: int = 10, dtype=torch.float32) -> Tensor:
    return sim_matrix(one_hot(t, n_classes).to(dtype))


def sim_loss_grad(x: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """``L_sim = mean_ij (S(x)_ij - S(onehot t)_ij)^2`` and its analytic gradient w.r.t. x."""
    mu = x.mean(1, keepdim=True)
    c = x - mu
    norm = c.norm(dim=1, keepdim=True) + SIM_EPS
    n = c / norm
    s = n @ n.T
    diff = s - sim_target(t, dtype=x.dtype)
    b = len(x)
    loss = (diff * diff).mean()
    g = 2 * diff / (b * b)  # dL/dS (symmetric)
    d_n = (g + g.T) @ n
    radius = c.norm(dim=1, keepdim=True).clamp_min(1e-12)
    d_c = d_n / norm - n * (n * d_n).sum(1, keepdim=True) / radius
    d_x = d_c - d_c.mean(1, keepdim=True)
    return loss, d_x


# ------------------------------------------------------------------ objectives
def init_state_obj(w0: Tensor, side_out: int, cfg: StdConfig, fb_seed: int,
                   objective: str) -> LayerState:
    """``local_joint.init_state`` (identical for pred / predsim); for frozenhead the head is
    the fixed random projection and B = H^T."""
    if objective not in OBJECTIVES:
        raise ValueError(objective)
    st = init_state(w0, side_out, cfg, fb_seed)
    if objective == "frozenhead":
        dim = st.head.shape[0]
        gen = torch.Generator().manual_seed(fb_seed + FROZEN_SEED_OFFSET)
        head = torch.randn(dim, 10, generator=gen) / math.sqrt(dim)
        st.head = head.to(cfg.device)
        st.fb = head.T.contiguous().to(cfg.device)
    return st


@torch.no_grad()
def layer_step_obj(st: LayerState, x: Tensor, t: Tensor, cfg: StdConfig, *, objective: str,
                   eta_t: float, track: bool = False, beta: float = BETA) -> Tensor:
    """One local update of one layer with a local ``objective`` (KP arm).  ``pred`` is
    ``local_joint.layer_step`` itself.  Returns the pre-update pooled output."""
    if objective == "pred":
        return layer_step(st, x, t, cfg, arm="kp", eta_t=eta_t, track=track)
    if objective not in ("frozenhead", "predsim"):
        raise ValueError(objective)
    w = st.w
    c = conv2d(x, w, padding=w.shape[-1] // 2)
    bm, bv = c.mean((0, 2, 3)), c.var((0, 2, 3), unbiased=False)
    if st.step == 0:
        st.bn_mean, st.bn_var = bm, bv
    else:
        st.bn_mean = cfg.bn_momentum * st.bn_mean + (1 - cfg.bn_momentum) * bm
        st.bn_var = cfg.bn_momentum * st.bn_var + (1 - cfg.bn_momentum) * bv
    y, z, idx = block_forward(x, w, st.bn_mean, st.bn_var, cfg.mode, cfg.steps, cfg.theta)
    f = readout_pool(y)
    st.stats.update(f)
    fs = (f - st.stats.mean) / st.stats.sd
    prob = (fs @ st.head).softmax(1)
    e = prob - one_hot(t, 10).float()
    if track:
        st.correct += float((prob.argmax(1) == t).sum())
        st.seen += len(t)
    if objective == "frozenhead":
        d_fs = e @ st.fb  # B = H^T, both fixed
    else:  # predsim: head and KP feedback learn exactly as in pred
        lr_step = fs / (cfg.head_eps + (fs * fs).sum(1, keepdim=True))
        d_head = -cfg.head_lr * lr_step.T @ e / len(t)
        st.head.mul_(1 - cfg.wd).add_(d_head)
        st.fb.mul_(1 - cfg.wd).add_(d_head.T)
        _, d_sim = sim_loss_grad(fs, t)
        d_fs = (1 - beta) * (e @ st.fb) + beta * len(t) * d_sim
    kch = w.shape[0]
    d_y = grid_unpool(d_fs / st.stats.sd, y.shape[-1], kch)
    grad = local_weight_grad(x, w, z, idx, d_y, st.bn_var, cfg.mode, cfg.theta) / len(t)
    st.rms.mul_(cfg.rms_momentum).add_((1 - cfg.rms_momentum) * grad.flatten(1).pow(2).sum(1))
    denom = (st.rms / (1 - cfg.rms_momentum ** (st.step + 1))).sqrt() + 1e-12
    w = w - eta_t * grad / denom[:, None, None, None]
    st.w = normalize(w.flatten(1), dim=1).view_as(w)
    st.step += 1
    return y


# ------------------------------------------------------------------ greedy regime
@torch.no_grad()
def train_greedy_obj(images, labels, cfg: StdConfig, *, objective: str, depth: int, seed: int,
                     resume: dict | None = None, on_epoch=None):
    """``local_joint.train_greedy_cosine`` (kp) with a local objective; same init, batch
    order, eta schedule and resume format."""
    dev = cfg.device
    done: list[StdLayer] = []
    infos: list[dict] = []
    cur = None
    if resume is not None:
        for d in resume["done"]:
            done.append(StdLayer(d["w"], d["mean"], d["var"]))
            infos.append(d["info"])
        cur = resume
    per_epoch = math.ceil(len(images) / cfg.batch)
    n_steps = cfg.epochs * per_epoch
    t0 = time.time()
    for layer in range(len(done), depth):
        lower = [v.to(dev) for v in done]
        if cur is not None and cur.get("state") is not None and cur["layer"] == layer:
            st, start = LayerState.from_dict(cur["state"], cfg), cur["epoch"]
        else:
            w0 = sampled_dictionary(images, done, layer, cfg, seed)
            st, start = init_state_obj(w0, images.shape[-1] // 2 ** (layer + 1), cfg,
                                       seed * 10 + layer, objective), 0
        cur = None
        inputs = LayerInputCache(images, lower, cfg)
        te = time.time()
        for epoch in range(start, cfg.epochs):
            last = epoch == cfg.epochs - 1
            te = time.time()
            for ids in epoch_batches(len(images), cfg.batch, seed * 10 + layer, epoch):
                x = inputs(ids)
                layer_step_obj(st, x, labels[ids].to(dev), cfg, objective=objective,
                               eta_t=cosine_eta(cfg.eta, st.step, n_steps), track=last)
            if on_epoch is not None and epoch + 1 < cfg.epochs:
                on_epoch({"done": [{**v.state(), "info": i}
                                   for v, i in zip(done, infos, strict=True)],
                          "layer": layer, "epoch": epoch + 1, "state": st.to_dict(),
                          "epoch_seconds": time.time() - te})
        mean, var = calibrate(images, lower, st.w, cfg, cfg.calib_images, seed * 10 + layer)
        done.append(StdLayer(st.w.cpu(), mean.cpu(), var.cpu()))
        infos.append({"arm": "kp", "objective": objective, "regime": "greedy",
                      "layer": layer + 1, **st.info()})
        if on_epoch is not None:
            on_epoch({"done": [{**v.state(), "info": i} for v, i in zip(done, infos, strict=True)],
                      "layer": layer + 1, "epoch": 0, "state": None,
                      "epoch_seconds": time.time() - te})
    return done, infos, time.time() - t0


# ------------------------------------------------------------------ joint regime (+ EMA)
def ema_init(st: LayerState) -> dict:
    return {"w": st.w.clone(), "mean": st.bn_mean.clone(), "var": st.bn_var.clone()}


def ema_update(ema: dict, st: LayerState, tau: float) -> None:
    ema["w"] = tau * ema["w"] + (1 - tau) * st.w
    ema["mean"] = tau * ema["mean"] + (1 - tau) * st.bn_mean
    ema["var"] = tau * ema["var"] + (1 - tau) * st.bn_var


def ema_forward(ema: dict, x: Tensor, cfg: StdConfig) -> Tensor:
    w = normalize(ema["w"].flatten(1), dim=1).view_as(ema["w"])
    y, _, _ = block_forward(x, w, ema["mean"], ema["var"], cfg.mode, cfg.steps, cfg.theta)
    return y


@torch.no_grad()
def joint_ema_step(states: list[LayerState], emas: list, p: Tensor, t: Tensor,
                   cfg: StdConfig, *, objective: str, tau: float | None, eta_t: float,
                   track: bool = False) -> None:
    """One joint minibatch.  ``tau is None``: plain joint (layer l+1 sees layer l's
    pre-update online output).  Otherwise layer l+1 sees the EMA copy of layer l, updated
    (or, on the first step, initialised as a copy) right after layer l's own step."""
    x = code_input(p, cfg.mode, cfg.steps)
    for i, st in enumerate(states):
        y = layer_step_obj(st, x, t, cfg, objective=objective, eta_t=eta_t, track=track)
        if tau is None or i == len(states) - 1:
            x = y
            continue
        if emas[i] is None:
            emas[i] = ema_init(st)
        else:
            ema_update(emas[i], st, tau)
        x = ema_forward(emas[i], x, cfg)


@torch.no_grad()
def train_joint_ema(images, labels, cfg: StdConfig, *, objective: str, depth: int, seed: int,
                    tau: float | None = None, resume: dict | None = None, on_epoch=None):
    """Step-2B joint local training (kp) with an objective and an optional EMA input copy.
    Checkpoint: ``{"epoch", "states", "emas", "init"}``."""
    dev = cfg.device
    if resume is None:
        init_w = [v.w for v in sampled_stack(images, cfg, depth, seed)]
        states = [init_state_obj(w, images.shape[-1] // 2 ** (i + 1), cfg, seed * 10 + i,
                                 objective) for i, w in enumerate(init_w)]
        emas: list = [None] * (depth - 1)
        start = 0
    else:
        init_w = resume["init"]
        states = [LayerState.from_dict(d, cfg) for d in resume["states"]]
        emas = [None if e is None else {k: v.to(dev) for k, v in e.items()}
                for e in resume["emas"]]
        start = resume["epoch"]
    per_epoch = math.ceil(len(images) / cfg.batch)
    n_steps = cfg.epochs * per_epoch
    t0 = time.time()
    for epoch in range(start, cfg.epochs):
        last = epoch == cfg.epochs - 1
        te = time.time()
        for ids in epoch_batches(len(images), cfg.batch, seed, epoch):
            p = onoff(images[ids].to(dev))
            t = labels[ids].to(dev)
            eta_t = cosine_eta(cfg.eta, states[0].step, n_steps)
            joint_ema_step(states, emas, p, t, cfg, objective=objective, tau=tau, eta_t=eta_t,
                           track=last)
        if on_epoch is not None:
            on_epoch({"epoch": epoch + 1, "states": [s.to_dict() for s in states],
                      "emas": [None if e is None else {k: v.detach().cpu().clone()
                                                       for k, v in e.items()} for e in emas],
                      "init": init_w, "epoch_seconds": time.time() - te})
    infos = []
    for i, s in enumerate(states):
        info = {"arm": "kp", "objective": objective, "regime": "joint", "tau": tau,
                "layer": i + 1, **s.info()}
        if i < len(emas) and emas[i] is not None:
            we = normalize(emas[i]["w"].flatten(1), dim=1)
            info["ema_online_filter_cosine_mean"] = float((we * s.w.flatten(1)).sum(1).mean())
        infos.append(info)
    layers = calibrate_stack(images, [s.w for s in states], cfg, seed)
    return layers, infos, time.time() - t0


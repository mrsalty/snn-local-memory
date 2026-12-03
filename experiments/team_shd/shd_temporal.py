"""SHD temporal track: GRU vs ALIF SNN (BPTT) vs e-prop (KP / random feedback) vs reservoir.

All SNN arms share one recurrent adaptive-LIF (ALIF) network and one leaky
readout, trained with the same per-time-step cross-entropy loss. They differ
only in how the hidden weights are trained:

  bptt      surrogate-gradient backprop through time (autograd)
  eprop_kp  online e-prop, learning signal through Kolen-Pollack feedback B
  eprop_rf  online e-prop, learning signal through fixed random feedback B
  eprop_sym online e-prop with exact symmetric feedback B = W_out^T (diagnostic)
  reservoir hidden weights frozen at init; only the readout learns

Usage: python shd_temporal.py --arm ARM --seed S --lr LR --epochs E --out PATH
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(3)

DT_MS = 10.0
N_IN, N_CLS = 700, 20


# --------------------------------------------------------------------------- data
def load_data(path):
    d = np.load(path)
    return {k: torch.from_numpy(d[k]) for k in d.files}


def batches(x, y, bs, shuffle, gen=None):
    n = len(y)
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        j = idx[i:i + bs]
        yield x[j].float(), y[j]


# --------------------------------------------------------------------------- ALIF
class ALIFParams:
    def __init__(self, hidden=128, tau_m=20.0, tau_a=200.0, tau_out=30.0, beta=1.8,
                 vth=1.0, gamma=0.3):
        self.H = hidden
        self.alpha = math.exp(-DT_MS / tau_m)
        self.rho = math.exp(-DT_MS / tau_a)
        self.kappa = math.exp(-DT_MS / tau_out)
        self.beta, self.vth, self.gamma = beta, vth, gamma


class SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, gamma, vth):  # u = v - A
        ctx.save_for_backward(u)
        ctx.gamma, ctx.vth = gamma, vth
        return (u > 0).to(u.dtype)

    @staticmethod
    def backward(ctx, g):
        (u,) = ctx.saved_tensors
        psi = ctx.gamma * torch.clamp(1.0 - u.abs() / ctx.vth, min=0.0)
        return g * psi, None, None


class ALIFNet(nn.Module):
    """W: (H, N_IN + H) input+recurrent weights (recurrent diagonal fixed at 0)."""

    def __init__(self, p: ALIFParams, gen, in_scale=3.0, rec_scale=0.5):
        super().__init__()
        H, N = p.H, N_IN + p.H
        self.p = p
        w_in = torch.randn(H, N_IN, generator=gen) * in_scale / math.sqrt(N_IN)
        w_rec = torch.randn(H, H, generator=gen) * rec_scale / math.sqrt(H)
        w_rec.fill_diagonal_(0.0)
        self.W = nn.Parameter(torch.cat([w_in, w_rec], 1))
        self.W_out = nn.Parameter(torch.randn(N_CLS, H, generator=gen) / math.sqrt(H))
        self.b_out = nn.Parameter(torch.zeros(N_CLS))
        mask = torch.ones(H, N)
        mask[:, N_IN:].fill_diagonal_(0.0)
        self.register_buffer("mask", mask)

    def forward(self, x, detach_rec=False):
        """x: (B, T, N_IN). Returns logits (B, T, K), hidden spikes (B, T, H)."""
        p = self.p
        B, T, _ = x.shape
        H = p.H
        W = self.W * self.mask
        v = x.new_zeros(B, H)
        a = x.new_zeros(B, H)
        z = x.new_zeros(B, H)
        y = x.new_zeros(B, N_CLS)
        logits, spikes = [], []
        for t in range(T):
            zr = z.detach() if detach_rec else z
            inp = torch.cat([x[:, t], zr], 1)
            a = p.rho * a + (1 - p.rho) * z
            v = p.alpha * v + inp @ W.t() - p.vth * z.detach()
            A = p.vth + p.beta * a
            z = SpikeFn.apply(v - A, p.gamma, p.vth)
            y = p.kappa * y + z @ self.W_out.t()
            logits.append(y + self.b_out)
            spikes.append(z)
        return torch.stack(logits, 1), torch.stack(spikes, 1)


def per_step_ce(logits, yb):
    B, T, K = logits.shape
    return F.cross_entropy(logits.reshape(B * T, K), yb.repeat_interleave(T))


def predict(logits):
    return logits.softmax(-1).sum(1).argmax(-1)


@torch.no_grad()
def eprop_batch(net: ALIFNet, x, yb, Bfb, train_hidden=True):
    """Online e-prop for one minibatch. No autograd; all traces are forward-in-time.

    Returns grads (G_W, G_out, G_b), loss, logits, spikes, trace bytes per sample.
    """
    p = net.p
    B, T, _ = x.shape
    H, N = p.H, N_IN + p.H
    W = net.W * net.mask
    onehot = F.one_hot(yb, N_CLS).to(x.dtype)
    v = x.new_zeros(B, H); a = x.new_zeros(B, H); z = x.new_zeros(B, H)
    y = x.new_zeros(B, N_CLS); zbar = x.new_zeros(B, H)
    ev = x.new_zeros(B, N)              # presynaptic membrane trace (shared over j)
    psi = x.new_zeros(B, H)
    if train_hidden:
        ea = x.new_zeros(B, H, N)       # per-synapse adaptation eligibility
        ebar = x.new_zeros(B, H, N)     # kappa-filtered eligibility trace
    G_W = torch.zeros_like(net.W); G_out = torch.zeros_like(net.W_out)
    G_b = torch.zeros_like(net.b_out)
    loss = 0.0
    logits_all, spikes_all = [], []
    scale = 1.0 / (B * T)
    for t in range(T):
        inp = torch.cat([x[:, t], z], 1)
        if train_hidden:
            # ea_t = (rho - (1-rho) beta psi_{t-1}) ea_{t-1} + (1-rho) psi_{t-1} ev_{t-1}
            c = (p.rho - (1 - p.rho) * p.beta * psi).unsqueeze(2)
            ea.mul_(c).add_((1 - p.rho) * psi.unsqueeze(2) * ev.unsqueeze(1))
        ev = p.alpha * ev + inp
        a = p.rho * a + (1 - p.rho) * z
        v = p.alpha * v + inp @ W.t() - p.vth * z
        A = p.vth + p.beta * a
        u = v - A
        z = (u > 0).to(x.dtype)
        psi = p.gamma * torch.clamp(1.0 - u.abs() / p.vth, min=0.0)
        y = p.kappa * y + z @ net.W_out.t()
        zbar = p.kappa * zbar + z
        lg = y + net.b_out
        prob = lg.softmax(-1)
        loss += -(torch.log(prob + 1e-12) * onehot).sum().item() * scale
        err = (prob - onehot) * scale
        G_out += err.t() @ zbar
        G_b += err.sum(0)
        if train_hidden:
            e = psi.unsqueeze(2) * (ev.unsqueeze(1) - p.beta * ea)
            ebar.mul_(p.kappa).add_(e)
            L = err @ Bfb.t()           # (B, H) learning signal
            G_W += torch.einsum("bj,bji->ji", L, ebar)
        logits_all.append(lg); spikes_all.append(z)
    G_W *= net.mask
    trace_floats = N + 5 * H + N_CLS + (2 * H * N if train_hidden else 0)
    return (G_W, G_out, G_b), loss, torch.stack(logits_all, 1), torch.stack(spikes_all, 1), \
        4 * trace_floats


# --------------------------------------------------------------------------- GRU
class GRUNet(nn.Module):
    def __init__(self, hidden, gen):
        super().__init__()
        torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
        self.gru = nn.GRU(N_IN, hidden, batch_first=True)
        self.out = nn.Linear(hidden, N_CLS)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.out(h), h


# --------------------------------------------------------------------------- memory
def saved_tensor_bytes(fn):
    """Bytes of distinct tensors autograd saves for backward during fn()."""
    seen, total = set(), [0]

    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if key not in seen:
            seen.add(key)
            total[0] += t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return total[0], out


# --------------------------------------------------------------------------- run
def count_params(arm, model):
    if arm == "gru":
        return sum(p.numel() for p in model.parameters())
    hid = int(model.mask.sum().item())
    ro = model.W_out.numel() + model.b_out.numel()
    return {"trainable": ro if arm == "reservoir" else hid + ro, "total": hid + ro}


def evaluate(arm, model, x, y, bs=256):
    correct, in_ev, hid_sp, n = 0, 0.0, 0.0, 0
    with torch.no_grad():
        for xb, yb in batches(x, y, bs, False):
            if arm == "gru":
                lg, _ = model(xb)
            else:
                lg, sp = model(xb)
                hid_sp += sp.sum().item()
            in_ev += xb.sum().item()
            correct += (predict(lg) == yb).sum().item()
            n += len(yb)
    return correct / n, in_ev / n, hid_sp / n


def synaptic_cost(arm, model, in_ev, hid_sp, T=100):
    if arm == "gru":
        Hg = model.gru.hidden_size
        macs = T * (3 * (N_IN * Hg + Hg * Hg) + N_CLS * Hg)
        return {"dense_macs_per_sample": macs}
    H = model.p.H
    ev = in_ev * H + hid_sp * ((H - 1) + N_CLS)
    return {"synaptic_events_per_sample": ev, "input_spikes_per_sample": in_ev,
            "hidden_spikes_per_sample": hid_sp,
            "hidden_rate_per_neuron_per_step": hid_sp / (H * T)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["gru", "bptt", "eprop_kp", "eprop_rf", "eprop_sym", "reservoir"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--gru_hidden", type=int, default=48)
    ap.add_argument("--kp_decay", type=float, default=1e-3)
    ap.add_argument("--data", default="data_shd/shd_binned.npz")
    ap.add_argument("--max_batches", type=int, default=0, help="benchmark only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = load_data(args.data)
    gen = torch.Generator().manual_seed(args.seed)
    if args.arm == "gru":
        model = GRUNet(args.gru_hidden, gen)
    else:
        model = ALIFNet(ALIFParams(args.hidden), gen)
    params = list(model.parameters())
    if args.arm == "reservoir":
        params = [model.W_out, model.b_out]
    opt = torch.optim.Adam(params, lr=args.lr)
    Bfb = None
    if args.arm in ("eprop_kp", "eprop_rf"):
        Bfb = torch.randn(args.hidden, N_CLS, generator=gen) / math.sqrt(args.hidden)

    # ---- training-memory measurement on one batch of the configured size
    xb0, yb0 = next(batches(d["x_train"], d["y_train"], args.bs, False))
    if args.arm in ("gru", "bptt"):
        nbytes, _ = saved_tensor_bytes(lambda: model(xb0))
        mem = {"method": "autograd saved tensors (distinct storages)",
               "bytes_per_sample": nbytes / args.bs}
    elif args.arm == "reservoir":
        H = args.hidden
        mem = {"method": "readout traces only", "bytes_per_sample": 4 * (N_IN + 6 * H + N_CLS)}
    else:
        H = args.hidden
        mem = {"method": "e-prop traces (ev, ea, ebar, state)",
               "bytes_per_sample": 4 * (N_IN + H + 5 * H + N_CLS + 2 * H * (N_IN + H))}

    hist, best = [], {"val": -1.0}
    gen_shuf = torch.Generator().manual_seed(1000 + args.seed)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tl, nb = 0.0, 0
        for bi, (xb, yb) in enumerate(batches(d["x_train"], d["y_train"], args.bs, True, gen_shuf)):
            if args.max_batches and bi >= args.max_batches:
                break
            opt.zero_grad()
            if args.arm in ("gru", "bptt"):
                lg = model(xb)[0]
                loss = per_step_ce(lg, yb)
                loss.backward()
                tl += loss.item()
            else:
                if args.arm == "eprop_sym":
                    fb = model.W_out.detach().t()
                else:
                    fb = Bfb
                (gW, gO, gb), loss, _, _, _ = eprop_batch(
                    model, xb, yb, fb, train_hidden=args.arm != "reservoir")
                if args.arm != "reservoir":
                    model.W.grad = gW
                model.W_out.grad = gO
                model.b_out.grad = gb
                tl += loss
            if args.arm == "eprop_kp":
                w_old = model.W_out.detach().clone()
                opt.step()
                delta = model.W_out.detach() - w_old    # identical update applied to B^T
                Bfb.add_(delta.t())
                Bfb.mul_(1 - args.kp_decay)
                model.W_out.data.mul_(1 - args.kp_decay)
            else:
                opt.step()
            if args.arm != "gru":
                model.W.data.mul_(model.mask)
            nb += 1
        if args.max_batches:
            dt = time.time() - t0
            print(json.dumps({"arm": args.arm, "sec_per_batch": dt / nb, "loss": tl / nb,
                              "mem": mem}))
            return
        model.eval()
        va, _, _ = evaluate(args.arm, model, d["x_val"], d["y_val"])
        rec = {"epoch": ep + 1, "train_loss": tl / nb, "val_acc": va,
               "elapsed_s": time.time() - t0}
        if Bfb is not None:
            rec["fb_alignment_cos"] = F.cosine_similarity(
                Bfb.flatten(), model.W_out.detach().t().flatten(), dim=0).item()
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if va > best["val"]:
            best = {"val": va, "epoch": ep + 1,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    model.eval()
    te, te_in, te_hid = evaluate(args.arm, model, d["x_test"], d["y_test"])
    va, _, _ = evaluate(args.arm, model, d["x_val"], d["y_val"])
    res = {"arm": args.arm, "seed": args.seed, "lr": args.lr, "epochs": args.epochs,
           "bs": args.bs, "hidden": args.gru_hidden if args.arm == "gru" else args.hidden,
           "params": count_params(args.arm, model), "best_epoch": best["epoch"],
           "val_acc": va, "test_acc": te, "train_memory": mem,
           "cost": synaptic_cost(args.arm, model, te_in, te_hid),
           "train_time_s": time.time() - t0, "history": hist}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("FINAL", json.dumps({k: res[k] for k in ("arm", "seed", "lr", "val_acc", "test_acc",
                                                     "best_epoch")}))


if __name__ == "__main__":
    main()

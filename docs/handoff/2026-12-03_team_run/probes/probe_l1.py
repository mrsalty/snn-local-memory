"""Validation-only probe: what learning rule for the conv-L1 dictionary beats sampled patches?
Analog ON/OFF input (no spikes) to isolate feature learning. Validation split only, seed 0.
Variants: sampled, random, instar(repo), softhebb_<tau>[_noanti], dfa (3-factor random feedback),
bp (symmetric feedback = exact grad of one layer), sampled512 (width).
"""
import sys, time, json, math
sys.path.insert(0, "src")
import torch
from torch.nn.functional import conv2d, normalize, cross_entropy, avg_pool2d
from snn.conv_competitive import onoff_probabilities, learn_dictionary, sample_patches, _nonempty
from snn.mnist import load
from pathlib import Path

torch.set_num_threads(3)
DATA = Path(sys.argv[1]); VARIANTS = sys.argv[2].split(",")
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
GAIN, K_WIN, POOL = 3.0, 4, 7
imgs, labels = load(DATA, train=True)
x = imgs.float() / 255
vid = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
m = torch.ones(len(x), dtype=torch.bool); m[vid] = False
xt, yt, xv, yv = x[m], labels[m], x[vid], labels[vid]
ONES = torch.ones(1, 2, 5, 5)


def act(p, W):
    """cosine top-k evidence per location (024 rule), unit norm, sum-pool to 4x4 grid."""
    Wn = W / W.flatten(1).norm(dim=1)[:, None, None, None]
    s = conv2d(p, Wn, padding=2)
    nrm = conv2d(p * p, ONES, padding=2).clamp_min(0).sqrt()
    cos = s / nrm.clamp_min(1e-6) * (nrm > 0)
    v, i = cos.topk(K_WIN + 1, dim=1)
    ev = (v[:, :K_WIN] - v[:, -1:]).clamp_min(0)
    a = torch.zeros_like(cos).scatter(1, i[:, :K_WIN], ev)
    a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return avg_pool2d(a, POOL) * POOL * POOL


def sampled(K, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(0, 50)
    while len(out) < K:
        ids = torch.randint(len(xt), (4 * K,), generator=g)
        out = torch.cat([out, _nonempty(sample_patches(onoff_probabilities(xt[ids], gain=GAIN), 4 * K, g))])
    return normalize(out[:K], dim=1).reshape(K, 2, 5, 5)


def softhebb(K, tau, lr=0.05, patches=600_000, batch=1000, seed=0, anti=True):
    g = torch.Generator().manual_seed(seed + 1)
    W = sampled(K, seed).reshape(K, 50).clone()
    nb = patches // batch
    for b in range(nb):
        ids = torch.randint(len(xt), (batch,), generator=g)
        X = normalize(_nonempty(sample_patches(onoff_probabilities(xt[ids], gain=GAIN), batch, g)), dim=1)
        u = X @ W.T
        y = (u / tau).softmax(1)
        if anti:  # Hebbian for the winner, anti-Hebbian for all losers (Journe et al. 2023)
            win = u.argmax(1)
            y = -y
            y[torch.arange(len(y)), win] *= -1
        dW = y.T @ X - (y * u).sum(0)[:, None] * W  # dw_k = y_k (x - u_k w_k)
        W += lr * (1 - b / nb) * dW / len(X)
        W = normalize(W, dim=1)
    return W.reshape(K, 2, 5, 5)


def evaluate(head, bn, W):
    bn.eval()
    with torch.no_grad():
        hits = 0
        for i in range(0, len(xv), 500):
            f = act(onoff_probabilities(xv[i:i + 500], gain=GAIN), W).flatten(1)
            hits += int((head(bn(f)).argmax(1) == yv[i:i + 500]).sum())
    return hits / len(xv)


def run(name, W, train_W=None, B=None, epochs=EPOCHS, seed=0):
    torch.manual_seed(seed)
    K = W.shape[0]; D = K * 16
    W = W.clone().requires_grad_(train_W is not None)
    bn = torch.nn.BatchNorm1d(D, affine=False); head = torch.nn.Linear(D, 10)
    opts = [torch.optim.AdamW(head.parameters(), lr=1e-3)]
    if train_W:
        opts.append(torch.optim.Adam([W], lr=1e-3))
    g = torch.Generator().manual_seed(seed)
    steps = epochs * math.ceil(len(xt) / 128)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps))) for o in opts]
    t0 = time.time()
    for ep in range(epochs):
        bn.train()
        for ids in torch.randperm(len(xt), generator=g).split(128):
            f = act(onoff_probabilities(xt[ids], gain=GAIN), W).flatten(1)
            logits = head(bn(f if train_W == "bp" else f.detach()))
            loss = cross_entropy(logits, yt[ids])
            for o in opts: o.zero_grad()
            loss.backward()
            if train_W == "dfa":
                e = (logits.softmax(1) - torch.nn.functional.one_hot(yt[ids], 10)).detach()
                fb = (e @ B) / bn.running_var.sqrt().clamp_min(1e-3)
                (f * fb).sum().div(len(ids)).backward()
            for o in opts: o.step()
            for s in scheds: s.step()
        acc = evaluate(head, bn, W)
        print(json.dumps({"variant": name, "epoch": ep + 1, "val": acc, "sec": round(time.time() - t0)}), flush=True)
    return acc


for v in VARIANTS:
    t = time.time()
    if v == "sampled":
        run(v, sampled(128))
    elif v == "sampled512":
        run(v, sampled(512))
    elif v == "random":
        run(v, normalize(torch.randn(128, 50, generator=torch.Generator().manual_seed(0)), dim=1).reshape(128, 2, 5, 5))
    elif v == "instar":
        W, st = learn_dictionary(xt, width=128, patches=600_000, passes=1, steps=8, decay=0.8, gain=GAIN, analog=True)
        print(json.dumps({"instar_stats": st})); run(v, W)
    elif v.startswith("softhebb"):
        tau = float(v.split("_")[1]); anti = not v.endswith("noanti")
        W = softhebb(128, tau, anti=anti)
        print(json.dumps({"dict_sec": round(time.time() - t)})); run(v, W)
    elif v == "bp":
        run(v, sampled(128), train_W="bp")
    elif v == "dfa":
        B = torch.randn(10, 128 * 16, generator=torch.Generator().manual_seed(7)) / math.sqrt(10)
        run(v, sampled(128), train_W="dfa", B=B)

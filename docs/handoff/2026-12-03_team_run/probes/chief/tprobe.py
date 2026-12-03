"""Theory probes (validation split only, seed 0). Sampled (no-learning) dictionaries.
enc: analog | bern | sd (deterministic integrate-and-fire / sigma-delta rate code)
"""
import json, sys, time
from pathlib import Path
import torch
from torch.nn.functional import conv2d, normalize, avg_pool2d, unfold, one_hot, cross_entropy
HERE = Path(__file__).parent
sys.path.insert(0, "src")
sys.path.insert(0, str(HERE))
from snn.mnist import load
from cc_theory import onoff_probabilities

torch.set_num_threads(3)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
GAIN, DECAY = 3.0, 0.8


def split(data):
    images, labels = load(data, train=True)
    x = images.to(torch.float32) / 255
    vid = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
    m = torch.ones(len(x), dtype=torch.bool); m[vid] = False
    return x[m], labels[m], x[vid], labels[vid]


def spikes_iter(p, mode, T, gen):
    v = torch.full_like(p, 0.5)
    for _ in range(T):
        if mode == "analog":
            s = p
        elif mode == "bern":
            s = (torch.rand(p.shape, generator=gen, device=p.device) < p).float()
        else:  # sd: integrate-and-fire, subtractive reset
            v = v + p
            s = (v >= 1).float()
            v = v - s
        yield s


def whitener(train, eps, n=200000, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(len(train), (4000,), generator=g)
    p = onoff_probabilities(train[ids], gain=GAIN)
    cols = unfold(p, 5, padding=2).transpose(1, 2).reshape(-1, 50)
    cols = cols[torch.randperm(len(cols), generator=g)[:n]]
    C = torch.cov((cols - cols.mean(0)).T)
    e, V = torch.linalg.eigh(C)
    return V @ torch.diag((e + eps * e.max()).rsqrt()) @ V.T


def sample_dict(train, K, seed, Z=None):
    g = torch.Generator().manual_seed(seed)
    out, n = [], 0
    while n < K:
        ids = torch.randint(len(train), (4 * K,), generator=g)
        cols = unfold(onoff_probabilities(train[ids], gain=GAIN), 5, padding=2)
        where = torch.randint(784, (4 * K,), generator=g)
        c = cols[torch.arange(4 * K), :, where]
        c = c[c.norm(dim=1) > 0.5]
        if Z is not None:
            c = c @ Z.T
        out.append(c); n += len(c)
    return normalize(torch.cat(out)[:K], dim=1)


def competitive(x, D, k, Zconv):
    if Zconv is not None:
        yv = conv2d(x, Zconv, padding=2)
        scores = conv2d(yv, D[:, :, None, None])
        norm = yv.pow(2).sum(1, keepdim=True).sqrt()
    else:
        scores = conv2d(x, D.reshape(-1, 2, 5, 5), padding=2)
        norm = conv2d(x * x, torch.ones(1, 2, 5, 5, device=x.device), padding=2).clamp_min(0).sqrt()
    cos = torch.where(norm > 0, scores / norm.clamp_min(1e-12), torch.zeros_like(scores))
    vals, idx = cos.topk(k + 1, dim=1)
    ev = (vals[:, :k] - vals[:, -1:]).clamp_min(0)
    act = torch.zeros_like(cos).scatter_(1, idx[:, :k], ev)
    return normalize(act, dim=1)


@torch.no_grad()
def encode(images, D, *, mode, T, k=4, pools=(7,), Z=None, seed=0, batch=500):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    D = D.to(DEV)
    Zconv = None if Z is None else Z.reshape(50, 2, 5, 5).to(DEV)
    out = {p: [] for p in pools}
    for chunk in images.split(batch):
        p = onoff_probabilities(chunk.to(DEV), gain=GAIN)
        tr = torch.zeros_like(p); tot = 0
        steps = 1 if mode == "analog" else T
        for s in spikes_iter(p, mode, steps, gen):
            tr = DECAY * tr + s
            tot = tot + competitive(tr, D, k, Zconv)
        tot = tot / steps
        for q in pools:
            out[q].append((avg_pool2d(tot, q, stride=q) * q * q).flatten(1).half().cpu())
    return {q: torch.cat(v) for q, v in out.items()}


def stats(h):
    s = torch.zeros(h.shape[1], dtype=torch.float64); s2 = torch.zeros_like(s)
    for c in h.split(4096):
        c = c.double(); s += c.sum(0); s2 += (c * c).sum(0)
    m = s / len(h); sd = (s2 / len(h) - m * m).clamp_min(0).sqrt()
    sd = torch.where(sd > 1e-6, sd, torch.ones_like(sd))
    return m.float(), sd.float()


def acc(vh, vy, W, m, sd, b=0):
    s = ((vh.float() - m) / sd) @ W + b
    return float((s.argmax(1) == vy).float().mean())


def delta_readout(h, y, vh, vy, m, sd, epochs=20, lr=32.0, eps=1.0, bs=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.zeros(h.shape[1], 10); t = one_hot(y, 10).float()
    for _ in range(epochs):
        for ids in torch.randperm(len(h), generator=g).split(bs):
            pre = (h[ids].float() - m) / sd
            out = (pre @ W).softmax(1)
            step = pre / (eps + (pre * pre).sum(1, keepdim=True))
            W += lr * step.T @ (t[ids] - out) / len(ids)
    return acc(vh, vy, W, m, sd)


def adam_readout(h, y, vh, vy, m, sd, epochs=20, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    W = torch.zeros(h.shape[1], 10, requires_grad=True); b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-3, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for ids in torch.randperm(len(h), generator=g).split(256):
            pre = (h[ids].float() - m) / sd
            loss = cross_entropy(pre @ W + b, y[ids]); opt.zero_grad(); loss.backward(); opt.step()
    return acc(vh, vy, W.detach(), m, sd, b.detach())


def run(data, cfgs, readouts=("delta",), pools=(7,)):
    tr, y, va, vy = split(data)
    cache = {}
    for c in cfgs:
        t0 = time.time()
        Z = whitener(tr, c["zca"]) if c.get("zca") else None
        key = (c["K"], c.get("zca"), c.get("dseed", 0))
        if key not in cache:
            cache[key] = sample_dict(tr, c["K"], c.get("dseed", 0), Z)
        D = cache[key]
        kw = dict(mode=c["mode"], T=c.get("T", 8), k=c.get("k", 4), pools=pools, Z=Z)
        es = c.get("dseed", 0)
        th = encode(tr, D, seed=10+es, **kw); vh = encode(va, D, seed=20+es, **kw)
        t1 = time.time()
        for q in pools:
            m, sd = stats(th[q])
            row = dict(c, data=data.name, pool=q, dim=th[q].shape[1], enc_s=round(t1 - t0))
            if "delta" in readouts:
                row["delta"] = delta_readout(th[q], y, vh[q], vy, m, sd)
            if "adam" in readouts:
                row["adam"] = adam_readout(th[q], y, vh[q], vy, m, sd)
            row["read_s"] = round(time.time() - t1)
            print(json.dumps(row), flush=True)
        del th, vh


if __name__ == "__main__":
    which, ds = sys.argv[1], sys.argv[2]
    data = Path(f"data/{ds}")
    if which == "enc":
        run(data, [dict(K=128, mode="analog"), dict(K=128, mode="bern", T=8), dict(K=128, mode="sd", T=8),
                   dict(K=128, mode="sd", T=4), dict(K=128, mode="bern", T=32)])
    elif which == "readout":
        run(data, [dict(K=128, mode="analog")], readouts=("delta", "adam"), pools=(7, 4))
    elif which == "dict":
        run(data, [dict(K=128, mode="analog", zca=0.01), dict(K=128, mode="analog", zca=0.1),
                   dict(K=512, mode="analog")])
    elif which == "k":
        run(data, [dict(K=128, mode="analog", k=8), dict(K=128, mode="analog", k=16), dict(K=128, mode="sd", T=4, k=8),
                   dict(K=128, mode="analog", k=127)])
    elif which == "combo":
        run(data, [dict(K=256, mode="analog", zca=0.1), dict(K=256, mode="sd", T=4, zca=0.1)], pools=(4,))
    elif which == "chief":
        run(data, [dict(K=256, mode="sd", T=4, k=8, zca=0.1, dseed=1), dict(K=256, mode="bern", T=8, k=8, zca=0.1, dseed=1), dict(K=256, mode="analog", k=8, zca=0.1, dseed=1)], pools=(4, 7))
    elif which == "chiefm":
        run(data, [dict(K=256, mode="sd", T=4, k=8, zca=0.1, dseed=1), dict(K=256, mode="analog", k=8, zca=0.1, dseed=1)], pools=(4, 7))
    elif which == "mnist":
        run(data, [dict(K=128, mode="analog"), dict(K=128, mode="bern", T=8), dict(K=128, mode="sd", T=4), dict(K=128, mode="analog", k=8)])

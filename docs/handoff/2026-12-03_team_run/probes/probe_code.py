"""Validation-only probe: is the T=8 spike-coding cost due to Bernoulli variance (fixable by
deterministic integrate-and-fire / sigma-delta input neurons) or to the 8-level quantisation?
Same L1 as exp 032 (sampled 128 dict, top-4, per-step activity on the presynaptic trace, mean over T).
Train subset 20k (first 20k of the 54k train split) to fit the budget; validation 6k.
"""
import sys, time, json, math
sys.path.insert(0, "src")
sys.path.insert(0, "docs/handoff/2026-12-03_team_run/probes/")
import torch
from torch.nn.functional import cross_entropy
from snn.conv_competitive import onoff_probabilities
sys.argv = [sys.argv[0], sys.argv[1], "none", "1"] + sys.argv[2:]
import probe_l1 as P

CODES = sys.argv[4].split(",")
T, DECAY, NTRAIN, EPOCHS = 8, 0.8, 20000, 3


def feats(img, W, code, g):
    p = onoff_probabilities(img, gain=P.GAIN)
    if code == "analog":
        return P.act(p, W).flatten(1)
    trace = torch.zeros_like(p); v = torch.full_like(p, 0.5); tot = 0
    for _ in range(T):
        if code == "bernoulli":
            s = (torch.rand(p.shape, generator=g) < p).float()
        else:  # deterministic IF / sigma-delta: integrate p, fire at 1, subtract
            v += p; s = (v >= 1).float(); v -= s
        trace.mul_(DECAY).add_(s)
        tot = tot + P.act(trace, W)
    return (tot / T).flatten(1)


W = P.sampled(128)
xt, yt = P.xt[:NTRAIN], P.yt[:NTRAIN]
for code in CODES:
    torch.manual_seed(0); g = torch.Generator().manual_seed(10)
    bn = torch.nn.BatchNorm1d(2048, affine=False); head = torch.nn.Linear(2048, 10)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    steps = EPOCHS * math.ceil(NTRAIN / 128)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    t0 = time.time(); gs = torch.Generator().manual_seed(0)
    for ep in range(EPOCHS):
        bn.train()
        for ids in torch.randperm(NTRAIN, generator=gs).split(128):
            with torch.no_grad():
                f = feats(xt[ids], W, code, g)
            loss = cross_entropy(head(bn(f)), yt[ids])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    bn.eval(); gv = torch.Generator().manual_seed(20); hits = 0
    with torch.no_grad():
        for i in range(0, len(P.xv), 500):
            hits += int((head(bn(feats(P.xv[i:i + 500], W, code, gv))).argmax(1) == P.yv[i:i + 500]).sum())
    print(json.dumps({"code": code, "val": hits / len(P.xv), "sec": round(time.time() - t0)}), flush=True)

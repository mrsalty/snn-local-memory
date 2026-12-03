import torch
from torch.nn.functional import one_hot, normalize, cross_entropy
from torch.nn.grad import conv2d_weight
from snn.local_ladder import *
torch.manual_seed(0)
x = torch.rand(16, 6, 16, 16)
w = normalize(torch.randn(32, 6*25), dim=1).reshape(32, 6, 5, 5)
cfg = LadderConfig(width=32, k=4, msg_gain=2.0)
y = torch.randint(10, (16,))
head = torch.randn(32*16, 10) * 0.1
wr = w.clone().requires_grad_(True)
u, act, norm, mask = cosine_topk(x, wr, cfg.k)
rate, pre = to_rate(u, cfg.msg_gain)
f = grid_pool(rate, 4)
loss = cross_entropy(f @ head, y, reduction='sum')
loss.backward()
with torch.no_grad():
    u, act, norm, mask = cosine_topk(x, w, cfg.k)
    rate, pre = to_rate(u, cfg.msg_gain)
    f = grid_pool(rate, 4)
    e = (f @ head).softmax(1) - one_hot(y, 10).float()
    d_m = grid_unpool(e @ head.T, 8, 4, 32)
    d_pre = d_m * ((pre > 0) & (pre < 1)) * cfg.msg_gain
    d_u = torch.repeat_interleave(torch.repeat_interleave(d_pre, 2, 2), 2, 3) / 4
    a_norm = act.norm(dim=1, keepdim=True).clamp_min(1e-6)
    d_act = (d_u - u * (u * d_u).sum(1, keepdim=True)) / a_norm
    d_cos = d_act * mask / norm.clamp_min(1e-6) * (norm > 0)
    g = conv2d_weight(x, w.shape, d_cos, padding=2)
print("cos(local, autograd) =", float(torch.nn.functional.cosine_similarity(g.flatten(), wr.grad.flatten(), 0)), float(g.norm()), float(wr.grad.norm()))

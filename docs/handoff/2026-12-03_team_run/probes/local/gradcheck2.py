import torch
from torch.nn.functional import one_hot, normalize, cross_entropy, avg_pool2d
from torch.nn.grad import conv2d_weight
from snn.local_ladder import cosine_topk_parts, grid_unpool
from snn.cifar_ladder import cos_topk, readout_pool
torch.manual_seed(0)
x = torch.rand(16, 6, 32, 32)
w = normalize(torch.randn(32, 6*25), dim=1).reshape(32, 6, 5, 5)
y = torch.randint(10, (16,)); head = torch.randn(32*16, 10) * 0.1
wr = w.clone().requires_grad_(True)
u = cosine_topk_parts(x, wr, 8)[0]
print("matches shared cos_topk:", float((u - cos_topk(x, w, 8)).abs().max()))
loss = cross_entropy(readout_pool(avg_pool2d(u, 2)) @ head, y, reduction='sum'); loss.backward()
with torch.no_grad():
    u, act, norm, mask = cosine_topk_parts(x, w, 8)
    f = readout_pool(avg_pool2d(u, 2))
    e = (f @ head).softmax(1) - one_hot(y, 10).float()
    d_u = grid_unpool(e @ head.T, 16, 32).repeat_interleave(2, 2).repeat_interleave(2, 3) / 4
    d_act = (d_u - u * (u * d_u).sum(1, keepdim=True)) / act.norm(dim=1, keepdim=True)
    g = conv2d_weight(x, w.shape, d_act * mask / norm, padding=2)
print("cos(local, autograd) =", float(torch.nn.functional.cosine_similarity(g.flatten(), wr.grad.flatten(), 0)))

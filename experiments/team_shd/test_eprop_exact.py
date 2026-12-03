"""E-prop with symmetric feedback must equal BPTT when the recurrent-input path is
detached in BPTT (the only term e-prop truncates). Run: python test_eprop_exact.py"""
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import shd_temporal as m  # noqa: E402

torch.set_default_dtype(torch.float64)
gen = torch.Generator().manual_seed(0)
net = m.ALIFNet(m.ALIFParams(hidden=16), gen, in_scale=6.0, rec_scale=1.0).double()
x = (torch.rand(4, 30, m.N_IN, generator=gen) < 0.05).double() * 2
y = torch.randint(0, m.N_CLS, (4,), generator=gen)

for detach in (True, False):
    net.zero_grad()
    lg, sp = net(x, detach_rec=detach)
    loss = m.per_step_ce(lg, y)
    loss.backward()
    (gW, gO, gb), l2, lg2, sp2, _ = m.eprop_batch(net, x, y, net.W_out.detach().t())
    print(f"detach_rec={detach} spikes={sp.mean().item():.3f} loss {loss.item():.6f} vs {l2:.6f}")
    print("  max|dW_out|", (gO - net.W_out.grad).abs().max().item(),
          " max|dW| / max|W.grad|", (gW - net.W.grad).abs().max().item(),
          net.W.grad.abs().max().item(),
          " cos", torch.nn.functional.cosine_similarity(gW.flatten(), net.W.grad.flatten(), 0).item())
    assert torch.allclose(lg, lg2)
    if detach:
        assert torch.allclose(gW, net.W.grad, atol=1e-10), "e-prop != truncated BPTT"
        assert torch.allclose(gO, net.W_out.grad, atol=1e-12)
print("OK")

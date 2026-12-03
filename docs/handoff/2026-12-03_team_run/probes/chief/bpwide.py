import sys, json, math, time, torch
from torch import nn
from torch.nn.functional import cross_entropy
sys.path.insert(0, "src")
from snn.backprop_baselines import onoff
from snn.mnist import load
from pathlib import Path
torch.set_num_threads(3)
dev = "mps"
ds = sys.argv[1]
images, labels = load(Path(f"data/{ds}"), train=True)
x = images.float()/255
vid = torch.cat([torch.where(labels == c)[0][-600:] for c in range(10)])
m = torch.ones(len(x), dtype=torch.bool); m[vid] = False
tx = torch.cat([onoff(b) for b in x[m].split(4096)]); ty = labels[m]
vx = torch.cat([onoff(b) for b in x[vid].split(4096)]); vy = labels[vid]
for spec in sys.argv[2:]:
    torch.manual_seed(0)
    if spec == "cnn2":
        w, pool, kind, lr = 128, 2, "cnn2", 1e-3
        model = nn.Sequential(nn.Conv2d(2,128,5,padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(128,256,3,padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(256*49,10)).to(dev)
    else:
        w, pool, kind = spec.split(":"); w, pool = int(w), int(pool); lr = 3e-3
        P = nn.MaxPool2d(pool) if kind == "max" else nn.AvgPool2d(pool)
        g = 28 // pool
        model = nn.Sequential(nn.Conv2d(2, w, 5, padding=2), nn.ReLU(), P, nn.Flatten(), nn.Linear(w*g*g, 10)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    E = 8; steps = E*math.ceil(len(tx)/128)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(0); t0 = time.time()
    xd, yd = tx.to(dev), ty.to(dev)
    for e in range(E):
        model.train()
        for ids in torch.randperm(len(tx), generator=gen).split(128):
            ids = ids.to(dev); loss = cross_entropy(model(xd[ids]), yd[ids])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    model.eval()
    with torch.no_grad():
        acc = sum(int((model(a.to(dev)).argmax(1).cpu() == b).sum()) for a, b in zip(vx.split(1000), vy.split(1000)))/len(vy)
    print(json.dumps(dict(data=ds, width=w, pool=pool, kind=kind, val=acc, s=round(time.time()-t0))), flush=True)

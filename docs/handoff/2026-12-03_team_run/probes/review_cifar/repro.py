import sys, time, json, torch
torch.set_num_threads(3)
from snn.cifar import load_split
from snn.cifar_ladder import READOUT, encode_local, softmax_delta_readout, learn_layer
dev = "mps" if torch.backends.mps.is_available() else "cpu"
d = load_split(); (xtr,ytr),(xva,yva),(xte,yte) = d["train"], d["val"], d["test"]
def ev(ws, tag):
    t=time.time()
    ftr,st = encode_local(xtr, ws, mode="if", device=dev)
    fva,_ = encode_local(xva, ws, mode="if", device=dev)
    fte,_ = encode_local(xte, ws, mode="if", device=dev)
    acc = softmax_delta_readout(ftr, ytr, {"val":(fva,yva),"test":(fte,yte)}, seed=0, device=dev,
        **{k:READOUT[k] for k in ("epochs","lr","eps","batch")})
    print(json.dumps({"tag":tag, **acc, "feat_spikes":st["feature_spikes_per_image"], "s":time.time()-t}), flush=True)
which = sys.argv[1:]
if "sampled" in which:
    w,_ = learn_layer(xtr, [], 0, rule="sampled", device=dev, seed=0); ev([w], "sampled_D1_s0 (exp val 57.68 test 57.18)")
if "instar" in which:
    w,_ = learn_layer(xtr, [], 0, rule="instar", device=dev, seed=0); ev([w], "instar_D1_s0 (exp val 58.44 test 57.98)")
if "kp" in which:
    from snn.local_ladder import LocalConfig, build_ladder
    cfg = LocalConfig(mode="if", eta=0.1, device=dev)
    t=time.time(); ws, info = build_ladder(xtr, ytr, cfg, arm="kp", depth=1, seed=0)
    print("kp train s", time.time()-t, info, flush=True)
    ev(ws, "kp_D1_s0 (exp val 62.84 test 62.48)")

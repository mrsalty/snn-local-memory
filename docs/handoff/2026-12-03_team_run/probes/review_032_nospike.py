"""Reviewer check (validation only): does Bernoulli spiking matter in 032?
Compare sampled-patch dictionary features with (a) the spike-trace encoder and
(b) a deterministic analog encoder (probabilities instead of spikes, 1 step)."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, "scripts")
import run_conv_competitive_classifier as R
import snn.conv_competitive as C

torch.set_num_threads(4)
dev = "mps"
tr, y, va, vy = R.split(Path(sys.argv[1]))
w, _ = R.dictionary(tr, 128, 0, dev, passes=0)
out = {}
th, vh, _, _ = R.features(w, tr, va, winners=4, pools=(7,), seed=0, device=dev)
out["spike_T8"] = R.fit_eval(th[7], y, vh[7], vy, seed=0, readout="softmax_delta")
orig = C.spike_traces
def analog(p, *, steps, decay, generator):
    yield p.clone(), 0
C.spike_traces = analog
th, vh, _, _ = R.features(w, tr, va, winners=4, pools=(7,), seed=0, device=dev)
out["analog_no_spikes"] = R.fit_eval(th[7], y, vh[7], vy, seed=0, readout="softmax_delta")
print(json.dumps(out))
Path(sys.argv[2]).write_text(json.dumps(out, indent=2))

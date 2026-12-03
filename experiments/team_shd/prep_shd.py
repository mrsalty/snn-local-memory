"""Bin SHD h5 spike events into dense (N, T=100, C=700) uint8 count tensors.

Predeclared: window [0, 1.0) s, 100 bins of 10 ms, all 700 channels, counts per
bin (not clipped); events at t >= 1.0 s are dropped. Validation = train speaker 9
(the speaker whose sample count is closest to 10% of train), speaker-disjoint.
"""
import sys

import h5py
import numpy as np

T, C, T_MAX, VAL_SPEAKER = 100, 700, 1.0, 9


def bin_file(path):
    h = h5py.File(path, "r")
    times, units = h["spikes/times"], h["spikes/units"]
    labels = np.array(h["labels"], dtype=np.int64)
    speakers = np.array(h["extra/speaker"], dtype=np.int64)
    x = np.zeros((len(labels), T, C), dtype=np.uint8)
    dropped = 0
    for i in range(len(labels)):
        t = np.asarray(times[i])
        u = np.asarray(units[i]).astype(np.int64)
        keep = t < T_MAX
        dropped += int((~keep).sum())
        b = np.floor(t[keep] / T_MAX * T).astype(np.int64)
        np.add.at(x[i], (b, u[keep]), 1)
    return x, labels, speakers, dropped


def main(data_dir):
    tr, ytr, sptr, d1 = bin_file(f"{data_dir}/shd_train.h5")
    te, yte, spte, d2 = bin_file(f"{data_dir}/shd_test.h5")
    val = sptr == VAL_SPEAKER
    np.savez(
        f"{data_dir}/shd_binned.npz",
        x_train=tr[~val], y_train=ytr[~val], x_val=tr[val], y_val=ytr[val],
        x_test=te, y_test=yte,
    )
    print("train", (~val).sum(), "val", val.sum(), "test", len(yte),
          "dropped events train/test", d1, d2, "max count", tr.max(), te.max(),
          "mean count/sample", tr.sum((1, 2)).mean())


if __name__ == "__main__":
    main(sys.argv[1])

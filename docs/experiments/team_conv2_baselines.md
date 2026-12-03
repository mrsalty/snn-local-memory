# team_conv2_baselines: tuned backprop references in the 032 protocol

Status: predeclared (written before any screen ran; results appended below).

## Predeclared protocol

- Split: 024/032 split (54,000 train; last 600/class of official train = 6,000
  validation; official 10,000 test). Selection on MNIST validation, seed 0 only.
  Frozen config tested on seeds 0-2 on MNIST and transferred unchanged to
  Fashion-MNIST. No augmentation.
- Recipe (all models): AdamW, batch 128, per-step cosine decay to 0, 15 epochs,
  final-epoch model (no early stopping). PyTorch default init.
- Inputs: MLP reads raw pixels; conv models read the deterministic ON/OFF LCN
  firing probabilities of the 032 retina (gain 3), i.e. analog, no spike sampling.
- Models:
  1. `mlp_512`: 784-512-10, ReLU.
  2. `cnn1`: conv 128 5x5 (pad 2) - ReLU - max-pool 7 (4x4 grid, 2048 features,
     same grid/width as the 032 local layer) - linear.
  3. `cnn2`: conv 128 5x5 - ReLU - max-pool 2 - conv 256 3x3 - ReLU - max-pool 2
     (7x7x256) - linear.
  4. `cnn2_wta`: same shapes as `cnn2`, but each conv is the local nonlinearity:
     unit-norm filters, cosine to the input patch, per-location top-k evidence
     (k-th minus (k+1)-th cosine), per-location unit norm; 2x2 average (= sum/4)
     pooling. k1 = 4 of 128, k2 = 8 of 256 (same 1/32 sparsity). No biases.
     Gradient variants: `hard` (autograd through hard top-k; exact a.e.) and `st`
     (forward hard; backward through dense relu(cosine) surrogate).
- Sweeps (validation, seed 0):
  - models 1-3: lr in {3e-4, 1e-3, 3e-3} x weight decay in {0, 0.05} (6 cells).
  - model 4 (compute-limited, ~12 min/run): stage A grad in {hard, st} at lr 1e-3,
    wd 0; stage B lr in {3e-4, 3e-3} for the stage-A winner. wd fixed at 0 because
    filters are renormalised every forward (decay would act only on the head).
    Any run with a non-finite loss is excluded and reported as unstable.
- Reported: per-seed test, mean +- sd, params, epochs, chosen hyperparameters.

## Deviations (dated)

**2026-12-03, 11:43 CET: 15 → 8 epochs for every model (written before any 8-epoch
result existed).**
The first attempt at the screens died with an empty log; only the `mlp_512` screen JSON
survived. On restart, timing smokes (1 or 2 epochs on a 12k subset, MPS, with another
team agent's jobs on the same GPU) gave about 2.6 / 5 / 12.7 min per 15-epoch run for
`cnn1` / `cnn2` / `cnn2_wta`. The whole protocol (16 screen runs + 24 confirm runs)
would take about 3.7 h of serial GPU time. A restarted 15-epoch screen with four
processes in parallel ran `mlp_512` about 7x slower than when it ran alone (111 s vs
15 s per run), so running in parallel bought little. The budget was about 2 h, so I
stopped the 15-epoch screen after 4 of the 6 `mlp_512` cells, before any conv result.
It was rerun from scratch with **8 epochs for every model**, in both screens and
confirms. Everything else is unchanged: AdamW, batch 128, cosine to 0 over the
(shorter) run, final-epoch model, grids, seeds, split and Fashion transfer. The
aborted 15-epoch `mlp_512` validation cells (not used for selection) were
lr 3e-4 / wd 0: 97.67, lr 3e-4 / wd 0.05: 97.60, lr 1e-3 / wd 0: 98.42,
lr 1e-3 / wd 0.05: 98.40 (`outputs/aborted_15ep/`).
Effect: all references are trained for about half the predeclared schedule. They are
likely a little under-trained, `cnn2_wta` most of all (its sparse top-k gradient
learns slowly), so the gaps between these references and the local stack are, if
anything, flattering to the local stack.

**Execution detail (not a protocol change).** `cnn2_wta` stage A (hard, st) and
stage B (two lrs) each run as two parallel processes. Their screen JSONs are merged by
`scripts/merge_team_conv2_screens.py`, which applies the same selection rule as
`run_conv2_baselines.py`: the best finite validation accuracy, with the earlier cell
winning ties. Stage B reuses the merged stage-A winner's grad. The final freeze is
taken over all four cells (A ∪ B), so the stage-A lr 1e-3 cell can still win. The
driver is `scripts/run_team_conv2_all.sh` (`EPOCHS=8`).

---

*Everything below was written after the runs (2026-12-03, 14:10 CET).*

## Results

All runs use **8 epochs** (see the deviation above), AdamW, batch 128, cosine to 0,
the final-epoch model, and no augmentation. Selection used MNIST validation, seed 0
only. The frozen MNIST config was transferred unchanged to Fashion-MNIST. Device: MPS,
torch 2.14.0, shared with other agents' jobs. Raw data:
`results/team_conv2_baselines_{screen,mnist,fashion-mnist}_*.json`; logs in
`results/team_conv2_baselines_logs.txt`.

### Validation screens (MNIST, seed 0)

| model | lr | wd | grad | val % |
|---|---:|---:|---|---:|
| mlp_512 | 3e-4 | 0 / 0.05 | – | 96.67 / 96.70 |
| mlp_512 | 1e-3 | 0 / 0.05 | – | 98.03 / 98.05 |
| **mlp_512** | **3e-3** | **0** / 0.05 | – | **98.47** / 98.47 |
| cnn1 | 3e-4 | 0 / 0.05 | – | 98.20 / 98.22 |
| cnn1 | 1e-3 | 0 / 0.05 | – | 98.88 / 98.85 |
| **cnn1** | **3e-3** | **0** / 0.05 | – | **99.13** / 99.07 |
| cnn2 | 3e-4 | 0 / 0.05 | – | 99.00 / 99.02 |
| **cnn2** | **1e-3** | **0** / 0.05 | – | **99.23** / 99.18 |
| cnn2 | 3e-3 | 0 / 0.05 | – | 99.13 / 99.12 |
| cnn2_wta (A) | 1e-3 | 0 | hard / st | 98.98 / 98.97 |
| cnn2_wta (B) | 3e-4 | 0 | hard | 98.33 |
| **cnn2_wta (B)** | **3e-3** | **0** | **hard** | **99.25** |

Stage A was a near-tie (hard 98.98 against st 98.97), so the rule picked `hard`.
The mlp_512 ties at lr 3e-3 (98.47 both) went to the first cell, wd 0. **No run was
unstable**: every epoch of every screen and confirm run had a finite loss.

### Test confirms (seeds 0, 1, 2; mean ± sample sd)

| model | params | frozen (lr, wd, grad) | MNIST per seed | **MNIST** | Fashion per seed | **Fashion** |
|---|---:|---|---|---:|---|---:|
| mlp_512 | 407,050 | 3e-3, 0, – | 98.31, 98.38, 98.43 | **98.37 ± 0.06** | 88.93, 88.96, 88.92 | **88.94 ± 0.02** |
| cnn1 | 27,018 | 3e-3, 0, – | 99.21, 99.12, 99.15 | **99.16 ± 0.05** | 92.09, 92.07, 91.92 | **92.03 ± 0.09** |
| cnn2 | 427,146 | 1e-3, 0, – | 99.25, 99.30, 99.30 | **99.28 ± 0.03** | 92.87, 92.79, 92.84 | **92.83 ± 0.04** |
| cnn2_wta | 426,762 | 3e-3, 0, hard | 99.26, 99.25, 99.19 | **99.23 ± 0.04** | 92.02, 92.02, 92.00 | **92.01 ± 0.01** |

Final-epoch training accuracy (MNIST / Fashion): mlp_512 99.95 / 92.3; cnn1 99.65 /
95.4; cnn2 99.95 / 98.6; cnn2_wta 99.99 / 99.4.

### Reading

- **All three conv references beat the local stack** (team_conv2_stack learned
  concat 98.95 / 89.94; its analog stack 99.15 / 90.64). On Fashion the gap is
  2–3 points. Even `cnn1`, one backprop conv layer with the same 4×4 / 128-map grid
  as the local layer 1 and only 27k parameters, reaches 99.16 / 92.03.
- **The cosine top-k nonlinearity costs little under backprop.** On MNIST,
  `cnn2_wta` (99.23) is within seed noise of `cnn2` (99.28). On Fashion it is
  0.8 points behind (92.01 against 92.83), and it overfits more (99.4 % train).
  The gap between the local stack and these references therefore comes mostly
  from how the filters are learned, not from the k-WTA encoding.
- The MLP is slightly better than the untuned 20-epoch MLP-512 in doc 032 (98.18 /
  88.85).

### Caveats

- **8 epochs, not the predeclared 15**, for every model. All references may be a
  little under-trained, so the gaps to the local stack are lower bounds.
- **Boundary optima.** mlp_512, cnn1 and cnn2_wta selected lr 3e-3, the largest lr
  in the grid. A larger lr might do better still; this was not screened, as the
  protocol requires.
- **Shapes match the local stack only partly.** Width 256 and k2 = 8 match the
  sibling freeze (team_conv2_stack: K2 = 256, k2 = 8). But this protocol's
  `cnn2`/`cnn2_wta` read out a 7×7×256 layer-2 grid (12,544 features) through a
  linear head and use no layer-1 features. The local stack reads a 2×2 layer-2 grid
  concatenated with the 4×4 layer-1 features (3,072). So `cnn2_wta` is a
  "same nonlinearity, same widths" reference, not a feature-for-feature twin.
- One selection seed; differences below about 0.1 point on validation (wta hard
  vs st, cnn2 wd 0 vs 0.05) are within noise.
- MPS nondeterminism means reruns can differ in the last decimal.
- Timing (wall clock on a shared GPU): cnn2_wta ~12–15 min per 8-epoch run with
  2–4 jobs in parallel. The cnn2 MNIST confirm stalled for about 30 min mid-run
  (a host-side pause; the loss trajectory is unaffected). Total compute was about
  2.5 h wall including the aborted 15-epoch start.

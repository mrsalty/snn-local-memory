# Team CIFAR-10 backprop ceilings (R1' same-architecture, R2-long standard CNN)

Status: protocol predeclared, before any R1'/R2-long training step
was run. Results are appended below the protocol; any change after that is a dated
deviation.

## Question

The local KP three-factor ladder (`team_cifar_local_ladder.md`) reaches 62.67 / 66.17 /
69.13 / 70.98 % test (IF T=4, shared softmax-delta readout, seeds 0-2) at D = 1..4.
The previous same-architecture backprop reference R1 (`team_cifar_reference_ladder.md`)
is **not a valid ceiling**: random init, 4 epochs, fp16 autocast, gradient only through
the hard top-k, and it degrades with depth (60.96 / 61.20 / 58.15 / missing).
The standard CNN reference R2 was trained for only 4 epochs, n = 1.

Here we build credible ceilings:
- **R1'**: exactly the local architecture, trained end to end by backprop, starting from
  the same sampled-patch dictionaries the local arms start from, fp32, with a
  straight-through top-k so gradients reach every channel, 20 epochs.
- **R2-long**: the standard CNN with the same 20-epoch recipe.

Does R1' beat KP at every depth (i.e. is it a real ceiling), by how much, and how does
the remaining gap compare with the gap to R2-long?

## Shared spec (unchanged; identical code)

- Data, split, LCN ON/OFF input, IF coder: `src/snn/cifar.py` (45k train / 5k val /
  10k official test, **no augmentation**).
- Architecture family: L1 5x5 conv, L2-L4 3x3 conv, width 256, 2x2 pooling after every
  layer. Cosine arm: unit-norm filters, cosine to the input patch, per-location top-k
  evidence (k = 8: k-th minus (k+1)-th cosine), per-location unit norm, 2x2 average pool.
- Shared readout: `snn.cifar_ladder.softmax_delta_readout` (lr 0.5, eps 1, batch 128,
  20 epochs, train-standardised features, seed = run seed) on every layer's post-pool
  map pooled to min(4, side), concatenated. Identical code and settings to both ladders.
- Own head: the network's linear head on the same feature geometry (trained end to end).

## Arms

### R1' (same-architecture backprop ceiling)
- Forward = exactly `cos_topk` of the local ladder (hard top-k k = 8, evidence =
  cos - (k+1)-th cos for the top k, zero elsewhere, per-location unit norm), 2x2 average
  pool. Analog activity during training (as R1).
- **Top-k gradient: straight-through with a softplus surrogate (predeclared).**
  `soft = tau * softplus((cos - c_{k+1}) / tau)`, `act = soft + (hard - soft).detach()`
  with `c_{k+1}` the (k+1)-th largest cosine at that location (not detached, as in the
  hard rule). The forward value is the hard top-k evidence exactly; the backward pass
  gives every channel the gradient `sigmoid((cos - c_{k+1}) / tau)`, so non-winning
  channels near the threshold also learn. **tau = 0.1** (cosines live in [-1, 1]).
- **Initialisation**: per seed s, layer l's filters = `learn_layer(rule="sampled",
  seed=s)` built greedily on the frozen analog code of the sampled lower layers, i.e.
  exactly the R3-sampled dictionary of seed s (bit-identical to the reference ladder's
  sampled arm). The local KP arms start layer 1 from the same tensor; their layers 2-4 are
  sampled from the code of the already KP-trained lower layers, which end-to-end training
  cannot reproduce (disclosed). The unit-norm filters are multiplied by sqrt(fan-in)
  (the forward pass is scale invariant, so features are unchanged) so the parameter scale
  matches the Gaussian init for which the R1 Adam lr was tuned.
- Head: `nn.Linear` (PyTorch default init) on the shared feature geometry.
- Optimiser: AdamW, wd 5e-4, per-step cosine schedule to 0, batch 128, cross-entropy,
  **20 epochs, fp32 (no autocast)**, seed = run seed (init sampling, minibatch order).
- **Screen (val only, seed 0, D = 2, exactly 2 variants):** lr in {1e-3, 3e-3}
  (3e-3 = R1's frozen choice; 1e-3 because training now starts from a useful init).
  The top-k surrogate (ST, tau 0.1) is predeclared and not screened: the lr is the more
  consequential unknown at a new epoch budget and init. Selection metric (primary):
  shared-readout val accuracy, **IF T = 4** features (the confirm coding); tie-break
  (< 0.3 pt) own-head val. The chosen lr is frozen for all depths and seeds.
- Encoding for the readout: the trained filters are run through the shared
  `local_forward` (hard top-k), analog and IF T = 4. Confirm number = IF; analog also
  reported.

### R2-long (standard CNN)
- `LadderNet(kind="cnn")`: conv (no bias) + BN + ReLU + 2x2 max pool, same widths and
  kernels, linear head on the shared geometry.
- Same recipe as R1': AdamW, cosine, batch 128, 20 epochs, fp32. lr 1e-3, wd 5e-4 =
  R2's frozen 4-epoch screen choice (the four R2 configs were within 0.4 pt); **not
  re-screened** (budget). Analog only (BN-ReLU activations are unbounded; no IF form).

### Epoch budget rule
A timing smoke (30 training steps of R1' D = 4 fp32 and R2 D = 4, no evaluation, no
accuracy recorded) is run first. If 20 epochs of the priority cells (screen x2 at D = 2,
R1' D = 4, R2 D = 2 and D = 4, seed 0) cannot fit in ~5 h of wall time, the epoch count
is reduced **for all arms alike** and recorded as a dated deviation before any training
run starts.

## Order (shared machine; one training process at a time)
1. R1' screen D = 2 seed 0: lr 1e-3, lr 3e-3 (val only).
2. Freeze lr. R1' D = 4 seed 0; R2-long D = 2 and D = 4 seed 0.
3. D = 1 and D = 3 seed 0 (R1', R2-long).
4. Seeds 1-2, by increasing depth.
Whatever completes is reported with n per cell. The screen run at the chosen lr is reused
as the D = 2 seed-0 confirm (training never sees val or test).

## Readings (predeclared)
- **R1' is a real ceiling at depth D** iff R1'(IF, shared readout) test > KP test mean
  (62.67 / 66.17 / 69.13 / 70.98) by >= 0.5 pt. Reported as R1' - KP per depth for the
  shared readout, and R1' own head - KP for the own head.
- **Architecture cost** at depth D = R2-long - R1' (shared readout; and own heads).
- **Rule cost** at depth D = R1' - KP (shared readout).
- If R1' < KP at some depth, "KP beats same-architecture backprop" is stated only with
  this R1' recipe's limits listed (one lr screen, one surrogate, no augmentation).
- Spike cost for R1': IF - analog (shared readout).

## Files
- Code: `src/snn/cifar_ceiling.py` (ST top-k, sampled init, resumable trainer),
  `scripts/run_cifar_backprop_ceilings.py`.
- Raw rows: `outputs/cifar_ceiling/results.jsonl` (worktree), copied to
  `docs/experiments/results/team_cifar_backprop_ceilings_rows.json` and summarised in
  `docs/experiments/results/team_cifar_backprop_ceilings_summary.json`.

## Results

### Final table (test, n = 3, complete)

Selected R1' lr: 3e-3 (val screen: own-head 69.48 vs 66.20 at 1e-3). Shared = the shared
softmax-delta readout (IF T=4 unless noted); own head = each network's trained classifier.
KP = the local ladder (IF, shared readout, n = 3).

| D | KP (IF, shared) | R1' IF shared | R1' own head | R2-long shared | R2-long own head |
|---|---|---|---|---|---|
| 1 | 62.67 | 60.94 ± 0.22 | 66.48 ± 0.12 | 64.14 ± 0.17 | 69.99 ± 0.03 |
| 2 | 66.17 | 61.61 ± 0.33 | 69.68 ± 0.15 | 70.18 ± 0.18 | 77.82 ± 0.07 |
| 3 | 69.13 | 59.97 ± 0.23 | 68.15 ± 0.25 | 75.82 ± 0.23 | 81.61 ± 0.20 |
| 4 | 70.98 | 59.46 ± 0.40 | 68.05 ± 0.13 | 79.68 ± 0.08 | 82.74 ± 0.15 |

The seed-0 readings used in the review below are confirmed at n = 3: R1' (backprop through
the cosine top-k layer) underfits and gets worse with depth, while R2-long improves steadily
with depth. Full rows: `docs/experiments/results/team_cifar_backprop_ceilings_{rows,summary}.json`.

### Interim notes kept from the run

**Deviation (the queue log shows it):** the predeclared timing
smoke was skipped; the queue (`scripts/run_cifar_ceiling_queue.sh`, under
`caffeinate -i -w <queue pid>`) went straight to the screen. No epoch-count change was
made: all arms keep 20 epochs.

**Machine:** the laptop went into clamshell sleep on battery during the screen.
`caffeinate -i` does not prevent clamshell sleep on battery, so since then training only
advances during ~20 s dark wakes every 15 min (the lr 3e-3 screen run's epoch 1 logged
6510 s wall). Every epoch is checkpointed (atomically, so a power loss cannot
corrupt the checkpoint); rerunning the queue skips finished rows and resumes the
partial run. Nothing below is affected by the stall other than wall time.

**R1' screen, D = 2, seed 0, validation only (completed: lr 1e-3; pending: lr 3e-3).**

| run | shared readout val, IF T=4 | shared readout val, analog | own-head val | final train loss | train wall |
|---|---|---|---|---|---|
| R1' lr 1e-3, 20 ep, fp32, ST tau 0.1 | 59.84 | 60.12 | 66.20 | 0.923 | 2498 s |
| KP (local ladder, seed 0, same readout) | 66.84 | (analog build 66.70) | n/a | | 444 s |
| sampled init (R1' start point, local ladder) | 56.28 | | n/a | | 0 |

Interim reading (not a confirm number; val, n = 1, one of two lrs): at lr 1e-3, the
same-architecture backprop net is **7.0 pt below KP** through the shared readout and its
own head (66.20) is also **below KP's shared readout** (66.84). It underfits (train CE
0.92 after 20 epochs; head val still rising at epoch 15-20: 66.06 -> 66.20), so the
hard top-k with a straight-through softplus surrogate is a poor optimisation target at
this lr. The lr 3e-3 run (epoch-1 train CE 1.52 vs 1.79) may change this; the selection
rule stays as predeclared.

## Step-1 review

Adversarial review of the DFA/shuffled-label controls and the seed-0 backprop ceilings.
No training was run. One cheap CPU check was run on the saved seed-0 checkpoints
(script: reviewer scratchpad `probe.py`, 2 threads, ~5 min): own-head train accuracy on
a fixed 10k train subset, and the shared readout vs an Adam logistic regression (40
epochs, standardised, with bias), both fit on the same 10k subset, scored on val.
Backprop cells are n = 1 (seed 0); KP/DFA/shuffled cells are n = 3.

### A. Controls: verified
- **Provenance.** `runs/cifar/frozen.txt` (`FROZEN eta=0.1 exact_lr=0.003`) was written
after the val-only screens (`s1_*`, `test: false`) and
  before the first test run (`c_a_seed0`). The DFA/shuffled runs (`c_b_seed*`)
  carry eta 0.1 and identical configs. The copies in
  `team_cifar_local_ladder_runs/` are byte-identical to the worktree originals.
- **Same settings.** The `c_a` (kp, sampled) and `c_b` (dfa, kp_shuffled) configs are
  identical (k 8, IF T=4, 2 epochs/layer, eta 0.1, head_lr 32, wd 2e-3, b_init 0.01).
  In `train_layer_local` the arms differ only in whether B gets the head's delta update
  (kp, kp_shuffled) or stays at its random init (dfa), and in the label permutation
  (kp_shuffled). All arms use the same generator seed, so they get the same initial B,
  the same sampled init and the same batch order. The shuffled arm draws one extra
  `randperm`, so its batch order differs: harmless.
  The per-filter RMS normalisation of the update means that DFA's small fixed B scale
  does not shrink its step.
- **Table.** Recomputed from the JSONs; every mean, sd and paired difference in the doc
  matches. The only difference is DFA - sampled at D4: 13.38 as a mean of paired
  differences vs 13.39 in the doc (rounding).
- **Small overstatement.** "DFA recovers about 80-85% of KP's gain over sampled" is
  77/77/79/84% at D1-4 (4.61/5.82, 7.76/10.02, 11.14/14.04, 13.39/16.02). The doc
  should say "77-84%".
- **Caveats the doc does not state.**
  - DFA used KP's eta (not screened separately), which favours KP.
  - Shuffled KP is flat from D2 to D4 (40.1 / 40.0 / 39.9). The deeper shuffled layers
    add nothing, so the 15-pt deficit is created in layer 1.
  - With the same rule, the readout differences across arms still include KP's
    home-advantage readout (see B3).

### B. R1' audit
1. **Is it the same architecture?** Partly.
   - The forward is the same hard cosine top-k, k=8, with per-location unit norm and
     2x2 average pooling.
   - The IF/analog encoding for the readout goes through the shared `local_forward`.
   - The shared readout is the same `softmax_delta_readout` code and settings. The
     worktree's `cifar_ladder.py` differs from the KP worktree's only by `.float()`
     casts, a no-op in fp32.
   - Differences:
     - R1' trains on analog activity, while KP trains with IF in the loop.
     - R1' layers 2-4 start from sampled-on-sampled dictionaries, while KP layers 2-4
       are sampled from KP-trained lower layers.
     - The own head is an `nn.Linear` on unstandardised features, with bias.
   - All of these are disclosed. Spike cost for R1' is small: IF - analog = -0.28
     (D2) and -0.18 (D4).
2. **Straight-through top-k: reasonable but not neutral.**
   - The forward value is exact. The backward gives every channel
     sigmoid((cos - c_{k+1})/0.1) through `normalize`, evaluated at the hard
     activation.
   - It is one predeclared surrogate (tau not screened). A sharp surrogate on a
     256-way top-k with per-location normalisation is a hard target, so the R1'
     numbers measure "backprop through this surrogate", not the architecture's
     capacity.
3. **Under-optimised? It underfits, but more epochs would not help.**
   - Final train CE is 0.65 (D2) and 0.49 (D4), against R2's 0.047 (D2) and 0.0007 (D4).
   - Own-head train accuracy on 10k train images: **R1' 79.8% (D2), 86.8% (D4); R2
     99.98% (D2)**.
   - Val head accuracy is flat for the last 10 epochs (D2 68.76 -> 69.48; D4 67.90 ->
     68.04) under a cosine schedule that anneals to 0. More epochs would not help.
     A higher lr might: 3e-3 is the top edge of a two-point grid, and it beat 1e-3 by
     1.9 pt.
   - R1' own head gets **worse** with depth (69.55 -> 67.92), as the old R1 did.
     Backprop cannot use depth in this layer design under this surrogate.
4. **Was the lr selection valid?** Yes.
   - Val-only screen at D2, seed 0. IF shared-readout val: 61.78 (3e-3) vs 59.84
     (1e-3), a margin of 1.94 > 0.3, so 3e-3 was picked by the primary metric, as
     predeclared.
   - The selection was made by code in the queue script before any test row. The
     D2 confirm reused the screen checkpoint, as declared. The run order followed
     the protocol.
   - Disclosed deviations:
     - the timing smoke was skipped;
     - R2-long's lr was inherited from the 4-epoch screen, not re-screened.
5. **Is the shared readout a fair yardstick? No. It is a strongly underfitting probe.**
   - Fit on 10k train images, it reaches only **58.2 / 67.0 / 57.1% train accuracy**
     (R1' D2 / R2 D2 / R1' D4).
   - An Adam logistic regression on the same features and subset beats it on val by
     **+7.9 (R1' D2), +12.6 (R2 D2) and +9.2 (R1' D4)**.
   - On the full 45k set, a linear map with 69.55% test on R1' D2 analog features
     exists (the own head), but the shared readout finds only 61.80.
   - The shared readout therefore rewards features shaped for an NLMS delta rule
     without bias. KP's local heads are trained with that same rule on the same 4x4
     geometry (home advantage).
   - **"KP beats same-architecture backprop through the shared readout" is
     confounded by the readout.** KP features were not probed with a convergent
     readout: the KP ladder does not save weights.
6. **Verdict: R1' is not a credible ceiling.**
   - It fails the predeclared test (R1' must beat KP by >= 0.5): R1' - KP = **-4.65
     (D2), -11.16 (D4)** through the shared readout.
   - Through its own head: +3.38 (D2), -3.06 (D4) against KP's shared readout, a
     mixed-readout comparison.
   - It is a valid lower bound on what backprop with an ST surrogate does in this
     architecture. It is not an upper bound on what the architecture can do.
   - Seeds 1-2 cannot change this: the margins are 10-30x KP's seed sd.

### C. Gap decomposition: KP (shared readout, IF) to R2-long (own head)
Test %. KP is the mean of n = 3; every backprop cell is n = 1 (seed 0). R2 is analog
only, so the R1' -> R2 design term compares R1' IF with R2 analog. With R1' analog
instead, the term is 0.28 (D2) and 0.18 (D4) smaller.

| term (chain step) | D=2 | D=4 |
|---|---|---|
| KP shared (start) | 66.17 | 70.98 |
| (iii) rule: R1' shared - KP shared | **-4.65** | **-11.16** |
| (ii) layer design, shared readout: R2 shared - R1' shared | **+8.65** | **+19.79** |
| (i) readout: R2 own head - R2 shared | **+7.62** | **+3.14** |
| = total: R2 own head - KP shared | 11.62 | 11.77 |
| cross-check, (ii) via own heads: R2 own - R1' own | +8.24 | +14.83 |
| cross-check, (i) for R1': own - shared | +8.03 | +8.10 |
| shared-readout gap R2 - KP | +4.00 | +8.63 |
| logreg on 10k (val, seed 0): R2 - R1' | +12.6 (75.6 vs 63.0) | n/a (R1' 62.0) |

Reading:
- **The layer design dominates, and it grows with depth.**
  - Under backprop, the conv-BN-ReLU-maxpool stack gains +9.4 pt from D2 to D4 on
    the shared readout and +5.0 on its own head.
  - The cosine-top-k stack loses 1.7 on both readouts.
  - The design ranking holds under a convergent probe, so it is not a readout
    artefact.
- **The rule term is negative, but this is not evidence that KP is better than
  backprop.** R1' is an ST-surrogate artefact plus a readout home advantage.
  The rule's true cost on a trainable architecture is **unmeasured**.
- **F4's "flat gap / 82-84% of headroom" claim does not survive 20-epoch R2.**
  - The shared-readout gap is +4.0 (D2) -> +8.6 (D4), not +2.3 -> +3.0.
  - KP's share of the sampled-to-R2 headroom is 71% (D2) -> 65% (D4), falling.
  - Against R2's own head the gap is flat (11.6 / 11.8).
  - All of this is n = 1 for R2. Treat the trend as provisional until seeds 1-2 land.
- **The readout term is large and arm-dependent:**
  - R2: 7.6 (D2) -> 3.1 (D4);
  - R1': 8.0 -> 8.1;
  - KP: unknown.
  Every comparison through the shared readout carries a ±several-pt bias of unknown
  sign per arm.

### D/E. Verdict and step-2 recommendation
- **Controls: GO.**
  - Label-derived per-layer error is required: shuffled labels sit 15-19 pt below
    the floor.
  - Aligned KP feedback adds a robust +1.2 to +2.9 pt over DFA, with 12/12 paired
    seed differences positive.
  - Fix the "80-85%" wording to "77-84%".
- **R1' as ceiling: NO-GO.** Do not cite "KP beats same-architecture backprop" as a
  result. Cite it only as "beats this ST-surrogate R1' through the NLMS shared
  readout".
- **Step 2: GO, but not on the cosine-top-k layer.**
  - Building a 6-8 layer network from the current layer is not supported. Backprop
    itself cannot use depth in that design (R1' D2 -> D4: -1.7 shared, -1.6 own
    head), while the standard design gains +9.4 shared.
  - Nøkland & Eidnes' 92% uses conv-BN-ReLU-maxpool VGG blocks.
  - **First change:** add a local arm, `kp_std`, to `local_ladder.py` that keeps the
    KP three-factor rule (local 4x4 head, Kolen-Pollack B, one-step error, no
    cross-layer autograd). It replaces the layer with:
    - conv (no bias, Kaiming or sampled init);
    - per-channel normalisation from running statistics (BN-style affine, local);
    - ReLU, or an IF threshold for the spiking version;
    - 2x2 max pooling;
    - backward through the local ReLU derivative and the max-pool switches only.
  - Run `kp_std` and `dfa_std` at D=2 and D=4, seeds 0-2, with the existing protocol,
    against R2-long. This directly measures the rule cost on a design that backprop
    can train.
  - In the same change, add a **convergent linear probe** for every arm (Adam
    logistic regression with bias, or L-BFGS, on the full train split), alongside the
    shared readout and the own heads. KP ladders must save weights so they can be
    probed.
- **Do next, in this order:**
  1. Train all local layers simultaneously instead of greedily for 2 epochs each,
     and match epoch budgets with the backprop arms. KP currently gets 2
     epochs/layer vs 20 for backprop, and KP's eta sits at the top of its grid.
  2. Add crop+flip augmentation to all arms.
  3. Only then widen and deepen to VGG-8 shape.
- **Unsupported, do not claim:**
  - any R1'/R2 trend across depth beyond seed 0;
  - "the limit is the learning rule, not locality" (F4). The design term now
    dominates, and the rule term on a good design has not been measured.

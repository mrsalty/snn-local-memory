# Handoff: local-learning SNN team run

This document is the single entry point for continuing the multi-agent investigation run. It records:
- what was asked;
- what was run, where every artifact lives, and what was found;
- what is unfinished;
- what to do next.

Read it top to bottom before touching any code.

All code, docs and results from the team run were merged into the main tree. The original git worktrees under `.claude/worktrees/` are local-only and gitignored; they may still hold a few finishing background runs (see §7).

---

## 1. Goal and decisions (agreed with the user)

| Decision | Detail |
|---|---|
| **Project goal** | Learning **without backprop**: local, online plasticity that a neuromorphic chip could run. Efficient inference of backprop-trained SNNs is **not** the goal. Backprop networks are used **only as reference ceilings** to measure the cost of locality. |
| **Benchmark** | Main benchmark moved from MNIST/Fashion-MNIST to **CIFAR-10**. MNIST/Fashion gaps (0.3–0.5 pt) sit at seed noise, and those datasets barely need depth. Fashion-MNIST is kept only as a ~10-min wiring check for new rules. |
| **Supervision** | Pursue **both** local supervised (layer-local heads) and local self-supervised learning. Compare them on the **same deep architecture** with a **label-efficiency curve** (readout trained on 1% / 10% / 100% labels). A hybrid arm (self-supervised plus label error when available) is planned. |
| **Sequencing** | Next runs are proposed in §8 and must be approved by the user before launch. |
| **Conventions** | Never add `Co-Authored-By: Claude` (or any Claude attribution) to commits. Other agents share this repo and use numbered experiment docs (030–034 are taken), so docs from this run use unnumbered `team_<slug>.md` names. |

---

## 2. Starting point (before this run)

- Baselines inherited from earlier sessions (test accuracy, seeds 0–2, MNIST / Fashion-MNIST):
  - exp 024, rate competitive features with local delta readout: 96.30 / 84.71;
  - exp 025, spike-trace encoder: 96.24 / 84.03;
  - exp 026, event-competitive E/I encoder: failed at chance (0.100 validation).
- Exp 027 (Forward–Forward SNN reproduction of `mngh-cs/SNN_FF` @ `409eaef`) never finished. No result exists; restart from scratch if wanted.
- Exps 028 (depth) and 029 (continual/temporal) are protocol-only docs.
- **Other agents** worked concurrently on first-spike / latency-race decoders: docs 030–034, `first_spike_window_probe.md`, `matched_rate_decoder_control.md`, `fashion_race_representation_diagnostic.md`. Matched-rate controls there show **first-spike timing carries no extra class information**. That line is an efficiency (spikes-per-inference) track, not an accuracy route.

---

## 3. Chronology of team runs

Each team was a scripted multi-agent workflow. Every experimenter worked in its own git worktree, and the results were merged afterwards. The exact team prompts are in `workflow_scripts/` next to this file.

| # | Workflow | Agents | Question | Outcome |
|---|---|---|---|---|
| 1 | `snn-competitive-push` | SOTA researcher, 2 experimenters, adversarial reviewer | SOTA survey, then two experiments to push the 024→026 line | Event-WTA v2: negative. Conv patch features: competitive on MNIST/Fashion, but the gain is architectural |
| 2 | `snn-conv2-stack` + a resumed baseline agent | layer-2 experimenter, baseline engineer, reviewer | Does a locally learned 2nd conv layer make plasticity matter? | No: learned = sampled patches. Tuned backprop baselines established |
| 3 | `snn-gap-first-principles` | theory, neuro and ML thinkers, chief scientist | Why the gap? Which parts are fundamental and which are artifacts? | Gap decomposition. Spikes are free with deterministic coding. A label-free local objective is the bottleneck |
| 4 | `snn-cifar-depth-ladder` | reference ladder, local ladder, SHD temporal, chief reviewer | CIFAR-10 depth ladder D=1–4, local three-factor vs backprop; SHD temporal track | Local KP three-factor makes depth pay and keeps a flat ~3 pt gap to a standard CNN. Controls pending |

---

## 4. Findings, from most to least established

### F1. The "SNN cost" was Poisson input noise, not spiking (well established on MNIST/Fashion)
- Bernoulli/Poisson rate input with T=8 has per-pixel SNR ≈ 5.7. Deterministic integrate-and-fire (sigma-delta) input reaches ≈ 93–102 at T=8, and ≈ 24 already at T=4.
  - Rule: `v += p; spike if v >= 1; v -= 1; v0 = 0.5`.
- Fashion-MNIST validation (sampled dictionary, K=256, k=8, ZCA, 7×7 grid; replicated by 3 agents):

  | Input coding | Accuracy |
  |---|---|
  | IF, T=4 | 92.65 |
  | Analog | 92.53 |
  | Bernoulli, T=8 | 91.70 |

- **On CIFAR-10, IF T=4 is not lossless.** It costs about 0.4–0.6 pt for KP features, and up to 1.4 pt for backprop-trained or random features.
- **Use deterministic IF coding going forward.** Consider T>4 on CIFAR.

### F2. Label-free local rules do not beat sampled data patches (well established)
- MNIST/Fashion conv layer 1 (`docs/experiments/team_conv_spike_patch_features.md`):

  | Dictionary | MNIST | Fashion |
  |---|---|---|
  | Learned (winner-only instar) | 98.65 | 89.57 |
  | Sampled patches | 98.66 | 89.66 |
  | Random filters | 97.91 | 88.01 |

- Layer 2 (`team_conv2_stack.md`): learned − sampled = +0.10 / +0.00. Not significant.
- Other label-free rules probed on Fashion-MNIST layer-1 validation:
  - SoftHebb-style soft-WTA: −0.05 to −0.15;
  - DFA random feedback: +0.07;
  - scalar third factor (LVQ): null;
  - neurotrophic selection: null.
- **Mechanism.** With frozen features and a linear readout, the model behaves as a kernel machine. Distortion/density objectives (instar, k-means, SoftHebb) place prototypes on high-variance directions, but the discriminative cues are low-variance. Same result as Coates & Ng 2011.
- On CIFAR-10, instar beats sampled patches by +1.05 / +1.12 / +1.52 / +1.45 at D=1–4, every seed positive. That is real but small, and **both label-free arms get worse with depth**: instar 57.90 → 56.41, sampled 56.85 → 54.96.

### F3. On MNIST/Fashion, design artifacts explained most of the gap (established, mostly validation)
- With no feature learning, the configuration "sampled K=256, k=8, ZCA eps 0.1, 7×7 grid, IF T=4, softmax-delta readout" reaches:
  - MNIST validation 98.97, tying backprop;
  - Fashion validation 92.65, about 0.5 below a width-matched backprop CNN (93.13).
- Gap decomposition by the chief scientist, Fashion-MNIST:

  | Component | Size (pt) | Type |
  |---|---|---|
  | Poisson input noise | 0.7–1.0 | Artifact |
  | Coarse 4×4 readout grid | ~1.0 | Artifact |
  | Capacity / sparsity / whitening | ~0.5 | Artifact |
  | Label-free feature objective | ~0.5 | Fundamental for unsupervised rules |
  | Depth / credit assignment | ~0.7 | Partly fundamental |

- **This baseline was never confirmed on test.** It was superseded by the move to CIFAR-10.

### F4. A per-layer, label-derived vector error signal makes local learning and depth pay off (strong; key controls pending)
- **Method**, "KP three-factor", `src/snn/local_ladder.py`:
  - each layer has a small local linear head on its own output (pooled 4×4), trained with the softmax-delta rule;
  - the head error e is sent back **one step** into its layer through feedback matrix B;
  - each filter updates by `pre_trace × winner_gate × (B·e)`;
  - B is learned by **Kolen–Pollack**: B receives the same local delta update as the head's forward weights, plus decay, so B aligns with no weight transport. Alignment reached 0.92–0.99;
  - layers are trained greedily bottom-up under `torch.no_grad`;
  - all inter-layer messages use IF T=4.
  - The reviewer checked for hidden autograd: there is none. Weight sharing (convolution) is the only non-locality, and every conv arm shares it.
- **CIFAR-10 test** (doc `team_cifar_local_ladder.md`): shared softmax-delta readout over all layers pooled to 4×4, no augmentation, IF T=4 except R2 (analog). Mean ± sd over seeds 0–2 unless n is given.

  | D | Sampled (no learning) | Instar (label-free) | **KP local** | DFA | R1 same-arch backprop (4 ep, n=1) | R2 std CNN, shared readout (n=1) | R2 own head |
  |---|---|---|---|---|---|---|---|
  | 1 | 56.85 ± 0.38 | 57.90 ± 0.14 | **62.67 ± 0.19** | not run | 60.96 | 61.60 | 63.80 |
  | 2 | 56.15 ± 0.16 | 57.27 ± 0.09 | **66.17 ± 0.23** | not run | 61.20 | 68.43 | 73.35 |
  | 3 | 55.09 ± 0.22 | 56.61 ± 0.07 | **69.13 ± 0.48** | not run | 58.15 | 71.83 | 77.94 |
  | 4 | 54.96 ± 0.06 | 56.41 ± 0.06 | **70.98 ± 0.38** | not run | missing | 73.93 | 78.67 |

  Random-filter floor: 54.27 → 50.66.

- **Chief reviewer's verdict:**
  - Measured against the standard CNN with the same readout, the local-vs-backprop gap is −1.1 / +2.3 / +2.7 / +3.0 at D=1–4. That is a one-time jump between D1 and D2, then **flat**.
  - KP recovers a constant **82–84%** of the floor-to-CNN headroom from D2 to D4.
  - Against the CNN's own head the gap is about 7–9 pt, also flat after D2.
  - The gap that **grows** with depth belongs to label-free local rules: KP − instar rises 4.8 → 14.6.
  - **The limit is the learning rule, not locality.**
- **Caveats** (all from the reviewer):
  - R1 (backprop through the cosine top-k architecture) is **not a valid ceiling**. It is random-initialised, trained 4 epochs in fp16, with gradients through a hard top-k, and it gets worse with depth. "KP beats same-architecture backprop" is therefore **not** established.
  - **DFA (random B) and shuffled-label KP controls have not run.** Without them the gain cannot be attributed to *aligned* feedback rather than to any label-derived signal. This is the decisive missing cell.
  - KP heads train on the same 4×4 geometry as the shared readout, which gives KP a home advantage.
  - The "exact local-gradient" arm (60.4, n=2) is not a ceiling: it fits its head better but reads out worse.
  - KP's eta (0.1) is at the top edge of its grid, so KP may be under-tuned.
  - R1 and R2 have n=1 and 4 epochs.
- Cross-ladder identity was verified: split, preprocessing, architecture, readout and IF coder are the same code, and sampled-patch results are bit-identical across both ladders. The reviewer independently reproduced three cells: sampled exactly, instar within 0.1, KP exactly (62.48 test).

### F5. SHD temporal track: local e-prop matches BPTT, but the SNN is undertuned (preliminary)
- Doc `docs/experiments/team_shd_temporal.md`, code `experiments/team_shd/`, status **incomplete**.
- Official SHD test, 12 epochs, about 108k parameters, speaker-disjoint validation:

  | Arm | Test | Train memory per sample | Inference cost per sample |
  |---|---|---|---|
  | GRU-48, BPTT | 73.6 ± 1.5 | 435 kB | 10.9M MACs |
  | ALIF SNN, surrogate BPTT | 53.1 ± 0.6 | 460 kB | 1.36M synaptic events |
  | **ALIF e-prop with Kolen–Pollack feedback**, n=3 | 54.3 ± 2.0 | 854 kB | 1.46M synaptic events |
  | e-prop with random feedback | 51.2 (n=1; more seeds were running) | – | – |
  | Fixed random reservoir + readout | 26.7 ± 2.8 | – | – |

- **Reading:**
  - an online, local, forward-in-time rule trains the recurrent SNN as well as BPTT (statistically tied);
  - `test_eprop_exact.py` confirms that e-prop matches truncated BPTT;
  - the about 19 pt deficit to the GRU is the SNN model (one layer, fixed taus, few epochs; published ALIF/delay SNNs reach 80–95%), not e-prop;
  - the memory claim **failed**: ALIF e-prop stores per-synapse traces, so it only breaks even at T ≈ 200 or with factorising LIF traces;
  - the validation split is noisy.
- **Literature context:** high SHD accuracy is solved by BPTT-trained SNNs. **Matching it with local/online learning is open.**

### F6. Literature position
- Our method combines known ideas:
  - layer-local classifiers (Belilovsky 2019; Nøkland & Eidnes 2019);
  - local readouts per spiking layer (DECOLLE, Kaiser 2020);
  - Kolen–Pollack feedback (Akrout 2019).
- Best backprop-free CIFAR-10: **Nøkland & Eidnes predsim-bpf, 7.8% error (~92%)**, with VGG-8b, augmentation, random label projection and feedback alignment.
- Others: FF variants about 80–83%; SoftHebb (label-free) about 80%; local self-supervised about 80.5%.
- Purely local SNNs on CIFAR-10 report about 60–62% (DECOLLE ResNet-18 61.96%). Teacher-guided Local Tandem Learning (93%) uses a backprop-trained ANN teacher, so it is not backprop-free.
- **Our 71.0% (4 layers, no augmentation) is above the reported purely local SNN results**, though setups are not matched. The open target is a spiking, local reproduction of the ~92% backprop-free result.

### F7. Negative results (closed lines)
- **Event-WTA v2** (`team_event_wta_v2.md`). Feedforward and lateral inhibition, adaptive thresholds, instar STDP, no top-k.
  - Result: 93.44 MNIST / 73.54 Fashion, worse than its no-learning control on Fashion (79.24).
  - Cause: about 1.5 spikes per winner lose graded evidence.
  - Exp 026's chance score was total prototype collapse.
- **Saccade / jitter averaging** on Fashion: +0.2, within noise.
- **ReLU/max-pool gating for unlearned filters:** worse than top-k.
- **First-spike timing as an accuracy route:** no extra information over rate (docs 031–034).

---

## 5. Hypotheses and current verdict
1. Spiking per se does not limit accuracy on static images. A sigma-delta SNN is a quantised ANN: it can tie an ANN but not beat it on static data. IF T=4 costs about 0.5 pt on CIFAR.
2. The binding constraint is **credit assignment without backprop**.
   - Label-free local objectives hit a kernel-machine ceiling that worsens with depth.
   - A label-derived, vector, per-layer signal (three-factor + KP) keeps a flat ~3 pt gap to a 4-epoch standard CNN through 4 layers.
3. **Open:**
   - Is the gain from *aligned* feedback or from any label signal? DFA and shuffled-label controls decide this.
   - Does the gap stay flat at 6–8 layers with augmentation, width and properly trained references?
   - How much of the remaining gap is the cosine top-k layer design rather than the rule?
4. Where SNNs could **win** rather than tie:
   - online learning without BPTT memory (long sequences, LIF traces);
   - sparse inference (1.4M synaptic events vs 10.9M MACs on SHD);
   - temporal/event tasks once the SNN model is tuned.

---

## 6. Where everything lives (repo-relative)

| Track | Doc | Code | Results |
|---|---|---|---|
| Conv spike patch layer 1 (MNIST/Fashion) | `docs/experiments/team_conv_spike_patch_features.md` | `src/snn/conv_competitive.py`, `scripts/run_conv_competitive_classifier.py`, `scripts/diagnose_conv_readout.py`, `scripts/run_conv_spike_patch_confirm.sh`, `tests/test_conv_competitive.py` | `docs/experiments/results/team_conv_spike_patch_*.json` |
| Conv 2-layer stack | `docs/experiments/team_conv2_stack.md` | `src/snn/conv2_stack.py`, `scripts/run_conv2_stack.py`, `scripts/run_conv2_confirm.sh`, `scripts/summarise_conv2_stack.py`, `tests/test_conv2_stack.py` | `docs/experiments/results/team_conv2_stack_*` |
| Tuned MNIST/Fashion backprop baselines | `docs/experiments/team_conv2_baselines.md` | `src/snn/backprop_baselines.py` (incl. `CosineTopK`), `scripts/run_conv2_baselines.py`, `scripts/run_team_conv2_*.sh`, `scripts/merge_team_conv2_screens.py`, `tests/test_backprop_baselines.py` | `docs/experiments/results/team_conv2_baselines_*` |
| Event-WTA v2 (negative) | `docs/experiments/team_event_wta_v2.md` | `src/snn/event_wta.py`, `scripts/run_event_wta_classifier.py`, `scripts/decompose_event_wta.py`, `scripts/run_mlp_baseline.py`, `tests/test_event_wta.py` | `docs/experiments/results/team_event_wta_v2_*.json` |
| CIFAR-10 reference ladder | `docs/experiments/team_cifar_reference_ladder.md` | `src/snn/cifar.py` (loader / split / LCN ON-OFF), `src/snn/cifar_ladder.py`, `scripts/run_cifar_reference_ladder.py`, `scripts/run_cifar_ref_*.sh`, `scripts/summarise_cifar_reference_ladder.py` | `docs/experiments/results/team_cifar_reference_ladder_*.json` |
| CIFAR-10 local KP ladder | `docs/experiments/team_cifar_local_ladder.md` | `src/snn/local_ladder.py`, `scripts/run_local_ladder.sh`, `scripts/select_best.py`, `scripts/summarise_local_ladder.py`, `examples/team_cifar_local_ladder.py` | `docs/experiments/results/team_cifar_local_ladder_*` and the per-run snapshot `team_cifar_local_ladder_runs/` |
| SHD temporal | `docs/experiments/team_shd_temporal.md` | `experiments/team_shd/` (`prep_shd.py`, `shd_temporal.py`, `run_all.py`, `aggregate.py`, `memory_scaling.py`, `test_eprop_exact.py`) | `docs/experiments/results/team_shd_*.json`, `experiments/team_shd/runs/` |

- **Probe scripts and logs** (validation-only exploratory probes): `docs/handoff/2026-12-03_team_run/probes/`. They were written against worktree paths and may need `sys.path` edits to rerun.
  - `theory_d28c/`: encoding / readout grid / dictionary / k sweeps (F1, F3).
  - `chief/`: replication on a new seed and matched-width backprop.
  - `probe_l1.py`, `probe_code.py`, `A.log`, `B.log`, `C.log`: layer-1 rule comparison and the coding probe.
  - `review_032_nospike.py`: the spike-vs-analog ablation.
  - `review_cifar/`: the CIFAR reviewer's reproduction.
  - `local/`: KP gradient checks.
- **Workflow scripts** (the exact team prompts): `docs/handoff/2026-12-03_team_run/workflow_scripts/*.js`. Paths inside them refer to the original worktrees.
- **Data** (gitignored, download yourself):
  - `data/mnist` and `data/fashion-mnist` (see `src/snn/mnist.py`);
  - `data/cifar-10` via `torchvision.datasets.CIFAR10(root="data/cifar-10", download=True)`;
  - SHD via `experiments/team_shd/prep_shd.py`.
- **Shared CIFAR-10 spec** (keep it identical in any follow-up):
  - split: train 45k / val 5k (last 500 per class of the train set) / official test 10k; no augmentation;
  - input: per-image, per-colour 5×5 LCN, then ON/OFF split into 6 channels;
  - architecture: L1 5×5 conv, width 256; L2–L4 3×3, width 256; 2×2 average pooling after each layer;
  - local arms: cosine top-k evidence with k=8 plus per-location unit norm;
  - readout: shared softmax-delta readout (lr 0.5, eps 1, batch 128, 20 epochs, standardised) on the concatenation of every layer pooled to min(4, side);
  - coding: IF T=4 for confirms;
  - protocol: select on validation (seed 0), freeze, then test seeds 0–2.

---

## 7. Unfinished work (do these first)
1. **DFA and shuffled-label KP controls, D=1–4, seeds 0–2.** These are the decisive missing cells. Run them with `scripts/run_local_ladder.sh`, then `python scripts/summarise_local_ladder.py <runs dir>`.
   - At handoff, a background pipeline was still running them in a local worktree. If those results are not in `docs/experiments/results/team_cifar_local_ladder_runs/`, rerun.
   - Reading the result:
     - KP ≫ DFA ≫ shuffled: aligned feedback matters.
     - KP ≈ DFA: any label signal works.
2. **A proper same-architecture backprop reference (R1').** Same sampled-patch initialisation, ≥20 epochs, fp32, straight-through or soft top-k, D=1–4, seeds 0–2. It decides whether the remaining ~3 pt is the rule or the cosine top-k architecture.
3. **Reference ladder gaps:** R1 D=4; R1/R2 seeds 1–2. Consider 8–20 epochs.
4. **SHD:**
   - random-feedback e-prop seeds 1–2;
   - `eprop_sym`;
   - 40-epoch GRU/BPTT.

   `experiments/team_shd/run_all.py` skips finished runs; then run `aggregate.py`.
5. Exp 027 (Forward–Forward reproduction) is still unstarted.

---

## 8. Proposed next steps (start only after the user approves)
1. **Deeper supervised local network** (after §7.1–7.2).
   - A VGG-style 6–8 layer spiking network trained with KP three-factor local heads.
   - Compare against a properly trained (≥15–20 epoch) standard CNN of the same shape.
   - Add **standard augmentation** (random crop and flip) to all arms; its absence is a major reason we are far from the ~92% literature.
   - Add a ReLU-style local variant to separate layer design from learning rule.
   - Report every arm through both the shared readout and its own head.
   - Target: approach Nøkland & Eidnes' ~92% backprop-free CIFAR-10 in a spiking, local network.
2. **Self-supervised and hybrid arms on the same architecture.**
   - Use a temporal-contrastive / latent-predictive local objective (CLAPP, LPL) across jittered or saccade views presented as a short spike sequence. It needs a negative or variance term against collapse.
   - Hybrid = self-supervised plus label error when available.
   - Evaluate with label-efficiency curves at 1% / 10% / 100% labels.
3. **SHD at published strength.** Two-layer ALIF with learned delays, 100+ epochs.
   - First reproduce about 90% with BPTT, then test e-prop with KP feedback.
   - Also test factorised-trace LIF e-prop for the memory advantage.
4. **Optional:** exp 027 Forward–Forward SNN reproduction, and exp 029 continual learning (Split-CIFAR) once a strong local learner exists.

---

## 9. Operational lessons
- **Shared machine** (Apple Silicon, 10 CPU, 24 GB, MPS):
  - three agents training on MPS at once pushed it into full swap; epochs went from about 1 min to 16–62 min;
  - **run at most two training agents at once**, set `torch.set_num_threads(3)`, run jobs sequentially, and checkpoint.
- **Thermal sleep.** The laptop entered "Dark Wake Thermal Emergency" sleep and starved background jobs; check with `pmset -g log`. Use `caffeinate -i -w <pid>` for long jobs, and keep power connected.
- **Usage limits.** A 5-hour usage limit paused all agents twice. Workflow agents retried automatically after reset; standalone background agents had to be resumed manually.
- **Agent reports can be stale.** Always check result files directly.
- **Readout matters.** Always state which readout a number uses (the shared softmax-delta readout vs the network's own head). It changed the CIFAR gap from 7–9 pt to about 3 pt.
- **Controls to keep in every local-learning claim:**
  - sampled-patch and random-filter dictionaries;
  - shuffled labels;
  - random feedback (DFA);
  - analog vs IF input;
  - a matched-width backprop reference trained long enough.

---

## 10. Key literature (verify exact numbers against the papers before publishing)
- Nøkland & Eidnes 2019, *Training Neural Networks with Local Error Signals*: https://arxiv.org/abs/1901.06656 (predsim-bpf 7.8% CIFAR-10 error).
- Akrout et al. 2019, *Deep learning without weight transport* (Kolen–Pollack / weight mirror).
- Kaiser et al. 2020, DECOLLE (local readouts per spiking layer).
- Journé et al. ICLR 2023, SoftHebb (about 80% CIFAR-10, label-free).
- Coates & Ng 2011 (k-means / sampled patch features plus pooling).
- Halvagal & Zenke 2023, Latent Predictive Learning; Illing et al. 2021, CLAPP.
- Hammouamri et al. 2024, learnable delays on SHD (about 95%); Cramer et al. 2020, the SHD dataset.
- Local Tandem Learning, arXiv 2210.04532 (93% CIFAR-10 SNN with an ANN teacher; not backprop-free).
- DECOLLE CIFAR-10 ResNet-18 61.96%, reported in arXiv 2510.04098.
- Also in the repo: `docs/literature/local_learning_review_2026.md`, `docs/research_scaling_assessment_2026.md`.

## Update: step 1 and step 2a completed

- **Step 1 (controls and ceilings)** — `docs/experiments/team_cifar_local_ladder.md` (Controls section),
  `docs/experiments/team_cifar_backprop_ceilings.md` (with the step-1 review). KP > DFA on 12/12 paired
  cells (+1.2 to +2.9); shuffled labels ~40 %. R1' (same architecture, backprop) is not a credible
  ceiling (underfits). The shared softmax-delta readout underfits by 8-13 pt, so a convergent
  logistic probe is now the primary readout. Seeds 1-2 of the ceiling queue were still running when this was written.
- **Step 2a (standard layer)** — `docs/experiments/team_cifar_standard_layer_local.md`. Local KP on a
  conv + running-stat norm + IF/ReLU + max-pool layer, logistic probe, CIFAR-10 test, D4:
  kp_std 71.74 ± 0.18 (n=3), dfa_std 66.67, sampled 60.68, old cosine KP 72.58, R2-long backprop
  CNN 82.71. G1 FAIL, G2 PASS (+~5 pt over DFA), G3 FAIL (gap ~9 pt at D2, ~11 pt at D4, growing
  with depth). Reviewer: ACCEPT. The layer is not the bottleneck; the greedy 5-epoch local
  training regime is. Spiking (IF) costs nothing against analog.
- **Next (step 2b):** joint epoch-matched local training on the standard layer
  (kp_std_joint 20 ep vs kp_std_greedy 20 ep/layer vs dfa_std_joint), then local affine, head
  capacity, augmentation; VGG-8 NO-GO until the D4 gap is <= 6 pt and stops growing with depth.

## Update: step 2b completed

- **Step 2b (training regime)**: `docs/experiments/team_cifar_joint_local.md`. Logistic probe, CIFAR-10 test, D4, n = 3:
  - greedy local KP with 20 epochs per layer: 75.65 ± 0.39, a gap of 7.1 pt to R2-long;
  - joint (all layers at once) local KP with 20 epochs: 73.82 ± 0.37, a gap of 8.9 pt.
  - At D2 the gaps are 6.0 (greedy-20) and 6.6 (joint), so the gap still grows with depth.
  - Joint is ~1.8 pt worse than greedy at matched per-layer updates, because its upper-layer local heads underfit.
  - DFA joint (untuned) collapses to 64.4.
  - Reviewer: ACCEPT with corrections (applied). The longer training budget explains ~4 pt of the ~11 pt gap. VGG-8 scaling stays on hold.
- **Backprop ceilings** are now n = 3 at D1-D4 (`team_cifar_backprop_ceilings.md`). R2-long reaches 82.74 ± 0.15 at D4 with its own head.
- **Next (step 2c)**:
  - re-probe the step-2a baselines on the wide lambda grid;
  - fix joint-training underfitting in the upper layers (staggered start, re-initialisation, per-layer eta);
  - a richer local head;
  - an eta-screened DFA control.

## Update: step 2c completed

- **Step 2c (fixing joint training)**: `docs/experiments/team_cifar_joint_fix.md`.
  - None of the joint fixes (lower layer-1 eta, staggered start, upper-layer re-initialisation) moved validation by more than 0.5 pt.
  - A 2-layer local head fits better locally but probes worse.
  - Tuned DFA reaches 64.9 at D4 (KP joint beats it by ~9 pt on all seeds).
  - Best local recipe: greedy-20, 75.65 ± 0.39 at D4, a gap of 7.1 pt to R2-long that still grows from D2 to D4. The online-compatible joint recipe: 73.82.
  - Reviewer: ACCEPT with corrections (applied). VGG-8 and augmentation stay NO-GO.
- **Suggested step 2d**:
  - feed the upper layers from a slowly updated (EMA) copy of the lower layers, to test the moving-input hypothesis;
  - a joint control matched in data passes (80 epochs), to separate jointness from data seen;
  - a different local objective at fixed head capacity (fixed random-projection head, or a similarity/predictive loss);
  - add R2-long probe seeds 1-2.

## Update: step 2d completed

- **Step 2d**: `docs/experiments/team_cifar_step2d.md`, with the protocol in `team_cifar_step2d_protocol.md`.
- **Moving input.** Feeding each upper layer from an EMA copy (tau 0.99) of the lower layers lifts joint local training to 74.72 ± 0.28 at D4.
  - That is +0.9 pt over plain joint on every seed, but still ~0.9 pt below greedy-20 (75.65).
  - The gap to R2-long is 8.0 at D4 against 6.1 at D2, so it still grows with depth.
- **Local objectives.** Both alternatives lost to the plain prediction objective:
  - a fixed random head falls below the no-learning floor;
  - a predsim-style similarity loss reaches 70.8 against 76.2 on validation. It is untuned (single beta), and no implementation error was found.
- **Gates.** All four fail. Reviewer: ACCEPT with corrections (applied).
- **Recommended next.** Close out the supervised-local track with a data-pass-matched joint control (80 epochs, with and without EMA). Optionally run a predsim beta check. Then move to the self-supervised local track, using greedy-20 and EMA-joint as references.

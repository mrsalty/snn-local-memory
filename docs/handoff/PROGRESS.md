# Progress tracker and agent handover

Living document. Any agent that picks up this project should read it first and then update
it when finishing a step: change the **Status** lines, move items from "In flight" to
"Done", and add new results to the table. Keep it short. Detailed history is in
`docs/handoff/2026-12-03_team_run/HANDOFF.md`, and each experiment has its own doc in
`docs/experiments/`.

## 1. Objective (set by the user)

**Build the most brain-like learner that works with few labels.** In practice:

1. A brain-like architecture proof of concept that can compete with standard deep-learning
   models.
2. Local learning as an alternative to backprop, kept as close as possible to how the brain
   learns locally.

Vision (CIFAR-10) comes first. NLP is deferred until the user asks for it. Backprop
networks are only reference ceilings and are never the method under test.

The plan for the brain-like work is `docs/plans/brainlike_vision_poc.md`. It covers the
architecture, the learning rules, the protocol and the gates; section 11 lists the
critique fixes.

## 2. Working rules

- **Commits:** commit and push to `main` at each reviewed milestone without asking. Keep
  commits simple and fit for a public repo. Never put dates or clock times in docs or
  commit messages.
- **No AI attribution:** never add Claude as co-author, and no `Co-Authored-By` lines.
- **Privacy:** no personal paths, names or emails in committed files. Use repo-relative
  paths.
- **Shared repo:** other agents work in the same repo. Do work in a git worktree under
  `.claude/worktrees/` (gitignored), merge into `main` only reviewed results, and add only
  your own files.
- **Machine:** the local Mac only (Apple M5, MPS, 24 GB), no Colab. It must be plugged in
  with the lid open. Running GPU jobs in parallel gives no speedup. Long runs use
  `nohup` plus `caffeinate` with resumable queues and per-epoch checkpoints.
- **Experiment protocol:**
  1. Write the protocol file first; its sha256 is the first line of the progress log.
  2. Select on seed-0 validation and freeze the choice to `frozen*.txt`.
  3. Test at n = 3 seeds.
  4. An adversarial reviewer agent checks the write-up before merge.
- **Readout:** the primary readout is the logistic probe (`src/snn/linear_probe.py`).

## 3. Results so far

All numbers are CIFAR-10 test accuracy from the logistic probe on a 4-layer network (D4).
"Std" is the standard layer: conv, then running-stat norm, then IF spiking (T = 4), then
max-pool.

| Arm | D4 test | n | Doc |
|---|---|---|---|
| Backprop CNN, R2-long (ceiling) | 82.71 | 3 | `team_cifar_backprop_ceilings.md` |
| Joint, EMA lower-layer copy, 80 epochs | 75.96 | seed 0 only; seeds 1–2 running | `team_cifar_closeout.md` (worktree) |
| Greedy-20 KP + predsim, beta 0.5 | 75.95 | seed 0 only (seeds 1–2 cut) | same |
| **Greedy-20 KP (best established)** | **75.65 ± 0.39** | 3 | `team_cifar_joint_local.md` |
| Joint-20, EMA copy | 74.72 ± 0.28 | 3 | `team_cifar_step2d.md` |
| Joint, plain, 80 epochs | 74.72 | seed 0 only (expansion rule: stop) | `team_cifar_closeout.md` (worktree) |
| Joint-20, plain | 73.82 ± 0.37 | 3 | `team_cifar_joint_local.md` |
| Tuned DFA, joint | 64.92 | | `team_cifar_joint_fix.md` |
| Sampled-patch floor (no learning) | 60.68 | | `team_cifar_standard_layer_local.md` |

**What we know:**
- Layer-local three-factor Kolen–Pollack learning gets within about 7 points of backprop.
- The gap to backprop grows with depth in every arm.
- Plain joint training falls short of greedy training even when it gets the same number of
  data passes. The slowly updated (EMA) copy of the lower layers closes that shortfall at
  seed 0.

**Literature (label-free local learners on CIFAR-10):**
- The best label-free local learners (SoftHebb, CLAPP++, SCFF) reach about 80–81%, using
  wide networks and data augmentation.
- No spiking, local, few-label CIFAR result exists.
- Few-label backprop with augmentation is strong: about 80% at 4000 labels.
- So the 1%-label setting is where a brain-like learner can most plausibly win.

## 4. In flight

### A. Supervised-local close-out — Status: running, about 4 h left

- **Worktree:** `.claude/worktrees/wf_5f08b923-ff0-1`. Its code, doc and results are not
  committed yet.
- **Running:** `t_j80_ema0.99_s1` and `t_j80_ema0.99_s2`, the EMA joint 80-epoch expansion
  seeds, at about 200 s per epoch. They are driven by `scripts/run_closeout_finish.sh`.
- **Progress log:** `outputs/closeout/progress.log` inside that worktree. The work is done
  when the log contains `ALL_DONE`.
- **If a run died:** relaunch from the worktree root with
  `nohup scripts/run_closeout_finish.sh > outputs/closeout/queue_C.out 2>&1 &` and then
  `caffeinate -i -w $! &`. Finished runs are skipped and unfinished ones resume from their
  epoch checkpoint.
- **Then:**
  1. Fill the pending cells in `docs/experiments/team_cifar_closeout.md`, using
     `scripts/summarise_closeout.py`.
  2. Run an adversarial reviewer pass and apply its corrections.
  3. Copy results to `docs/experiments/results/team_cifar_closeout/` and sanitise paths.
  4. Merge into `main` and run `pytest` (220 tests passed last time).
  5. Add a short "Update: close-out completed" section to the team-run HANDOFF.md.
  6. Commit and push.

### B. Brain-like stage 0 — Status: code written, waiting for the GPU

- **Worktree:** `.claude/worktrees/wf_48b3f5d0-313-1`, not committed. It contains:
  - `src/snn/brainlike.py`: areas, lateral inhibition, glimpses, the CLAPP-style rule;
  - `src/snn/label_budget.py`: the nested 1/10/100% label subsets;
  - `src/snn/bp_budget.py`: the few-label backprop bar;
  - `tests/test_brainlike.py`;
  - the stage-0 scripts;
  - `docs/experiments/brainlike_stage0_protocol.md` and `brainlike_stage0.md`.
- **Start:** only after track A logs `ALL_DONE`. Launch from the worktree root with
  `nohup scripts/run_brainlike_stage0_queue.sh > outputs/brainlike_stage0/queue.out 2>&1 &`
  and then `caffeinate -i -w $! &`.
- **What it runs (seed 0):**
  1. Few-label backprop CNN with augmentation at 1% and 10% labels.
  2. No-learning floors (sampled patches, random) at 1/10/100% labels.
  3. The V1-only CLAPP pilot.
- **Go/no-go:** V1 probe validation must be at least 1.5 points above the V1 sampled floor
  and still rising after 3 epochs.
  - If not, make one retry at eta 0.01 with grayscale and blur.
  - If that also fails, stop and rethink, following plan section 9.
- **Then:**
  1. Reviewer, merge, commit and push.
  2. **Propose the full P1 screen to the user and wait for approval** before running it.

## 5. Next decisions for the user

- After stage 0: whether to approve the P1 screen. That is roughly 10 runs and the first
  real test of the brain-like architecture.
- Whether the NLP track starts, and when.

## 6. Where things live

| What | Path |
|---|---|
| Brain-like plan | `docs/plans/brainlike_vision_poc.md` |
| Full history and findings | `docs/handoff/2026-12-03_team_run/HANDOFF.md` |
| Experiment write-ups | `docs/experiments/team_cifar_*.md` |
| Raw results | `docs/experiments/results/team_cifar_*/` |
| Local rules | `src/snn/local_std.py`, `local_joint.py`, `local_joint_fix.py`, `local_step2d.py` |
| Frozen-input cache (2–25× faster greedy training) | `LayerInputCache` in `src/snn/local_std.py` |
| Backprop ceilings | `src/snn/cifar_ceiling.py` |

export const meta = {
  name: 'snn-cifar-depth-ladder',
  description: 'CIFAR-10 depth ladder: backprop vs no-learning vs label-free local vs layer-local Kolen-Pollack three-factor (deterministic IF spikes), plus SHD temporal track, then adversarial review',
  phases: [
    { title: 'Experiment', detail: 'reference ladder, local-learning ladder, SHD track (isolated worktrees)' },
    { title: 'Review', detail: 'audit + depth-gap synthesis' },
  ],
}

const REPO = '.'
const SRC = `${REPO}/.claude/worktrees/wf_42a2b2de-ce3-1`
const SCR = 'docs/handoff/2026-12-03_team_run/probes/'
const SPEC = `
PROJECT ${REPO}: can local-learning spiking networks match backprop? Prior findings (MNIST/Fashion, see ${SRC}/docs/experiments/team_conv2_stack.md and the theory probe ${SCR}/theory_d28c/tprobe.py, chief probe ${SCR}/chief/):
- Deterministic integrate-and-fire (sigma-delta) input coding (v+=p; spike if v>=1; v-=1; v0=0.5) at T=4 is lossless vs analog; Bernoulli coding costs ~1 pt. Use IF coding, not Bernoulli.
- Label-free local rules (winner-only instar, SoftHebb-style, DFA, scalar third factor) add ~0 over SAMPLED DATA PATCHES; exact one-layer gradient adds +1.2 on Fashion. Hypothesis: the missing ingredient is a vector, aligned, label-derived signal per layer (three-factor rule with Kolen-Pollack learned feedback: B and the head's forward weights get the same local delta update + weight decay so they align without weight transport), and the gap to backprop grows with depth.
- Existing code to reuse: ${SRC}/src/snn/conv_competitive.py, conv2_stack.py (cosine top-k evidence nonlinearity, ON/OFF LCN, softmax-delta readout).

SHARED CIFAR-10 SPEC (both ladders MUST use it so results are comparable):
- Data: ${REPO}/data/cifar-10 (torchvision CIFAR10 format, cifar-10-batches-py). It is being downloaded right now: poll until ${REPO}/data/cifar-10/cifar-10-batches-py/test_batch exists (check every 60 s). If still absent after 30 min, download your own copy into your worktree. Never write into ${REPO}/data yourself.
- Split: train 50k -> last 500 images per class (5k) = validation, remaining 45k = train. Official 10k test used ONLY for frozen confirms. No data augmentation in any arm (state it). Seeds 0-2 for confirms.
- Input: per-image ZCA-whitened or LCN, then ON/OFF split -> 6 channels (predeclare which; same for all arms).
- Architecture family, depth D in {1,2,3,4}: L1 = 5x5 conv, width 256; L2..L4 = 3x3 conv, width 256; 2x2 pooling after each layer (32->16->8->4->2). Local arms use the cosine top-k evidence nonlinearity with k=8 per location + per-location unit norm. Readout for every arm and depth: a linear classifier on the last layer pooled to a 4x4 grid (or less if smaller) CONCATENATED with each earlier layer pooled to 4x4, trained with the repo's softmax-delta rule (record lr/epochs). Same readout code for all arms.
- Spiking: inter-layer messages and input coded by deterministic IF at T=4 in the frozen confirms; screening may use analog to save time, but the best config per arm must also be confirmed with IF and the IF-vs-analog difference reported.
- Report per depth: val (seed 0) and test (seeds 0-2 mean±sd), params, feature spikes/synaptic events per image (not energy claims), train time.
- Repo discipline: predeclare protocol + gates in your doc BEFORE running on data; select on validation only; freeze; then test. Negative results are recorded honestly.
- Isolation & sharing: you run in your own git worktree from HEAD; copy what you need from ${SRC} (read-only). Never write to ${REPO} or other worktrees. Python ${REPO}/.venv/bin/python (PYTHONPATH=<worktree>/src). Shared machine (10 CPU, 24 GB, MPS shared by 3 agents + other users): torch.set_num_threads(3); run jobs sequentially, in the background with nohup, logging to files; total budget ~3.5 h. No git commit/push. Name docs docs/experiments/team_<slug>.md (other agents own numbered docs), and copy result JSON to docs/experiments/results/team_<slug>_*.json.
`

const RESULT = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    worktree_path: { type: 'string' },
    files_changed: { type: 'array', items: { type: 'string' } },
    predeclared_protocol: { type: 'string' },
    commands_run: { type: 'array', items: { type: 'string' } },
    results_table: { type: 'string', description: 'Markdown: arm x depth, val seed0 and test mean±sd (IF and analog where applicable)' },
    deviations: { type: 'string' },
    honest_assessment: { type: 'string' },
    next_steps: { type: 'string' },
  },
  required: ['title', 'worktree_path', 'files_changed', 'predeclared_protocol', 'commands_run', 'results_table', 'deviations', 'honest_assessment'],
}

phase('Experiment')
const [refs, local, shd] = await parallel([
  () => agent(`You are the REFERENCE-LADDER ENGINEER on a 3-agent team (a local-learning engineer builds the local ladder on the same spec in parallel; an SHD engineer works on a temporal task).
${SPEC}
Build and run, for D in {1,2,3,4}:
 (R1) END-TO-END BACKPROP with the SAME local architecture (cosine top-k k=8, unit-norm, same pooling and readout geometry; gradient through top-k, as cnn2_wta in ${REPO}/.claude/worktrees/wf_42a2b2de-ce3-2/src/snn/backprop_baselines.py) — this is the ceiling for local learning at each depth;
 (R2) a standard CNN (conv+BN+ReLU+maxpool, same widths, linear head), AdamW + cosine, tuned lightly on val (lr x wd) — the 'traditional NN' reference;
 (R3) NO-LEARNING floors: sampled data patches (each layer's dictionary = random patches of the previous layer's frozen code) and random unit-norm filters;
 (R4) LABEL-FREE LOCAL: winner-only instar (repo rule) per layer, greedily layer by layer.
All with the shared readout. Write src/snn/cifar.py (loader + split + preprocessing) and make it importable/copyable for teammates; put its path in your report early in your doc.
Doc: docs/experiments/team_cifar_reference_ladder.md.`, { label: 'reference-ladder', phase: 'Experiment', schema: RESULT, isolation: 'worktree' }),

  () => agent(`You are the LOCAL-LEARNING ENGINEER on a 3-agent team (a reference engineer builds backprop / no-learning / label-free ladders on the same spec in parallel; you must match the shared spec exactly so your numbers are comparable).
${SPEC}
Build and run, for D in {1,2,3,4}, LAYER-LOCAL SUPERVISED LEARNING without backprop between layers:
 (L1) KP THREE-FACTOR: each layer l has a small local linear head h_l (on its own output pooled to 4x4) trained by the softmax-delta rule; error e_l = softmax(h_l) - onehot. Layer weights update dW = eta * pre_trace(patch) x winner_gate (top-k membership / local derivative of the cosine-top-k evidence) x (B_l e_l)_spatial, where B_l is a feedback matrix learned by Kolen-Pollack (same delta update as the head's forward weights, transposed, + weight decay, so B aligns without weight transport). Per-filter renormalisation. Layers trained greedily bottom-up (or simultaneously — predeclare).
 (L2) controls: DFA (fixed random B), shuffled-label KP, and the sampled-patch initialisation it starts from (no learning).
 (L3) a one-layer exact-gradient ceiling for the local head objective at D=1 (autograd allowed only for this ceiling arm) so you can report the fraction of headroom KP recovers.
First validate the rule on Fashion-MNIST (copy ${SRC}/src/snn/mnist.py; data at ${REPO}/data/fashion-mnist) in <=15 min as a wiring check: KP at D=1 should beat sampled patches; report it. Then CIFAR-10.
Predeclared gates: at D=1 KP recovers >=50% of (exact - sampled) headroom; and the KP ladder's gap to the reference ladder's R1 at D=4 is <= 2x its gap at D=1 (i.e. the gap does not blow up with depth). Report the gap-vs-depth table.
If the reference engineer's src/snn/cifar.py is not available yet, write your own following the spec exactly and note it.
Doc: docs/experiments/team_cifar_local_ladder.md.`, { label: 'local-ladder', phase: 'Experiment', schema: RESULT, isolation: 'worktree' }),

  () => agent(`You are the TEMPORAL-TRACK ENGINEER (SHD) on a 3-agent team; the others work on CIFAR-10. Your question: on a task where timing carries information, can an online, local-learning SNN match a conventional recurrent network?
Context: ${REPO} is a local-learning SNN research repo; see ${REPO}/docs/research_scaling_assessment_2026.md and docs/experiments/029_continual_or_temporal_advantage.md. Isolation: own worktree; never write to ${REPO} or other worktrees; no git commit; Python ${REPO}/.venv/bin/python (install extra packages like tonic only into a venv inside your worktree, or download SHD's .h5 files directly from https://zenkelab.org/datasets/ into your worktree). Shared machine: torch.set_num_threads(3), sequential background jobs, budget ~3.5 h.
Do:
1. Get the Spiking Heidelberg Digits (SHD) dataset (train/test h5). Split train into train/val (speaker-disjoint if feasible; else random 10%). Bin into ~100 time steps x 700 channels (predeclare).
2. Arms (matched parameter counts where possible): (a) GRU (BPTT, Adam); (b) recurrent adaptive-LIF SNN trained by surrogate-gradient BPTT; (c) the same ALIF SNN trained ONLINE with e-prop (eligibility traces x learning signal) using Kolen-Pollack learned feedback; (d) e-prop with fixed random feedback (control); (e) a linear readout on a fixed random recurrent SNN (reservoir floor).
3. Select on val, then official SHD test, seeds 0-2. Report accuracy, synaptic events per sample, and training memory (BPTT vs e-prop).
Predeclared pass: e-prop-KP within 3 points of the GRU at substantially lower training memory; kill: e-prop >8 points below the BPTT SNN and below the GRU.
Doc: docs/experiments/team_shd_temporal.md, results JSON in docs/experiments/results/team_shd_*.json.`, { label: 'shd-temporal', phase: 'Experiment', schema: RESULT, isolation: 'worktree' }),
])

const done = [refs, local, shd].filter(Boolean)
log(`Experiments done: ${done.map(r => r.title).join(' | ')}`)
if (!done.length) return { refs, local, shd, review: null }

phase('Review')
const review = await agent(`You are the ADVERSARIAL REVIEWER and CHIEF SCIENTIST. Reports:
${JSON.stringify(done, null, 2)}
${SPEC}
For each worktree: read code/doc, re-run tests, reproduce at least one frozen test seed per ladder (or a cheaper deterministic check if >30 min), verify freeze-before-test provenance, check that BOTH CIFAR ladders really used the identical split, preprocessing, architecture, readout and spike coding (any mismatch invalidates the depth-gap comparison — quantify it). Hunt for hidden autograd in local arms, label leakage, non-local operations presented as local, selection on test.
Then produce the key deliverable: a single DEPTH-GAP TABLE (rows D=1..4; columns: no-learning floor, label-free local, KP three-factor, DFA, backprop same-arch, standard CNN; test mean±sd; IF spikes) and answer: does the local-vs-backprop gap stay flat or grow with depth? Is that a fundamental limit of local learning or of this rule? What did SHD show about where SNNs can win? Give the single most informative next step.`, {
  label: 'chief-reviewer', phase: 'Review',
  schema: {
    type: 'object',
    properties: {
      per_report: { type: 'array', items: { type: 'object', properties: {
        title: { type: 'string' }, verdict: { type: 'string', enum: ['promising', 'inconclusive', 'not_promising', 'invalid'] },
        reproduced: { type: 'string' }, issues: { type: 'array', items: { type: 'string' } } },
        required: ['title', 'verdict', 'reproduced', 'issues'] } },
      depth_gap_table: { type: 'string' },
      shd_summary: { type: 'string' },
      verdict: { type: 'string' },
      next_step: { type: 'string' },
    },
    required: ['per_report', 'depth_gap_table', 'shd_summary', 'verdict', 'next_step'],
  },
})

return { refs, local, shd, review }

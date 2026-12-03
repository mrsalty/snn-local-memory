export const meta = {
  name: 'snn-conv2-stack',
  description: 'Two-layer local conv-competitive stack vs sampled/random/analog controls and tuned backprop CNNs, then adversarial review',
  phases: [
    { title: 'Experiment', detail: 'layer-2 experimenter + tuned-baseline engineer, isolated worktrees' },
    { title: 'Review', detail: 'adversarial reproduction and audit' },
  ],
}

const REPO = '.'
const SRC = `${REPO}/.claude/worktrees/wf_4ec2748d-c79-3`
const CONTEXT = `
PROJECT ${REPO}: local-learning spiking networks. Previous team result (doc ${SRC}/docs/experiments/032_conv_spike_patch_features.md; code ${SRC}/src/snn/conv_competitive.py, ${SRC}/scripts/run_conv_competitive_classifier.py, ${SRC}/tests/test_conv_competitive.py, outputs in ${SRC}/outputs/032b_screen.json and 032_*_confirm.json):
- Layer 1: ON/OFF LCN Bernoulli spike-trace input (T=8), K=128 shared 5x5 competitive patch prototypes learned by winner-only instar, top-4 per location, 4x4 sum-pool -> 2048 features, softmax-delta readout.
- Test (seeds 0-2): 98.65 MNIST / 89.57 Fashion. Controls: sampled-patch dictionary 98.66/89.66 (learning adds nothing), random filters 97.91/88.01. Reviewer: analog (no-spike) input gives 99.05 vs 98.67 with spikes on MNIST val seed 0.
- Backprop refs in that protocol (untuned): MLP-512 98.18/88.85; width-matched avg-pool CNN 98.26/88.94; small CNN 99.13/91.81.
Repo discipline: predeclare; select only on the fixed validation split (the split code is in src/snn/mnist.py / the runner); freeze; test seeds 0-2 on MNIST; transfer the frozen config UNCHANGED to Fashion-MNIST; record negative results honestly; spike/event counts are not energy claims.
Hardware is shared with OTHER agents: Apple Silicon 10 CPUs, 24 GB, MPS available. torch.set_num_threads(3). Keep your compute to ~2.5 hours; screen small before long runs; background long jobs and wait.
Python: ${REPO}/.venv/bin/python with PYTHONPATH=<your worktree>/src. Data read-only at ${REPO}/data/{mnist,fashion-mnist}.
ISOLATION: you run in your own fresh git worktree from HEAD. Never write to ${REPO} or to ${SRC} (read/copy only). No git commit/push. No pip installs into ${REPO}/.venv.
Doc numbering: other agents already use 030-034, so name your doc docs/experiments/team_<slug>.md (unnumbered). Copy raw result JSON into docs/experiments/results/team_<slug>_*.json (outputs/ is gitignored).
`

const RESULT = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    worktree_path: { type: 'string' },
    files_changed: { type: 'array', items: { type: 'string' } },
    predeclared_protocol: { type: 'string' },
    commands_run: { type: 'array', items: { type: 'string' } },
    validation_results: { type: 'string' },
    test_results: { type: 'string' },
    gate_met: { type: 'boolean' },
    honest_assessment: { type: 'string' },
    next_steps: { type: 'string' },
  },
  required: ['title', 'worktree_path', 'files_changed', 'predeclared_protocol', 'commands_run', 'validation_results', 'test_results', 'gate_met', 'honest_assessment', 'next_steps'],
}

phase('Experiment')
const [stack, baselines] = await parallel([
  () => agent(`You are the LAYER-2 EXPERIMENTER. A teammate is concurrently producing tuned backprop CNN baselines in another worktree; an adversarial reviewer will audit you afterwards.
${CONTEXT}
QUESTION: Can a second locally learned conv-competitive layer make local plasticity matter (beat sampled patches), and push the stack toward 99.0 MNIST / 90.5 Fashion?

DO:
1. Copy the 032 code/tests from ${SRC} into your worktree. Write the protocol + gate into your doc BEFORE running anything on data (commit-free; just write the file first).
2. Build layer 2: freeze layer 1 (the 032 frozen config, learned dictionary). Layer-2 input = layer-1 sparse code maps (K=128 channels) before the final pooling, optionally after a small local pool (e.g. 2x2) — choose and predeclare. Layer 2 learns K2 prototypes over 3x3xK patches with the SAME winner-only instar rule + per-prototype renormalisation, top-k2 per location, then sum-pool; readout = the same softmax-delta readout on [layer-2 pooled features] and also on [layer-1 + layer-2 concatenated] (predeclare which is primary).
3. Controls with identical readout, all predeclared: (a) layer-2 dictionary = sampled layer-2 patches; (b) random unit-norm layer-2 filters; (c) layer 1 only (032 model); (d) the full stack with analog ON/OFF input (no Bernoulli spikes); (e) shuffled-label readout.
4. Small validation screen only (e.g. K2 in {128,256}, k2 in {4,8}, pooling 2 options; <= 8 cells), freeze on validation, then test seeds 0-2 MNIST and unchanged Fashion.
5. PREDECLARED GATE (promising): learned layer 2 beats sampled layer-2 patches by >= 0.3 points on BOTH datasets (mean of 3 seeds), AND stack reaches >= 99.0 MNIST / >= 90.5 Fashion. Report a separate verdict on the spike-vs-analog gap.
6. Diagnostics: layer-2 usage histogram / never-won prototypes, active units per location, spike & event counts, per-seed numbers.
7. Add pytest(s) for the layer-2 mechanism; run the test suite you touched. Write docs/experiments/team_conv2_stack.md in the repo's style with an honest conclusion.
One principled iteration is allowed if justified by validation diagnostics (e.g. collapsed layer-2 usage), never by test numbers; disclose it.
Previous-session procedure worth reusing: if validation misses, diagnose readout vs features on cached features (iterative readout vs closed-form least squares) before changing the encoder.`, { label: 'layer2-experimenter', phase: 'Experiment', schema: RESULT, isolation: 'worktree' }),

  () => agent(`You are the BASELINE ENGINEER. The reviewer flagged that previous backprop baselines were weak/untuned. Produce fair, lightly tuned "traditional NN" references in the SAME data protocol (same fixed train/val split, select on validation only, test seeds 0-2, MNIST and Fashion-MNIST).
${CONTEXT}
Copy src/snn/mnist.py (and anything needed for the splits/ON-OFF LCN preprocessing) from ${SRC}. Train with Adam or SGD+momentum, cosine/step LR schedule, light weight decay, up to ~15-20 epochs, small validation sweep over lr (and weight decay) only; NO data augmentation (the local model uses none). Models:
 (1) MLP-512 tuned;
 (2) 1-conv-layer CNN: 128 5x5 filters on the same ON/OFF LCN input, ReLU, max-pool, linear head (tuned);
 (3) 2-conv-layer CNN with widths matching the stack (conv 128 5x5 -> pool -> conv 128-256 3x3 -> pool -> linear), tuned;
 (4) the same 2-layer architecture but with the local model's nonlinearity (per-location unit-norm + top-k WTA, k=4 / k2) trained end-to-end by backprop with a straight-through or soft-top-k gradient — this is the "same architecture, backprop features" upper bound for the local stack. If it is too unstable, report that honestly.
Report per-seed test numbers, mean±sd, params, epochs, chosen hyperparameters. Write docs/experiments/team_conv2_baselines.md and JSON results under docs/experiments/results/team_conv2_baselines_*.json.`, { label: 'baseline-engineer', phase: 'Experiment', schema: RESULT, isolation: 'worktree' }),
])

const done = [stack, baselines].filter(Boolean)
log(`Experiment phase done: ${done.map(r => `${r.title} (gate=${r.gate_met})`).join(' | ')}`)
if (!done.length) return { stack, baselines, review: null }

phase('Review')
const review = await agent(`You are the ADVERSARIAL REVIEWER. Try to break the claims before they reach the user.
${CONTEXT}
Reports:
${JSON.stringify(done, null, 2)}
For each worktree (paths in the reports): read code, tests and doc; re-run tests; re-run at least one frozen test seed (or a cheaper deterministic check if > ~30 min) and confirm numbers match; check file timestamps/provenance that the configuration was frozen on validation before test runs. Write scratch only under <worktree>/outputs/review/.
Hunt for: test leakage, selection on test, labels reaching the encoder, hidden autograd in the local stack, unfair or mismatched baselines (does baseline (4) really share the architecture?), seed cherry-picking, an unequal readout between learned and control dictionaries, overclaims about "SNN" or "local".
Produce a verdict per report (promising / inconclusive / not_promising / invalid), then an overall bottom line: does local plasticity now add value over sampled patches? How far is the local stack from (a) the same-architecture backprop upper bound and (b) the tuned 2-layer CNN? What single experiment next?`, {
  label: 'adversarial-reviewer', phase: 'Review',
  schema: {
    type: 'object',
    properties: {
      per_report: { type: 'array', items: { type: 'object', properties: {
        title: { type: 'string' }, verdict: { type: 'string', enum: ['promising', 'inconclusive', 'not_promising', 'invalid'] },
        reproduced: { type: 'string' }, issues: { type: 'array', items: { type: 'string' } } },
        required: ['title', 'verdict', 'reproduced', 'issues'] } },
      comparison_table: { type: 'string', description: 'Markdown table: local stack + all controls + all baselines, MNIST/Fashion mean±sd' },
      overall: { type: 'string' },
    },
    required: ['per_report', 'comparison_table', 'overall'],
  },
})

return { stack, baselines, review }

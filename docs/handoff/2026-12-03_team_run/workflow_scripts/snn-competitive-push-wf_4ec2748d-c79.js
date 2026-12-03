export const meta = {
  name: 'snn-competitive-push',
  description: 'SOTA survey -> two isolated SNN experiments -> adversarial review, for snn-local-memory',
  phases: [
    { title: 'Survey', detail: 'SNN SOTA + gap analysis + ranked experiment proposals' },
    { title: 'Experiment', detail: 'two experimenters in isolated worktrees' },
    { title: 'Review', detail: 'adversarial check of both results' },
  ],
}

const REPO = '.'
const CONTEXT = `
PROJECT: ${REPO} — "Local memory in spiking networks": can useful representations emerge in SNNs via local plasticity, without backprop?
State as of last session (2026-09-27):
- Exp 024 (docs/experiments/024_local_classifier_review.md, src/snn/local_classifier.py, scripts/run_local_classifier.py): rate-model competitive features + local delta-rule label readout = 96.30% MNIST, 84.71% Fashion-MNIST (3 seeds). Fixed train/val/test splits live in that runner.
- Exp 025 (src/snn/spike_competitive.py? / scripts/run_spike_encoder_classifier.py, doc 025): competitive encoder learning from Bernoulli input spikes + decaying traces, still centralized top-k: 96.24% MNIST, 84.03% Fashion.
- Exp 026 (doc 026, scripts/run_event_competitive_classifier.py): replacing top-k by a shared inhibitory cell + spike-weighted Hebbian update FAILED at chance (0.100 val) — feature cells fire broadly, updates become non-discriminative.
- Exp 027 (doc 027): Forward-Forward SNN reproduction (github mngh-cs/SNN_FF @409eaef) started but never completed; no result exists.
- Exp 028 (local depth scaling) and 029 (continual Split-MNIST advantage) are protocols only.
- Plan: docs/research_scaling_assessment_2026.md, literature: docs/literature/local_learning_review_2026.md.
Reference points for "traditional NN": backprop MLP ~98%+ MNIST / ~89-90% Fashion; small CNN ~99.3% / ~92-93%.
Repo discipline: predeclared protocol, select on the fixed validation split only, freeze, then test with seeds 0-2 on MNIST and transfer unchanged to Fashion-MNIST; negative results are recorded honestly; spike/synaptic-event counts are reported but are NOT energy claims.
Hardware: Apple Silicon, 10 CPUs, 24 GB RAM, torch 2.14 with MPS available; Python env ${REPO}/.venv (snntorch, torchvision installed). Datasets at ${REPO}/data/mnist and ${REPO}/data/fashion-mnist.
`

const PROPOSALS = {
  type: 'object',
  properties: {
    sota_summary: { type: 'string', description: 'Concise markdown: SOTA SNN accuracy by training family (surrogate-gradient BPTT, ANN->SNN conversion, local/bio-plausible: STDP+WTA, e-prop, FF, BCPNN, three-factor, etc.) on MNIST/Fashion/CIFAR/temporal benchmarks, with citations/URLs and years. Where SNNs are competitive and where they are not.' },
    gap_analysis: { type: 'string', description: 'Why this repo is where it is, and what the literature says most plausibly closes the gap to backprop for a local-learning SNN.' },
    proposals: {
      type: 'array', minItems: 2, maxItems: 2,
      items: {
        type: 'object',
        properties: {
          title: { type: 'string' },
          hypothesis: { type: 'string' },
          rationale_with_citations: { type: 'string' },
          protocol: { type: 'string', description: 'Concrete steps runnable in this repo in <= ~3 hours compute on the stated hardware, with validation screen, freeze, seeds, metrics.' },
          success_gate: { type: 'string', description: 'Predeclared numeric gate that would count as promising.' },
          builds_on: { type: 'string', description: 'Repo files/experiments to reuse.' },
        },
        required: ['title', 'hypothesis', 'rationale_with_citations', 'protocol', 'success_gate', 'builds_on'],
      },
    },
  },
  required: ['sota_summary', 'gap_analysis', 'proposals'],
}

const RESULT = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    worktree_path: { type: 'string' },
    files_changed: { type: 'array', items: { type: 'string' } },
    what_was_built: { type: 'string' },
    commands_run: { type: 'array', items: { type: 'string' }, description: 'Exact reproduction commands' },
    validation_results: { type: 'string', description: 'Screen table on validation split' },
    test_results: { type: 'string', description: 'Frozen config, per-seed test accuracy MNIST and Fashion, mean/std; or why test was not run' },
    baselines_compared: { type: 'string', description: 'Numbers vs exp 024/025 and a matched-size backprop baseline if run' },
    spike_and_compute_stats: { type: 'string' },
    gate_met: { type: 'boolean' },
    honest_assessment: { type: 'string', description: 'Is this promising? caveats, what is NOT shown' },
    next_steps: { type: 'string' },
  },
  required: ['title', 'worktree_path', 'files_changed', 'what_was_built', 'commands_run', 'validation_results', 'test_results', 'baselines_compared', 'gate_met', 'honest_assessment', 'next_steps'],
}

const REVIEW = {
  type: 'object',
  properties: {
    per_experiment: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          title: { type: 'string' },
          verdict: { type: 'string', enum: ['promising', 'inconclusive', 'not_promising', 'invalid'] },
          reproduced: { type: 'string', description: 'What you re-ran and whether numbers matched' },
          issues: { type: 'array', items: { type: 'string' }, description: 'Leakage, test-set selection, unfair baselines, hidden backprop/non-locality, bugs, overclaims' },
          locality_audit: { type: 'string', description: 'Which parts are truly local/spike-driven vs algorithmic conveniences' },
        },
        required: ['title', 'verdict', 'reproduced', 'issues', 'locality_audit'],
      },
    },
    overall: { type: 'string', description: 'Most promising direction and recommended next experiment' },
  },
  required: ['per_experiment', 'overall'],
}

phase('Survey')
const survey = await agent(`You are the SOTA RESEARCHER on a small SNN research team.
${CONTEXT}
Task:
1. Read the repo's literature review, scaling assessment and docs 024-029 (read-only; do NOT modify anything in the repo).
2. Use web search (load WebSearch via ToolSearch; fetch papers via the web-fetch agent type if needed) to establish the CURRENT (2025-2026) SOTA for spiking neural networks: best accuracies by training family, especially local / backprop-free learning (STDP+WTA à la Diehl&Cook and successors, BCPNN, e-prop, Forward-Forward SNNs, three-factor rules, local losses / DECOLLE, predictive coding SNNs, Hebbian-WTA with adaptive thresholds), plus surrogate-gradient and conversion for reference. Note where SNNs already match ANNs and where they lag.
3. Diagnose the specific failure of exp 026 against known mechanisms (e.g. adaptive thresholds/homeostasis, lateral inhibition design, STDP with normalization, soft-WTA).
4. Propose exactly TWO complementary experiments, ranked, each feasible in <= ~3h on the stated hardware, building on this repo's harness and splits, that most plausibly move a spike-driven local-learning model toward backprop-competitive accuracy (MNIST and Fashion-MNIST). One should fix the spike-driven encoder line (024->025->026); the other should be the strongest literature-backed local method to push accuracy (e.g. a local-loss / FF-style multi-layer SNN, or a Diehl&Cook-style adaptive-threshold STDP network scaled up) — your call, justify it.
Be precise with numbers and cite sources with URLs.`, { label: 'sota-researcher', phase: 'Survey', schema: PROPOSALS })

if (!survey) return { error: 'survey failed' }
log(`Survey done. Proposals: ${survey.proposals.map(p => p.title).join(' | ')}`)

phase('Experiment')
const results = await parallel(survey.proposals.map((p, i) => () => agent(`You are EXPERIMENTER ${i + 1} on a small SNN research team. Teammate experimenter ${2 - i} is running in parallel on: "${survey.proposals[1 - i].title}". The SOTA researcher's findings and the reviewer who will audit you are part of the team.
${CONTEXT}
RESEARCHER'S GAP ANALYSIS:
${survey.gap_analysis}

YOUR ASSIGNED PROPOSAL:
Title: ${p.title}
Hypothesis: ${p.hypothesis}
Rationale: ${p.rationale_with_citations}
Protocol: ${p.protocol}
Success gate: ${p.success_gate}
Builds on: ${p.builds_on}

ISOLATION RULES (other agents are working on this same codebase concurrently):
- You are running inside your own fresh git worktree created from HEAD. Work ONLY there. NEVER write to ${REPO} itself (no edits, no outputs, no pip installs into ${REPO}/.venv).
- HEAD does not contain the uncommitted experiment-016..029 work. Copy (cp) whatever you need from ${REPO} (e.g. src/snn/local_classifier.py, src/snn/spike_competitive.py, src/snn/mnist.py, scripts/run_local_classifier.py, scripts/run_spike_encoder_classifier.py, relevant docs) into your worktree. Reading from ${REPO} is fine.
- Use the interpreter ${REPO}/.venv/bin/python with PYTHONPATH pointing at your worktree's src. Read datasets from ${REPO}/data (read-only). If you truly need a new package, create a separate venv inside your worktree.
- Share the machine: cap torch threads (torch.set_num_threads(4)); MPS is available if useful. Keep total compute to ~3 hours; prefer short screens before long runs. Run long jobs in the background and wait for them.
- Do NOT git commit or push. Leave changes uncommitted in the worktree.

WHAT TO DO:
1. Implement the proposal with small, tested code (add a pytest for the core mechanism) and a runner script with JSON output into your worktree's outputs/.
2. Follow repo discipline: screen on the fixed validation split, freeze the best config, then test seeds 0-2 on MNIST and transfer unchanged to Fashion-MNIST. If validation fails the gate, stop and record the negative result; one principled iteration on the mechanism is allowed if justified by diagnostics (e.g. firing rates, feature diversity), not by test accuracy.
3. If feasible, run a matched-size backprop baseline (same architecture width, same epochs) for a fair "traditional NN" comparison.
4. Write a doc in your worktree at docs/experiments/03X_<slug>.md (use 030 for experimenter 1, 031 for experimenter 2) in the repo's style: question, method, predeclared decision, results tables, honest conclusion.
5. Report the worktree absolute path (run pwd / git rev-parse --show-toplevel) and exact commands.`, { label: `experimenter-${i + 1}`, phase: 'Experiment', schema: RESULT, isolation: 'worktree' })))

const done = results.filter(Boolean)
log(`Experiments finished: ${done.map(r => `${r.title} (gate_met=${r.gate_met})`).join(' | ')}`)
if (!done.length) return { survey, results, review: null }

phase('Review')
const review = await agent(`You are the ADVERSARIAL REVIEWER on a small SNN research team. Your job is to try to break the experimenters' claims before they reach the user.
${CONTEXT}
Experiment reports (JSON):
${JSON.stringify(done, null, 2)}

For each experiment:
- Open its worktree (path in the report), read the code, tests and doc. Do NOT modify anything in ${REPO}; you may run things inside the experiment worktrees (write any scratch outputs under that worktree's outputs/review/).
- Re-run the tests and at least one frozen test-seed evaluation (or a cheaper deterministic check if a full run exceeds ~30 min) and check numbers match.
- Hunt for: test-set leakage or selection on test, label information reaching the encoder, hidden backprop/autograd in a claimed local rule, non-local operations (global top-k, batch-norm statistics, weight normalization across neurons) presented as local, unfair or missing baselines, wrong split usage, seed cherry-picking, overclaims about energy or "SNN".
- Give a verdict: promising / inconclusive / not_promising / invalid.
Then say which direction is most promising and the single next experiment you'd run.`, { label: 'adversarial-reviewer', phase: 'Review', schema: REVIEW })

return { survey, results: done, review }

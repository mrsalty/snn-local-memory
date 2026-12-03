export const meta = {
  name: 'snn-gap-first-principles',
  description: 'Three independent lenses (theory, neuroscience, ML) propose and probe out-of-the-box SNN approaches; a critic ranks them and explains whether/why SNNs can match ANNs',
  phases: [
    { title: 'Think', detail: 'three lenses, each with quick falsification probes' },
    { title: 'Synthesize', detail: 'adversarial ranking + decisive experiment programme' },
  ],
}

const REPO = '.'
const W1 = `${REPO}/.claude/worktrees/wf_42a2b2de-ce3-1`
const W2 = `${REPO}/.claude/worktrees/wf_42a2b2de-ce3-2`
const W032 = `${REPO}/.claude/worktrees/wf_4ec2748d-c79-3`
const W033 = `${REPO}/.claude/worktrees/wf_4ec2748d-c79-2`
const CONTEXT = `
PROJECT ${REPO}: can spiking networks with local (non-backprop) learning become competitive with conventional NNs?
EVIDENCE SO FAR (all test mean over seeds 0-2, MNIST / Fashion-MNIST; fixed train/val split; Fashion uses the MNIST-frozen config):
- Exp 024/025 fully-connected competitive prototypes + local readout: 96.30/84.71, 96.24/84.03. No-learning control already 94.6/83.3.
- Event-WTA v2 (inhibition-only spiking competition, instar STDP; ${W033}/docs/experiments/033_*.md): 93.44/73.54, WORSE than its no-learning control on Fashion; ~1.5 spikes per winner loses graded evidence.
- Conv layer 1 (${W032}/docs/experiments/032_conv_spike_patch_features.md): ON/OFF LCN Bernoulli spike input T=8, 128 shared 5x5 prototypes, top-4 per location, 4x4 pool, softmax-delta readout: 98.65/89.57. Sampled-data-patch dictionary (no learning) 98.66/89.66; random filters 97.91/88.01.
- Conv 2-layer stack (${W1}/docs/experiments/team_conv2_stack.md): learned 98.95/89.94; sampled L2 98.85/89.93; analog (no spikes) stack 99.15/90.64; analog L1 alone 98.96/90.54. Local learning adds ~0 over sampled patches at both layers, spike or analog. T=8 Bernoulli costs ~0.2 MNIST / 0.7-0.9 Fashion.
- Tuned backprop refs (${W2}/docs/experiments/team_conv2_baselines.md, 8 epochs): MLP-512 98.37/88.94; 1-conv CNN 27k params 99.16/92.03; same cosine-top-k ops trained by backprop (7x7 readout) 99.23/92.01; 2-conv CNN 99.28/92.83.
- So: residual gap is mainly Fashion (~2-3 pts); feature learning rules are not contributing; the 'SNN' part is only stochastic input coding and it costs accuracy.
- Other agents in the main checkout are running first-spike/latency-race decoders (${REPO}/docs/experiments/030-034*.md, first_spike_window_probe.md, fashion_race_representation_diagnostic.md) — read them, don't duplicate.
- Literature summary: ${REPO}/docs/literature/local_learning_review_2026.md and ${REPO}/docs/research_scaling_assessment_2026.md. Published SOTA: surrogate-gradient SNNs reach ~99.7/94.4 and are within 1-3 pts of ANNs on images, competitive/superior on temporal/event tasks (SHD, DVS); local FF-SNNs 98.3-98.7/89.4-90.3; SoftHebb (non-spiking Hebbian conv) 99.35 MNIST, 80.3 CIFAR-10; BCPNN 98.6/89.9 rate.
RULES: you run in your own isolated git worktree; never write to ${REPO} or other worktrees (read/copy only). Python ${REPO}/.venv/bin/python, data read-only at ${REPO}/data/{mnist,fashion-mnist}; torch.set_num_threads(3); machine is shared. You MAY run small falsification probes (each <= ~15 min, total <= ~45 min) on the VALIDATION split only — never the test split. No git commit. Be quantitative, cite sources with URLs, and separate what is fundamental from what is an artifact of this repo's design.
`

const IDEAS = {
  type: 'object',
  properties: {
    diagnosis: { type: 'string', description: 'Your lens: what fundamentally limits this repo and SNNs vs ANNs; which limits are fundamental vs artifacts. Quantitative where possible.' },
    probes_run: { type: 'string', description: 'Quick validation-only probes you ran, exact commands, numbers, and what they falsified/supported. "none" if none.' },
    ideas: {
      type: 'array', minItems: 3, maxItems: 5,
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' },
          core_idea: { type: 'string', description: 'The elegant mechanism, in 3-6 sentences' },
          why_it_could_close_the_gap: { type: 'string' },
          evidence_and_citations: { type: 'string' },
          locality_and_spiking_honesty: { type: 'string', description: 'What is genuinely local/spike-based vs convenience' },
          cheapest_decisive_test: { type: 'string', description: 'Predeclared test runnable in this repo in <= 3h, with control and kill criterion' },
          expected_gain_and_confidence: { type: 'string' },
        },
        required: ['name', 'core_idea', 'why_it_could_close_the_gap', 'evidence_and_citations', 'locality_and_spiking_honesty', 'cheapest_decisive_test', 'expected_gain_and_confidence'],
      },
    },
  },
  required: ['diagnosis', 'probes_run', 'ideas'],
}

const LENSES = [
  { key: 'theory', prompt: `LENS: THEORY / INFORMATION & LEARNING THEORY. Get to the bottom of WHY. Questions to answer quantitatively: (1) How much information does a T-step Bernoulli rate code carry vs analog (Fisher information / capacity per neuron per step); what T or what code (latency/rank-order, burst, population, deterministic sigma-delta / integrate-and-fire encoders) makes spikes lossless? (2) Why does winner-only instar/k-means learning not beat sampled patches (Coates & Ng; unsupervised objectives misaligned with discrimination; reconstruction vs separability)? What local objective WOULD provably increase class separability (e.g. local contrastive/predictive objectives, Hebbian with a third factor, information-maximization/ICA-like rules, whitening)? (3) Is there any theoretical barrier to local learning matching backprop in shallow/medium-depth convnets (credit assignment depth, alignment results: feedback alignment, target prop, equilibrium prop)? Run small probes, e.g. measure accuracy of the frozen layer-1 features vs encoding (Bernoulli T=8/32/64 vs deterministic integrate-and-fire/sigma-delta encoding vs analog) on validation; and/or test whether ZCA-whitened sampled patches or an ICA/whitening-style local rule beats sampled patches.` },
  { key: 'neuro', prompt: `LENS: NEUROSCIENCE / BIOLOGICALLY-GROUNDED MECHANISMS the repo ignores, chosen for elegance and leverage, not realism for its own sake. Consider: dendritic/multi-compartment neurons and burst-multiplexed credit signals (Payeur et al. 2021, Sacramento 2018 dendritic microcircuits), plateau potentials / BTSP (behavioural time-scale plasticity, Bittner 2017; Milstein 2021) for one-shot assignment, latent predictive learning (Halvagal & Zenke 2023, Nat Neuro) and CLAPP (Illing et al. 2021) — local self-supervised rules that DO learn useful features, neuromodulated three-factor rules with a global scalar (reward / surprise), temporal codes (phase, latency, rank order; Thorpe), active vision / micro-saccades turning static images into temporal streams (where spikes are native), sleep-like replay/consolidation, structural plasticity (BCPNN). For each, explain which part of the observed gap (feature learning not beating sampled patches; spike-noise cost; Fashion gap) it attacks. Run a small probe if one is cheap, e.g. a label-modulated (three-factor) instar update for the conv layer-1 dictionary vs sampled patches on validation, or a saccade/jitter temporal-stream encoding.` },
  { key: 'ml', prompt: `LENS: MODERN ML / SCALABLE LOCAL LEARNING and REFRAMING. Consider: Forward-Forward and its SNN variants, SoftHebb (soft-WTA Hebbian conv with anti-Hebbian plasticity; Journé et al. ICLR 2023 — why does SoftHebb learning beat sampled patches when this repo's instar doesn't?), PEPITA / forward-only learning, forward gradients, layer-wise local losses (greedy InfoPro, local supervised heads, DECOLLE), equilibrium propagation in spiking nets, target propagation, self-supervised local contrastive (Hinton's FF, SCFF, LoCo), and mixed regimes (local learning in early layers, backprop-free readout heads). Also REFRAME 'competitive': where can SNNs win outright (temporal/event data like N-MNIST, SHD, DVS Gesture; continual learning; on-chip learning; latency/energy per inference)? Decide which competitive target is realistic for this project. Run a small probe if cheap: e.g. a SoftHebb-style soft-WTA update (softmax competition + anti-Hebbian term) for the conv layer-1 dictionary vs sampled patches on validation, starting from ${W1}/src/snn/conv_competitive.py.` },
]

phase('Think')
const thoughts = await parallel(LENSES.map(l => () =>
  agent(`You are the ${l.key.toUpperCase()} THINKER on an SNN research team. Think out of the box, but be rigorous: elegant ideas must survive contact with this repo's evidence.
${CONTEXT}
${l.prompt}
Return 3-5 ideas ranked by (expected gain x probability x elegance), each with a cheapest decisive test and a kill criterion.`,
    { label: `thinker-${l.key}`, phase: 'Think', schema: IDEAS, isolation: 'worktree' })
    .then(r => r && ({ lens: l.key, ...r }))))

const got = thoughts.filter(Boolean)
log(`Thinkers done: ${got.map(t => `${t.lens}(${t.ideas.length} ideas)`).join(', ')}`)

phase('Synthesize')
const synthesis = await agent(`You are the CHIEF SCIENTIST / ADVERSARIAL SYNTHESIZER. Three independent thinkers (theory, neuroscience, ML) produced diagnoses, probes and ideas. Your job: get to the bottom of whether local-learning SNNs can match conventional NNs, and if so, by what path.
${CONTEXT}
THINKER OUTPUTS:
${JSON.stringify(got, null, 2)}

Do:
1. Verify any probe numbers that matter (open their worktrees — paths are in their outputs or under ${REPO}/.claude/worktrees/ — and re-run cheap ones; validation only). Flag claims that are unsupported.
2. Produce a first-principles verdict: decompose the current gap (Fashion ~2-3 pts, MNIST ~0.3) into components (spike-coding noise, unsupervised-objective misalignment, readout/pooling geometry, depth/credit assignment, other) with estimated size of each and evidence. State clearly which components are FUNDAMENTAL to SNNs/local learning and which are artifacts that can be removed.
3. Merge/dedupe ideas across lenses, try to refute each, and rank the survivors. Prefer elegant, unifying mechanisms.
4. Propose a decisive experiment programme (3-4 experiments, ordered, each <= 3h, predeclared gates and kill criteria) that would either reach competitiveness or prove why not. Also state the realistic competitive target (static images vs temporal/event tasks vs efficiency) and justify.`, {
  label: 'chief-scientist', phase: 'Synthesize',
  schema: {
    type: 'object',
    properties: {
      verified_probes: { type: 'string' },
      gap_decomposition: { type: 'string', description: 'Markdown table: component | est. size MNIST/Fashion | evidence | fundamental or artifact' },
      verdict: { type: 'string', description: 'Can local-learning SNNs match conventional NNs? Why / why not, with conditions.' },
      ranked_ideas: { type: 'string', description: 'Markdown: ranked surviving ideas with one-paragraph rationale each, plus rejected ideas and why' },
      programme: { type: 'string', description: 'Ordered experiments with gates and kill criteria' },
      realistic_target: { type: 'string' },
    },
    required: ['verified_probes', 'gap_decomposition', 'verdict', 'ranked_ideas', 'programme', 'realistic_target'],
  },
})

return { thoughts: got, synthesis }

"""Reproduce a defined recurrent-hidden BCPNN screen on arbitrary patterns.

This is an experimental harness, deliberately separate from the released sparse
model.  It compares the frozen feed-forward baseline with recurrence learned from
the final hidden state of each presentation.  The recurrent trace uses the same
BCPNN log-ratio form as input-to-hidden associations.

    .venv/bin/python scripts/run_bcpnn_recurrence_screen.py
"""

import torch

from snn.bcpnn_eval import arbitrary_patterns, completion_metrics, summarise, unambiguous_cues
from snn.bcpnn_sparse import BCPNNSparseMemory, BCPNNSparseParameters, fit, recall

SEEDS = range(3)
PATTERN_COUNT = 32


def hidden_weights(p_hidden: torch.Tensor, p_joint: torch.Tensor) -> torch.Tensor:
    weights = torch.log(p_joint / torch.outer(p_hidden, p_hidden))
    weights.fill_diagonal_(0.0)
    return weights


def fit_with_settling(
    patterns: torch.Tensor, parameters: BCPNNSparseParameters, seed: int, settle_steps: int
) -> tuple[BCPNNSparseMemory, torch.Tensor]:
    """Fit local input/hidden and hidden/hidden BCPNN traces with settling."""
    activity = torch.zeros((patterns.shape[0], parameters.n_features), dtype=torch.float64)
    activity.scatter_(1, patterns, 1.0)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    epsilon = parameters.epsilon
    p_input = torch.full((parameters.n_features,), 0.5, dtype=torch.float64)
    p_hidden = torch.full((parameters.n_hidden,), parameters.sparsity, dtype=torch.float64)
    w_init = 0.5 * torch.randn(
        parameters.n_hidden, parameters.n_features, generator=generator, dtype=torch.float64
    )
    p_input_hidden = (p_hidden[:, None] * p_input[None, :]).clamp_min(epsilon) * torch.exp(w_init)
    p_hidden_hidden = torch.outer(p_hidden, p_hidden).clamp_min(epsilon)
    theta = torch.zeros(parameters.n_hidden, dtype=torch.float64)

    for _ in range(parameters.presentations):
        sample = activity[int(torch.randint(activity.shape[0], (1,), generator=generator))]
        hidden = torch.zeros(parameters.n_hidden, dtype=torch.float64)
        for _ in range(settle_steps):
            input_weights = torch.log(p_input_hidden / (p_hidden[:, None] * p_input[None, :]))
            support = (
                torch.log(p_hidden / (1.0 - p_hidden))
                + input_weights @ sample
                - theta
                + hidden_weights(p_hidden, p_hidden_hidden) @ hidden
            )
            probability = torch.sigmoid(support / parameters.temperature)
            hidden = (
                torch.poisson(probability * parameters.spike_rate, generator=generator) > 0
            ).to(torch.float64)
        p_hidden = (p_hidden + parameters.alpha * (hidden - p_hidden)).clamp(epsilon, 1.0 - epsilon)
        p_input_hidden = (
            p_input_hidden + parameters.alpha * (hidden[:, None] * sample[None, :] - p_input_hidden)
        ).clamp_min(epsilon)
        p_hidden_hidden = (
            p_hidden_hidden + parameters.alpha * (torch.outer(hidden, hidden) - p_hidden_hidden)
        ).clamp_min(epsilon)
        p_input = (p_input + parameters.alpha * (sample - p_input)).clamp(epsilon, 1.0 - epsilon)
        theta = theta + parameters.beta * (hidden - parameters.sparsity)

    return BCPNNSparseMemory(p_input, p_hidden, p_input_hidden, theta), p_hidden_hidden


def recurrent_recall(
    memory: BCPNNSparseMemory,
    hidden_joint: torch.Tensor,
    cue: torch.Tensor,
    parameters: BCPNNSparseParameters,
    recall_steps: int,
) -> torch.Tensor:
    """Iterate the learned hidden coupling, then apply the ordinary threshold read-out."""
    input_activity = torch.zeros(memory.n_features, dtype=torch.float64)
    input_activity[cue] = 1.0
    input_weights = torch.log(memory.p_joint / (memory.p_hidden[:, None] * memory.p_input[None, :]))
    hidden = torch.zeros(memory.n_hidden, dtype=torch.float64)
    for _ in range(recall_steps):
        support = (
            torch.log(memory.p_hidden / (1.0 - memory.p_hidden))
            + input_weights @ input_activity
            - memory.theta
            + hidden_weights(memory.p_hidden, hidden_joint) @ hidden
        )
        hidden = torch.sigmoid(support / parameters.temperature)
    feature_support = torch.log(memory.p_input / (1.0 - memory.p_input)) + input_weights.T @ hidden
    return torch.nonzero(feature_support >= parameters.readout_threshold).flatten()


def score(seed: int, settle_steps: int, recall_steps: int) -> dict[str, float]:
    parameters = BCPNNSparseParameters(n_hidden=256, readout_mode="threshold")
    patterns = arbitrary_patterns(PATTERN_COUNT, seed)
    if settle_steps == 1 and recall_steps == 1:
        memory = fit(patterns, parameters=parameters, seed=seed)
        hidden_joint = None
    else:
        memory, hidden_joint = fit_with_settling(patterns, parameters, seed, settle_steps)
    rows: list[dict[str, float]] = []
    for pattern_id, cue in unambiguous_cues(patterns):
        if hidden_joint is None:
            predicted = set(recall(memory, cue, parameters=parameters, seed=seed).tolist())
        else:
            predicted = set(
                recurrent_recall(memory, hidden_joint, cue, parameters, recall_steps).tolist()
            )
        expected = set(patterns[pattern_id].tolist())
        rows.append(completion_metrics(predicted - set(cue.tolist()), expected - set(cue.tolist())))
    return summarise(rows)


def main() -> None:
    conditions = ((1, 1), (1, 3), (3, 1), (3, 3))
    print(f"{'train steps':>11} {'recall steps':>12} {'exact':>7} {'f1':>6}")
    for settle_steps, recall_steps in conditions:
        rows = [score(seed, settle_steps, recall_steps) for seed in SEEDS]
        result = summarise(rows)
        print(f"{settle_steps:>11} {recall_steps:>12} {result['exact']:>7.3f} {result['f1']:>6.3f}")


if __name__ == "__main__":
    main()

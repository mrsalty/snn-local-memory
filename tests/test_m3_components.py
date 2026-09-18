"""M3 tests for externally defined codes, controls and evaluation mechanics."""

import torch

from snn.encoding import grid_patterns, random_encoding, two_feature_cues
from snn.evaluation import population_rates, score_reconstruction
from snn.experiment import (
    ExperimentConfig,
    _max_window_exc_rate_hz,
    _scramble_incidence,
    make_training_schedule,
    poisson_drive,
)
from snn.network import Network, random_synapses


def test_seeded_encoding_is_a_complete_disjoint_partition_of_excitatory_cells():
    first = random_encoding(seed=3)
    same = random_encoding(seed=3)
    other = random_encoding(seed=4)
    assert torch.equal(first.populations, same.populations)
    assert not torch.equal(first.populations, other.populations)
    assert first.populations.shape == (16, 20)
    assert torch.equal(first.populations.flatten().sort().values, torch.arange(320))


def test_grid_patterns_balance_features_and_two_feature_cues_are_unique():
    patterns = grid_patterns()
    assert patterns.shape == (8, 4)
    assert torch.all(torch.bincount(patterns.flatten(), minlength=16) == 2)
    cues = two_feature_cues(patterns)
    assert len(cues) == 48
    for pattern_id, cue in cues:
        matching = sum(bool(torch.all(torch.isin(cue, candidate))) for candidate in patterns)
        assert matching == 1
        assert torch.equal(
            patterns[pattern_id][torch.isin(patterns[pattern_id], cue)], cue.sort().values
        )


def test_checkerboard_scramble_preserves_pattern_and_feature_marginals():
    patterns = grid_patterns()
    incidence = _scramble_incidence(patterns, torch.Generator().manual_seed(8), proposals=300)
    original = torch.zeros((8, 16), dtype=torch.bool)
    original.scatter_(1, patterns, True)
    assert torch.equal(incidence.sum(dim=1), original.sum(dim=1))
    assert torch.equal(incidence.sum(dim=0), original.sum(dim=0))


def test_training_schedules_are_paired_and_scrambled_schedule_keeps_marginals():
    config = ExperimentConfig(train_epochs=2, scramble_proposals=100)
    normal = make_training_schedule(config, root_seed=12, scrambled=False)
    scrambled = make_training_schedule(config, root_seed=12, scrambled=True)
    assert normal.stimulus_seeds == scrambled.stimulus_seeds
    assert len(normal.features) == len(scrambled.features) == 16
    for epoch in range(config.train_epochs):
        group = scrambled.features[epoch * 8 : (epoch + 1) * 8]
        assert torch.all(torch.bincount(torch.cat(group), minlength=16) == 2)


def test_population_rates_and_reconstruction_metrics_use_uncued_features_only():
    encoding = random_encoding(seed=1, n_exc=16, n_features=16)
    spikes = torch.zeros((10, 16), dtype=torch.bool)
    spikes[5:10, encoding.populations[2, 0]] = True
    spikes[5:10, encoding.populations[4, 0]] = True
    rates = population_rates(spikes, encoding, start_step=5, end_step=10, dt_ms=1)
    score = score_reconstruction(
        rates,
        target_features=torch.tensor([0, 1, 2, 3]),
        cue_features=torch.tensor([0, 1]),
        threshold_hz=500,
    )
    assert score.recovery == 0.5
    assert score.false_positive_rate == 1 / 12
    assert score.precision == 0.5
    assert score.f1 == 0.5
    assert not score.exact


def test_poisson_stimulus_is_seeded_and_only_targets_the_encoded_cue_population():
    config = ExperimentConfig(
        n_exc=16,
        n_inh=2,
        fan_in_exc=1,
        fan_in_inh=1,
        feature_population_size=1,
        train_epochs=1,
        scramble_proposals=1,
    )
    network = Network(random_synapses(seed=2, n_exc=16, n_inh=2, fan_in_exc=1, fan_in_inh=1))
    encoding = random_encoding(seed=3, n_exc=16, n_features=16)
    cue = torch.tensor([1, 7], dtype=torch.int64)
    first = poisson_drive(
        network, encoding, cue, input_steps=5, total_steps=8, seed=4, config=config
    )
    same = poisson_drive(
        network, encoding, cue, input_steps=5, total_steps=8, seed=4, config=config
    )
    active = encoding.cells_for(cue)
    inactive = torch.tensor([cell for cell in range(18) if cell not in active.tolist()])
    assert torch.equal(first, same)
    assert torch.all(first[5:] == 0)
    assert torch.all(first[:, inactive] == 0)


def test_max_window_exc_rate_hz_isolates_the_hottest_50ms_window():
    n_exc, dt = 320, 1.0
    spikes = torch.zeros((300, n_exc + 5), dtype=torch.bool)
    spikes[50:100, :32] = True  # one 50 ms window with 32 E cells firing every step
    assert _max_window_exc_rate_hz(spikes, n_exc, dt) == 100.0

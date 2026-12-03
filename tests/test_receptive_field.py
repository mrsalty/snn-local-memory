import torch

from snn.receptive_field import ReceptiveFieldParameters, encode, fit


def test_local_patch_code_is_deterministic_and_one_hot_per_location():
    activity = torch.zeros(2, 16, dtype=torch.float64)
    activity[0, [0, 1, 4, 5]] = 1.0
    activity[1, [10, 11, 14, 15]] = 1.0
    parameters = ReceptiveFieldParameters(
        side=4, patch_size=2, stride=2, n_codes=3, presentations=100
    )
    first = fit(activity, parameters=parameters, seed=3)
    second = fit(activity, parameters=parameters, seed=3)
    encoded = encode(first, activity)
    assert torch.equal(first.prototypes, second.prototypes)
    assert encoded.shape == (2, 12)
    assert torch.equal(encoded.reshape(2, 4, 3).sum(dim=2), torch.ones(2, 4, dtype=torch.float64))

import torch

from snn.mnist import binary_14x14


def test_binary_14x14_max_pools_and_binarizes_images():
    images = torch.zeros((1, 28, 28), dtype=torch.uint8)
    images[0, 3, 5] = 255
    activity = binary_14x14(images)
    assert activity.shape == (1, 196)
    assert activity.dtype == torch.float64
    assert activity[0, 1 * 14 + 2] == 1.0
    assert activity.sum() == 1.0


def test_binary_14x14_rejects_wrong_shape_or_type():
    images = torch.zeros((1, 28, 28), dtype=torch.uint8)
    try:
        binary_14x14(images.to(torch.float64))
    except ValueError:
        return
    raise AssertionError("expected a ValueError")

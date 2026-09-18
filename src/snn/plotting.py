"""Small M3 plots for recorded dynamics; Matplotlib remains an optional dependency."""

from pathlib import Path

import torch
from torch import Tensor

from .encoding import FeatureEncoding


def plot_retrieval(
    spikes: Tensor, encoding: FeatureEncoding, *, dt_ms: float, cue_ms: float, output: Path
) -> None:
    """Save a spike raster and feature population rates with the cue boundary."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if spikes.ndim != 2 or spikes.dtype != torch.bool:
        raise ValueError("spikes must have shape [time, neurons]")
    time_ms = torch.arange(1, spikes.shape[0] + 1, dtype=torch.float64) * dt_ms
    figure, (raster_ax, rate_ax) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    events = spikes.nonzero()
    raster_ax.scatter(
        time_ms[events[:, 0]].numpy(),
        events[:, 1].numpy(),
        marker="|",
        s=8,
        color="black",
        linewidths=0.4,
    )
    raster_ax.set_ylabel("Neuron")
    raster_ax.set_title("Representative retrieval: all neurons")
    bin_steps = max(1, round(10 / dt_ms))
    complete_steps = spikes.shape[0] // bin_steps * bin_steps
    bins = spikes[:complete_steps].reshape(-1, bin_steps, spikes.shape[1])
    rates = bins[:, :, encoding.populations].sum(dim=(1, 3)).to(torch.float64)
    rates *= 1000.0 / (bin_steps * dt_ms * encoding.population_size)
    centers = (torch.arange(rates.shape[0], dtype=torch.float64) + 0.5) * bin_steps * dt_ms
    for feature, series in enumerate(rates.T):
        rate_ax.plot(centers.numpy(), series.numpy(), linewidth=0.8, alpha=0.8, label=str(feature))
    for axis in (raster_ax, rate_ax):
        axis.axvspan(0, cue_ms, color="tab:blue", alpha=0.08)
        axis.axvline(cue_ms, color="tab:blue", linestyle=":", label="cue offset")
    rate_ax.set_xlabel("Time (ms)")
    rate_ax.set_ylabel("Population rate (Hz)")
    rate_ax.legend(title="Feature", ncol=4, fontsize=7, loc="upper right")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)

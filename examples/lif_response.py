"""Plot independent LIF responses; no recurrence, learning or memory claim."""

from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from snn import LIFParameters, initial_state, step  # noqa: E402


def main() -> None:
    p = LIFParameters()
    state = initial_state(3, p)
    drive = torch.tensor([0.0, 10.0, 25.0], dtype=torch.float64)
    times = [0.0]
    voltages = [state.voltage_mv.tolist()]
    event_times: list[list[float]] = [[], [], []]
    for tick in range(250):
        state, spikes = step(state, drive if tick < 150 else torch.zeros_like(drive), p)
        time_ms = (tick + 1) * p.dt_ms
        times.append(time_ms)
        voltages.append(state.voltage_mv.tolist())
        for neuron in spikes.nonzero().flatten().tolist():
            event_times[neuron].append(time_ms)

    figure, (voltage_ax, raster_ax) = plt.subplots(
        2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    colors = ["#4477aa", "#228833", "#aa3377"]
    for neuron, level in enumerate(drive.tolist()):
        voltage_ax.plot(
            times,
            [v[neuron] for v in voltages],
            color=colors[neuron],
            label=f"Cell {neuron}: drive {level:g} mV",
        )
    voltage_ax.axhline(p.threshold_mv, color="gray", linestyle="--", label="Threshold")
    voltage_ax.set_ylabel("Voltage (mV)")
    voltage_ax.legend(loc="lower right", fontsize=8)
    voltage_ax.set_title("M0: independent LIF neurons (voltage recorded after reset)")
    raster_ax.eventplot(event_times, colors=colors)
    raster_ax.set_yticks([0, 1, 2])
    raster_ax.set_ylim(-0.5, 2.5)
    raster_ax.set_ylabel("Cell")
    raster_ax.set_xlabel("Time (ms)")
    for ax in (voltage_ax, raster_ax):
        ax.axvspan(0, 150, color="gray", alpha=0.08)
        ax.axvline(150, color="gray", linestyle=":")
        ax.set_xlim(0, 250)
    figure.tight_layout()
    output = Path("outputs/lif_response.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()

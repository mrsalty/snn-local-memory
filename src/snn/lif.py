"""Grid-based LIF neurons with exact integration of a constant per-step drive.

Time is in ms, voltage and resistance-scaled drive (R * I) in mV.
Only CPU float32/float64 tensors are supported. Steps do not mutate their inputs.
See docs/theory.md for event timing and refractory semantics.
"""

import math
from dataclasses import dataclass, fields

import torch
from torch import Tensor


@dataclass(frozen=True)
class LIFParameters:
    dt_ms: float = 1.0
    tau_m_ms: float = 20.0
    rest_mv: float = -65.0
    reset_mv: float = -65.0
    threshold_mv: float = -50.0
    refractory_ms: float = 2.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(getattr(self, field.name)) for field in fields(self)):
            raise ValueError("all parameters must be finite")
        if self.dt_ms <= 0 or self.tau_m_ms <= 0:
            raise ValueError("dt_ms and tau_m_ms must be positive")
        if self.refractory_ms < 0:
            raise ValueError("refractory_ms must be nonnegative")
        if max(self.rest_mv, self.reset_mv) >= self.threshold_mv:
            raise ValueError("rest_mv and reset_mv must be below threshold_mv")
        ratio = self.refractory_ms / self.dt_ms
        if not math.isfinite(ratio) or not math.isclose(
            ratio, round(ratio), abs_tol=1e-9, rel_tol=0.0
        ):
            raise ValueError("refractory_ms must be an integer multiple of dt_ms")
        if ratio > torch.iinfo(torch.int64).max:
            raise ValueError("refractory step count exceeds int64")

    @property
    def refractory_steps(self) -> int:
        return round(self.refractory_ms / self.dt_ms)


@dataclass(frozen=True)
class LIFState:
    """Voltage after reset and number of future full steps to clamp.

    Frozen fields prevent rebinding, not in-place tensor edits by callers.
    The stepping function never mutates these tensors.
    """

    voltage_mv: Tensor
    refractory_steps_left: Tensor


def initial_state(
    n_neurons: int,
    parameters: LIFParameters,
    *,
    dtype: torch.dtype = torch.float64,
) -> LIFState:
    """Create independent neurons at rest with no refractory time remaining."""
    if isinstance(n_neurons, bool) or not isinstance(n_neurons, int) or n_neurons <= 0:
        raise ValueError("n_neurons must be a positive integer")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    return LIFState(
        torch.full((n_neurons,), parameters.rest_mv, dtype=dtype, device="cpu"),
        torch.zeros(n_neurons, dtype=torch.int64, device="cpu"),
    )


@torch.no_grad()
def step(state: LIFState, drive_mv: Tensor, parameters: LIFParameters) -> tuple[LIFState, Tensor]:
    """Advance [t, t + dt]; return new state and boolean spikes at t + dt.

    ``drive_mv`` is R*I, held constant over the interval, with shape [N].
    Negative drive is allowed. Refractory neurons discard drive and stay at reset.
    A spike sets the counter to K, suppressing the next K complete steps.
    Reject differentiable inputs rather than silently detaching them.
    """
    voltage = state.voltage_mv
    refractory = state.refractory_steps_left
    if voltage.ndim != 1 or voltage.numel() == 0:
        raise ValueError("voltage_mv must have nonempty shape [N]")
    if voltage.dtype not in (torch.float32, torch.float64):
        raise ValueError("voltage_mv must use float32 or float64")
    if drive_mv.shape != voltage.shape or drive_mv.dtype != voltage.dtype:
        raise ValueError("drive_mv must match voltage_mv shape and dtype")
    if refractory.shape != voltage.shape or refractory.dtype != torch.int64:
        raise ValueError("refractory_steps_left must have shape [N] and dtype int64")
    if any(t.device.type != "cpu" for t in (voltage, drive_mv, refractory)):
        raise ValueError("M0 supports CPU tensors only")
    if voltage.requires_grad or drive_mv.requires_grad:
        raise ValueError("autograd inputs are not supported")
    if not torch.isfinite(voltage).all() or not torch.isfinite(drive_mv).all():
        raise ValueError("voltage and drive must be finite")
    if torch.any(refractory < 0) or torch.any(refractory > parameters.refractory_steps):
        raise ValueError("refractory counter is outside the configured range")
    if torch.any(voltage >= parameters.threshold_mv):
        raise ValueError("input voltage must be below threshold (post-reset state)")
    if torch.any((refractory > 0) & (voltage != parameters.reset_mv)):
        raise ValueError("refractory neurons must be at reset_mv")

    # expm1 avoids cancellation in 1 - exp(-dt/tau) for small time steps.
    fraction = -math.expm1(-parameters.dt_ms / parameters.tau_m_ms)
    candidate = voltage + (parameters.rest_mv - voltage + drive_mv) * fraction
    if not torch.isfinite(candidate).all():
        raise ValueError("voltage update overflowed; use representable inputs")
    active = refractory == 0
    spikes = active & (candidate >= parameters.threshold_mv)
    next_voltage = torch.where(active & ~spikes, candidate, parameters.reset_mv)
    next_refractory = torch.where(
        spikes, parameters.refractory_steps, torch.clamp(refractory - 1, min=0)
    )
    return LIFState(next_voltage, next_refractory), spikes

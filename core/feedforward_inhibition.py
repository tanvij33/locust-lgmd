"""LGMD Feed-Forward Inhibition (FFI) mechanism.

Biological inspiration:
    In the locust optic lobe, a large-field feed-forward inhibitory neuron sums
    photoreceptor/lamina activity across the entire visual field and projects
    directly onto the LGMD spike-initiation zone. During whole-field motion
    (such as camera panning, head saccades, or ego-motion), FFI strongly
    suppresses LGMD firing to prevent false collision alarms.

Engineering approximations:
    - Whole-field synaptic summation is approximated by combining mean global
      activity with the spatial coverage fraction of active pixels.
    - Synaptic delay / integration is approximated with a 1-step exponential
      moving average.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class FFIConfig:
    """Parameters for feed-forward inhibition."""

    gain: float = 2.2
    coverage_threshold: float = 0.22  # Fraction of frame active to flag whole-field motion
    temporal_alpha: float = 0.6  # EMA smoothing for FFI signal
    pixel_active_threshold: float = 0.03


@dataclass
class FFIResult:
    """Outputs of the feed-forward inhibition pathway."""

    ffi_value: float  # Scalar inhibition applied to global LGMD membrane potential
    global_mean_activity: float
    active_coverage: float  # Fraction of pixels active in [0, 1]
    whole_field_motion_detected: bool


class FeedForwardInhibition:
    """Global feed-forward inhibition suppressing whole-field coherent motion."""

    def __init__(self, config: Optional[FFIConfig] = None) -> None:
        self.config = config or FFIConfig()
        self._ema_ffi: float = 0.0

    def reset(self) -> None:
        """Reset temporal FFI state."""
        self._ema_ffi = 0.0

    def compute(self, excitation_map: np.ndarray) -> FFIResult:
        """Compute scalar feed-forward inhibition from the excitatory map."""
        global_mean = float(np.mean(excitation_map))
        active_coverage = float(np.mean(excitation_map > self.config.pixel_active_threshold))

        # Nonlinear boost when a large fraction of the visual field moves simultaneously
        whole_field = active_coverage >= self.config.coverage_threshold
        coverage_multiplier = 1.0 + (
            3.0 * ((active_coverage - self.config.coverage_threshold) / max(1.0 - self.config.coverage_threshold, 1e-5))
            if whole_field
            else 0.0
        )

        raw_ffi = self.config.gain * global_mean * coverage_multiplier
        alpha = self.config.temporal_alpha
        self._ema_ffi = alpha * raw_ffi + (1.0 - alpha) * self._ema_ffi

        return FFIResult(
            ffi_value=float(self._ema_ffi),
            global_mean_activity=global_mean,
            active_coverage=active_coverage,
            whole_field_motion_detected=whole_field,
        )

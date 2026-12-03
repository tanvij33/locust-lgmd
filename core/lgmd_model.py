"""Complete LGMD-inspired neural processing engine.

Integrates:
    1. Excitatory dendritic layer (ON/OFF summation)
    2. Lateral inhibition (spatial selectivity against clutter/translation)
    3. Feed-forward inhibition (global veto against whole-field camera motion)
    4. Membrane potential integration, sigmoid firing-rate nonlinearity, and
       temporal smoothing over consecutive frames.

Biological vs. Engineering Notes:
    - Biological: Retinotopic excitation, delayed lateral inhibition, global FFI,
      nonlinear membrane potential integration, and temporal spike smoothing.
    - Engineering: Normalized [0, 1] activation score, configurable ablation flags
      (`enable_ffi`, `enable_lateral_inhibition`) for benchmarking, and
      exponential moving average temporal smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.excitation import ExcitationConfig, ExcitationLayer
from core.feedforward_inhibition import FFIConfig, FeedForwardInhibition
from core.lateral_inhibition import LateralInhibition, LateralInhibitionConfig


@dataclass
class LGMDConfig:
    """Configuration for the complete LGMD computational model."""

    excitation: ExcitationConfig = field(default_factory=ExcitationConfig)
    ffi: FFIConfig = field(default_factory=FFIConfig)
    lateral: LateralInhibitionConfig = field(default_factory=LateralInhibitionConfig)
    enable_ffi: bool = True
    enable_lateral_inhibition: bool = True
    membrane_gain: float = 70.0  # Scales post-inhibition summation into sigmoid range
    membrane_bias: float = 0.008  # Baseline threshold before sigmoid activation
    temporal_smoothing_alpha: float = 0.45  # Smoothing across consecutive frames
    spike_threshold: float = 0.55


@dataclass
class LGMDOutput:
    """Full diagnostic output from one frame of LGMD processing."""

    raw_activation: float  # Instantaneous sigmoid activation in [0, 1]
    smoothed_activation: float  # Temporally smoothed LGMD activation in [0, 1]
    membrane_potential: float
    spike_detected: bool
    mean_excitation: float
    mean_lateral_inhibition: float
    ffi_value: float
    whole_field_motion_detected: bool
    suppressed_fraction: float
    excitation_map: np.ndarray
    lateral_inhibition_map: np.ndarray
    post_inhibition_map: np.ndarray


class LGMDModel:
    """Modular Lobula Giant Movement Detector (LGMD) processing engine."""

    def __init__(self, config: Optional[LGMDConfig] = None) -> None:
        self.config = config or LGMDConfig()
        self.excitation_layer = ExcitationLayer(self.config.excitation)
        self.ffi_layer = FeedForwardInhibition(self.config.ffi)
        self.lateral_layer = LateralInhibition(self.config.lateral)
        self._smoothed_activation: float = 0.0

    def reset(self) -> None:
        """Reset all stateful temporal buffers."""
        self.excitation_layer.reset()
        self.ffi_layer.reset()
        self.lateral_layer.reset()
        self._smoothed_activation = 0.0

    def step(self, on_channel: np.ndarray, off_channel: np.ndarray) -> LGMDOutput:
        """Run one frame through the LGMD neural pipeline."""
        exc_res = self.excitation_layer.compute(on_channel, off_channel)

        if self.config.enable_lateral_inhibition:
            lat_res = self.lateral_layer.compute(exc_res.excitation_map)
            post_map = lat_res.post_inhibition_map
            lat_map = lat_res.inhibition_map
            mean_lat = lat_res.mean_inhibition
            suppressed_frac = lat_res.suppressed_fraction
        else:
            post_map = exc_res.excitation_map
            lat_map = np.zeros_like(exc_res.excitation_map)
            mean_lat = 0.0
            suppressed_frac = 0.0

        if self.config.enable_ffi:
            ffi_res = self.ffi_layer.compute(exc_res.excitation_map)
            ffi_val = ffi_res.ffi_value
            whole_field = ffi_res.whole_field_motion_detected
        else:
            ffi_val = 0.0
            whole_field = False

        # Spatial summation across post-inhibition dendritic fan minus global FFI
        dendritic_sum = float(np.mean(post_map))
        net_drive = max(0.0, dendritic_sum - 0.04 * ffi_val)
        membrane_potential = self.config.membrane_gain * (net_drive - self.config.membrane_bias)

        # Sigmoid firing rate nonlinearity, centered so net_drive=0 gives ~0
        raw_sigmoid = float(1.0 / (1.0 + np.exp(-np.clip(membrane_potential, -20.0, 20.0))))
        baseline = float(1.0 / (1.0 + np.exp(self.config.membrane_gain * self.config.membrane_bias)))
        raw_activation = float(np.clip((raw_sigmoid - baseline) / max(1.0 - baseline, 1e-6), 0.0, 1.0))

        # Suppress activation sharply if whole-field ego-motion is detected and FFI is active
        if self.config.enable_ffi and whole_field:
            raw_activation *= 0.25

        alpha = self.config.temporal_smoothing_alpha
        self._smoothed_activation = alpha * raw_activation + (1.0 - alpha) * self._smoothed_activation

        return LGMDOutput(
            raw_activation=raw_activation,
            smoothed_activation=float(self._smoothed_activation),
            membrane_potential=float(membrane_potential),
            spike_detected=self._smoothed_activation >= self.config.spike_threshold,
            mean_excitation=exc_res.mean_excitation,
            mean_lateral_inhibition=mean_lat,
            ffi_value=ffi_val,
            whole_field_motion_detected=whole_field,
            suppressed_fraction=suppressed_frac,
            excitation_map=exc_res.excitation_map,
            lateral_inhibition_map=lat_map,
            post_inhibition_map=post_map,
        )

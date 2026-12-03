"""LGMD excitatory dendritic layer (P-layer) computation.

Biological inspiration:
    Lamina ON and OFF pathways project retinotopically onto the excitatory
    dendritic fan of the Lobula Giant Movement Detector (LGMD). Expanding dark
    or bright edges produce sustained local luminance transitions that summate
    across the dendritic arbor.

Engineering approximations:
    - Continuous synaptic conductance is approximated by a weighted linear
      combination of rectified ON and OFF frame-difference channels.
    - Short-term dendritic persistence is modeled with a 1-step exponential
      decay factor (tau_persistence).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ExcitationConfig:
    """Parameters for the LGMD excitatory layer."""

    on_weight: float = 0.85
    off_weight: float = 1.0  # Locusts show slightly stronger response to dark looming edges
    persistence: float = 0.25  # Short-term dendritic persistence [0, 0.9]
    noise_floor: float = 0.02  # Suppress sub-threshold photoreceptor noise


@dataclass
class ExcitationResult:
    """Outputs of the excitatory dendritic layer."""

    excitation_map: np.ndarray  # 2D float32 in [0, 1]
    mean_excitation: float
    peak_excitation: float
    active_area_fraction: float


class ExcitationLayer:
    """Computes retinotopic excitation from ON and OFF visual channels."""

    def __init__(self, config: Optional[ExcitationConfig] = None) -> None:
        self.config = config or ExcitationConfig()
        self._prev_excitation: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset dendritic persistence state."""
        self._prev_excitation = None

    def compute(self, on_channel: np.ndarray, off_channel: np.ndarray) -> ExcitationResult:
        """Compute excitatory dendritic activity map from ON and OFF channels."""
        raw = self.config.on_weight * on_channel + self.config.off_weight * off_channel
        raw = np.where(raw >= self.config.noise_floor, raw, 0.0).astype(np.float32)

        if self._prev_excitation is not None and self._prev_excitation.shape == raw.shape:
            exc_map = np.clip(
                raw + self.config.persistence * self._prev_excitation, 0.0, 1.0
            ).astype(np.float32)
        else:
            exc_map = np.clip(raw, 0.0, 1.0).astype(np.float32)

        self._prev_excitation = exc_map.copy()

        return ExcitationResult(
            excitation_map=exc_map,
            mean_excitation=float(np.mean(exc_map)),
            peak_excitation=float(np.max(exc_map)),
            active_area_fraction=float(np.mean(exc_map > self.config.noise_floor)),
        )

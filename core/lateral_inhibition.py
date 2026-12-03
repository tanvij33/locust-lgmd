"""LGMD Lateral Inhibition (S-layer) and spatial grouping mechanism.

Biological inspiration:
    In the locust medulla, each excitatory column sends delayed lateral
    inhibition to neighboring columns. Small scattered movements or thin
    translating edges are suppressed by surrounding inhibition, whereas a
    rapidly expanding looming edge outpaces the delayed lateral inhibition wave.

Engineering approximations:
    - Delayed lateral spread is approximated by convolving the previous frame's
      excitation map with a 2D surround kernel (zero center, normalized ring).
    - Spatial selectivity is further enhanced using a 3x3 local grouping
      ("passing coefficient", Yue & Rind 2006) that attenuates isolated noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import convolve


@dataclass
class LateralInhibitionConfig:
    """Parameters for lateral inhibition and spatial grouping."""

    inhibition_weight: float = 0.85
    kernel_radius: int = 2  # 2 -> 5x5 surround kernel
    use_spatial_grouping: bool = True
    grouping_threshold: float = 0.22


@dataclass
class LateralInhibitionResult:
    """Outputs of the lateral inhibition layer."""

    inhibition_map: np.ndarray  # 2D float32
    post_inhibition_map: np.ndarray  # 2D float32 in [0, 1]
    mean_inhibition: float
    suppressed_fraction: float


def _build_surround_kernel(radius: int) -> np.ndarray:
    """Build a normalized 2D lateral inhibition kernel with zero center."""
    size = 2 * radius + 1
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    dist = np.sqrt(xx**2 + yy**2)
    kernel = np.where(dist > 0, 1.0 / (dist + 0.5), 0.0).astype(np.float32)
    total = float(np.sum(kernel))
    if total > 0:
        kernel /= total
    return kernel


class LateralInhibition:
    """Spatially delayed lateral inhibition suppressing scattered local motion."""

    def __init__(self, config: Optional[LateralInhibitionConfig] = None) -> None:
        self.config = config or LateralInhibitionConfig()
        self._kernel = _build_surround_kernel(self.config.kernel_radius)
        self._grouping_kernel = np.ones((3, 3), dtype=np.float32) / 9.0
        self._prev_excitation: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset delayed excitation buffer."""
        self._prev_excitation = None

    def compute(self, excitation_map: np.ndarray) -> LateralInhibitionResult:
        """Apply delayed lateral inhibition and optional spatial grouping."""
        if self._prev_excitation is None or self._prev_excitation.shape != excitation_map.shape:
            delayed_exc = excitation_map
        else:
            delayed_exc = self._prev_excitation

        self._prev_excitation = excitation_map.copy()

        inhibition_map = convolve(delayed_exc, self._kernel, mode="nearest").astype(np.float32)
        post_inh = np.clip(
            excitation_map - self.config.inhibition_weight * inhibition_map,
            0.0,
            1.0,
        ).astype(np.float32)

        if self.config.use_spatial_grouping:
            # Coherent expanding edges have strong local neighborhood support
            local_support = convolve(post_inh, self._grouping_kernel, mode="nearest")
            passing_coeff = np.clip(local_support / max(self.config.grouping_threshold, 1e-5), 0.0, 1.0)
            post_inh = (post_inh * passing_coeff).astype(np.float32)

        exc_sum = float(np.sum(excitation_map))
        post_sum = float(np.sum(post_inh))
        suppressed_fraction = float(1.0 - (post_sum / exc_sum)) if exc_sum > 1e-8 else 0.0

        return LateralInhibitionResult(
            inhibition_map=inhibition_map,
            post_inhibition_map=post_inh,
            mean_inhibition=float(np.mean(inhibition_map)),
            suppressed_fraction=float(np.clip(suppressed_fraction, 0.0, 1.0)),
        )

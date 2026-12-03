"""Collision risk classification and decision engine.

Combines:
    - LGMD smoothed neural activation
    - Looming expansion detection & confidence
    - Estimated time-to-contact (tau)
    - Spatial trajectory intersection score

Classifies each frame into SAFE, MONITOR, WARNING, or CRITICAL with an
explicit human-readable explanation. Outputs represent risk estimates rather
than guaranteed collision predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from core.lgmd_model import LGMDOutput
from core.looming_detector import LoomingEstimate


class ThreatLevel(str, Enum):
    """Discrete collision-risk classification states."""

    SAFE = "SAFE"
    MONITOR = "MONITOR"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class DecisionThresholds:
    """Configurable thresholds for collision risk classification."""

    monitor_lgmd: float = 0.25
    warning_lgmd: float = 0.45
    critical_lgmd: float = 0.65

    monitor_ttc_s: float = 6.0
    warning_ttc_s: float = 3.2
    critical_ttc_s: float = 1.6

    min_looming_confidence: float = 0.22


@dataclass
class CollisionDecision:
    """Decision engine output with threat level, risk score, and explanation."""

    threat_level: ThreatLevel
    risk_score: float  # Continuous risk index in [0, 1]
    reason: str
    recommended_action: str


class CollisionDecisionEngine:
    """Rule-based and risk-scored collision classification engine."""

    def __init__(self, thresholds: Optional[DecisionThresholds] = None) -> None:
        self.thresholds = thresholds or DecisionThresholds()

    def evaluate(
        self, lgmd_out: LGMDOutput, looming: LoomingEstimate
    ) -> CollisionDecision:
        """Evaluate collision risk from LGMD neural activity and looming kinematics."""
        act = lgmd_out.smoothed_activation
        conf = looming.looming_confidence
        ttc = looming.ttc_seconds
        th = self.thresholds

        # Continuous risk score in [0, 1]
        ttc_risk = 0.0
        if ttc is not None and looming.is_approaching:
            ttc_risk = max(0.0, min(1.0, 1.0 - (ttc / max(th.monitor_ttc_s, 0.1))))

        risk_score = float(
            min(
                1.0,
                0.45 * act
                + 0.30 * conf
                + 0.25 * ttc_risk * (0.5 + 0.5 * looming.path_intersection_score),
            )
        )

        # Case 1: Whole-field motion (FFI active) suppresses false collision alarms
        if lgmd_out.whole_field_motion_detected and not looming.is_collision_course:
            return CollisionDecision(
                threat_level=ThreatLevel.SAFE,
                risk_score=round(risk_score * 0.3, 3),
                reason=(
                    "Whole-field coherent motion detected (Feed-Forward Inhibition active); "
                    "consistent with camera ego-motion rather than an approaching obstacle."
                ),
                recommended_action="Maintain nominal trajectory.",
            )

        # Case 2: CRITICAL — High LGMD activation + approaching on collision path + short TTC
        if (
            act >= th.critical_lgmd
            and looming.is_approaching
            and looming.is_collision_course
            and ttc is not None
            and ttc <= th.critical_ttc_s
        ):
            return CollisionDecision(
                threat_level=ThreatLevel.CRITICAL,
                risk_score=round(max(risk_score, 0.85), 3),
                reason=(
                    f"CRITICAL risk estimate: strong LGMD activation ({act:.2f}), "
                    f"rapid angular expansion ({looming.expansion_rate_rad_s:.2f} rad/s), "
                    f"and short estimated TTC ({ttc:.2f} s) intersecting observer path."
                ),
                recommended_action="Initiate immediate evasive maneuver or emergency brake.",
            )

        # Case 3: WARNING — Elevated LGMD activation or imminent TTC on path
        if (
            (act >= th.warning_lgmd and looming.is_approaching and conf >= th.min_looming_confidence)
            or (
                looming.is_collision_course
                and ttc is not None
                and ttc <= th.warning_ttc_s
                and act >= th.monitor_lgmd
            )
        ):
            ttc_str = f"{ttc:.2f} s" if ttc is not None else "N/A"
            return CollisionDecision(
                threat_level=ThreatLevel.WARNING,
                risk_score=round(max(risk_score, 0.55), 3),
                reason=(
                    f"WARNING risk estimate: sustained LGMD activation ({act:.2f}) with "
                    f"expanding visual pattern (confidence {conf:.2f}, estimated TTC {ttc_str})."
                ),
                recommended_action="Reduce approach speed and prepare avoidance steering.",
            )

        # Case 4: MONITOR — Moderate activity or off-axis expansion
        if (
            act >= th.monitor_lgmd
            or (looming.is_approaching and conf >= th.min_looming_confidence)
        ):
            path_note = (
                "near observer corridor"
                if looming.is_collision_course
                else "off-axis / non-intersecting trajectory"
            )
            return CollisionDecision(
                threat_level=ThreatLevel.MONITOR,
                risk_score=round(max(risk_score, 0.25), 3),
                reason=(
                    f"MONITOR: moderate visual activity (LGMD {act:.2f}, looming conf {conf:.2f}) "
                    f"detected {path_note}."
                ),
                recommended_action="Continue tracking object expansion and trajectory.",
            )

        # Case 5: SAFE
        return CollisionDecision(
            threat_level=ThreatLevel.SAFE,
            risk_score=round(risk_score, 3),
            reason=(
                f"SAFE: low LGMD activation ({act:.2f}) and no significant looming "
                f"expansion on an intersecting path."
            ),
            recommended_action="No evasive action required.",
        )

"""Unit tests for the collision decision engine and end-to-end synthetic scenarios."""

from __future__ import annotations

import numpy as np

from core.decision_engine import CollisionDecisionEngine, ThreatLevel
from core.lgmd_model import LGMDOutput
from core.looming_detector import LoomingEstimate
from simulation.test_scenarios import run_scenario_pipeline


def _dummy_lgmd(smoothed: float, whole_field: bool = False) -> LGMDOutput:
    zeros = np.zeros((10, 10), dtype=np.float32)
    return LGMDOutput(
        raw_activation=smoothed,
        smoothed_activation=smoothed,
        membrane_potential=smoothed,
        spike_detected=smoothed >= 0.55,
        mean_excitation=smoothed,
        mean_lateral_inhibition=0.0,
        ffi_value=0.0,
        whole_field_motion_detected=whole_field,
        suppressed_fraction=0.0,
        excitation_map=zeros,
        lateral_inhibition_map=zeros,
        post_inhibition_map=zeros,
    )


def test_decision_engine_levels() -> None:
    engine = CollisionDecisionEngine()

    safe = engine.evaluate(
        _dummy_lgmd(0.05),
        LoomingEstimate(0.05, 0.0, None, False, False, 0.0, 0.0, None, None),
    )
    assert safe.threat_level == ThreatLevel.SAFE

    warning = engine.evaluate(
        _dummy_lgmd(0.52),
        LoomingEstimate(0.35, 0.14, 2.5, True, True, 0.85, 0.65, (40, 30, 20, 20), (0.5, 0.5)),
    )
    assert warning.threat_level == ThreatLevel.WARNING

    critical = engine.evaluate(
        _dummy_lgmd(0.78),
        LoomingEstimate(0.50, 0.45, 1.1, True, True, 0.95, 0.90, (30, 20, 40, 40), (0.5, 0.5)),
    )
    assert critical.threat_level == ThreatLevel.CRITICAL

    ffi_veto = engine.evaluate(
        _dummy_lgmd(0.40, whole_field=True),
        LoomingEstimate(0.0, 0.0, None, False, False, 0.0, 0.0, None, None),
    )
    assert ffi_veto.threat_level == ThreatLevel.SAFE


def test_end_to_end_approaching_vs_camera_pan(tmp_path) -> None:
    app_res = run_scenario_pipeline("approaching_object", detector_mode="lgmd_full", duration_s=2.0, fps=20.0)
    cam_res = run_scenario_pipeline("camera_movement", detector_mode="lgmd_full", duration_s=2.0, fps=20.0)

    assert app_res.records_df["pred_threat"].sum() >= 5
    assert app_res.records_df["lgmd_activation"].max() > cam_res.records_df["lgmd_activation"].max()

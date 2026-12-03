"""Scenario test runner executing detection pipelines against synthetic ground truth."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import cv2
import pandas as pd

from core.decision_engine import CollisionDecisionEngine, DecisionThresholds, ThreatLevel
from core.lgmd_model import LGMDConfig, LGMDModel
from core.looming_detector import LoomingConfig, LoomingDetector
from core.preprocessing import FramePreprocessor, PreprocessingConfig
from evaluation.latency import ResourceMonitor
from simulation.generate_scenarios import GeneratedScenario, generate_scenario_video

DetectorMode = Literal["frame_diff", "lgmd_no_inhibition", "lgmd_full"]

DETECTOR_LABELS: Dict[str, str] = {
    "frame_diff": "A. Basic Frame-Difference Detector",
    "lgmd_no_inhibition": "B. LGMD-Inspired (No Inhibition)",
    "lgmd_full": "C. Complete LGMD-Inspired (With Inhibition)",
}


@dataclass
class ScenarioRunResult:
    """Complete execution trace and resource stats for a scenario run."""

    scenario: GeneratedScenario
    detector_mode: DetectorMode
    records_df: pd.DataFrame
    mean_latency_ms: float
    p95_latency_ms: float
    achieved_fps: float
    cpu_percent: float
    memory_mb: float
    detection_latency_s: Optional[float]  # Time from first GT threat to first predicted threat


def run_scenario_pipeline(
    scenario_id: str,
    detector_mode: DetectorMode = "lgmd_full",
    lgmd_config: Optional[LGMDConfig] = None,
    looming_config: Optional[LoomingConfig] = None,
    thresholds: Optional[DecisionThresholds] = None,
    duration_s: float = 3.0,
    fps: float = 25.0,
    scenario: Optional[GeneratedScenario] = None,
) -> ScenarioRunResult:
    """Run a synthetic scenario through the chosen detector configuration."""
    if scenario is None:
        scenario = generate_scenario_video(
            scenario_id=scenario_id,
            duration_s=duration_s,
            fps=fps,
        )

    preprocessor = FramePreprocessor(PreprocessingConfig())
    looming_detector = LoomingDetector(looming_config)
    decision_engine = CollisionDecisionEngine(thresholds)

    cfg = lgmd_config or LGMDConfig()
    if detector_mode == "lgmd_no_inhibition":
        cfg = LGMDConfig(
            excitation=cfg.excitation,
            ffi=cfg.ffi,
            lateral=cfg.lateral,
            enable_ffi=False,
            enable_lateral_inhibition=False,
            membrane_gain=cfg.membrane_gain,
            membrane_bias=cfg.membrane_bias,
            temporal_smoothing_alpha=cfg.temporal_smoothing_alpha,
            spike_threshold=cfg.spike_threshold,
        )
    elif detector_mode == "lgmd_full":
        cfg = LGMDConfig(
            excitation=cfg.excitation,
            ffi=cfg.ffi,
            lateral=cfg.lateral,
            enable_ffi=True,
            enable_lateral_inhibition=True,
            membrane_gain=cfg.membrane_gain,
            membrane_bias=cfg.membrane_bias,
            temporal_smoothing_alpha=cfg.temporal_smoothing_alpha,
            spike_threshold=cfg.spike_threshold,
        )

    lgmd = LGMDModel(cfg)

    cap = cv2.VideoCapture(str(scenario.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open generated video: {scenario.video_path}")

    monitor = ResourceMonitor()
    monitor.start()

    rows: List[dict] = []
    latencies_ms: List[float] = []
    first_gt_threat_t: Optional[float] = None
    first_pred_threat_t: Optional[float] = None

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_start = time.perf_counter()
            prep = preprocessor.process(frame)

            if detector_mode == "frame_diff":
                # Baseline A: simple mean temporal frame difference without biological inhibition
                raw_score = min(1.0, prep.mean_activity * 12.0)
                pred_threat = raw_score >= 0.35
                threat_level = ThreatLevel.WARNING if pred_threat else ThreatLevel.SAFE
                lgmd_act = raw_score
                raw_act = raw_score
                mean_exc = prep.mean_activity
                ffi_val = 0.0
                mean_lat = 0.0
                theta = 0.0
                theta_dot = 0.0
                ttc_s = None
                loom_conf = 0.0
                reason = (
                    "Baseline frame-difference exceeded activity threshold."
                    if pred_threat
                    else "Baseline frame-difference below threshold."
                )
            else:
                lgmd_out = lgmd.step(prep.on_channel, prep.off_channel)
                looming_out = looming_detector.update(
                    lgmd_out.post_inhibition_map,
                    fps=scenario.fps,
                    whole_field_motion=lgmd_out.whole_field_motion_detected,
                )
                decision = decision_engine.evaluate(lgmd_out, looming_out)

                pred_threat = decision.threat_level in (
                    ThreatLevel.MONITOR,
                    ThreatLevel.WARNING,
                    ThreatLevel.CRITICAL,
                )
                threat_level = decision.threat_level
                lgmd_act = lgmd_out.smoothed_activation
                raw_act = lgmd_out.raw_activation
                mean_exc = lgmd_out.mean_excitation
                ffi_val = lgmd_out.ffi_value
                mean_lat = lgmd_out.mean_lateral_inhibition
                theta = looming_out.angular_size_rad
                theta_dot = looming_out.expansion_rate_rad_s
                ttc_s = looming_out.ttc_seconds
                loom_conf = looming_out.looming_confidence
                reason = decision.reason

            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            latencies_ms.append(elapsed_ms)

            gt = (
                scenario.ground_truth[frame_idx]
                if frame_idx < len(scenario.ground_truth)
                else None
            )
            gt_threat = gt.is_threat if gt is not None else False
            timestamp_s = gt.timestamp_s if gt is not None else frame_idx / max(scenario.fps, 1.0)

            if gt_threat and first_gt_threat_t is None:
                first_gt_threat_t = timestamp_s
            if pred_threat and first_pred_threat_t is None and (not gt_threat or first_gt_threat_t is not None):
                if gt_threat:
                    first_pred_threat_t = timestamp_s

            rows.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp_s": round(timestamp_s, 3),
                    "gt_threat": gt_threat,
                    "pred_threat": pred_threat,
                    "threat_level": threat_level.value,
                    "lgmd_activation": round(lgmd_act, 4),
                    "raw_activation": round(raw_act, 4),
                    "mean_excitation": round(mean_exc, 4),
                    "ffi_value": round(ffi_val, 4),
                    "mean_lateral_inhibition": round(mean_lat, 4),
                    "angular_size_rad": round(theta, 4),
                    "expansion_rate_rad_s": round(theta_dot, 4),
                    "ttc_seconds": round(ttc_s, 3) if ttc_s is not None else None,
                    "true_ttc_s": round(gt.true_ttc_s, 3) if (gt and gt.true_ttc_s is not None) else None,
                    "looming_confidence": round(loom_conf, 4),
                    "frame_latency_ms": round(elapsed_ms, 3),
                    "reason": reason,
                }
            )
            frame_idx += 1
    finally:
        cap.release()

    res_stats = monitor.stop()
    df = pd.DataFrame(rows)

    if latencies_ms:
        import numpy as np

        mean_lat_ms = float(np.mean(latencies_ms))
        p95_lat_ms = float(np.percentile(latencies_ms, 95))
        achieved_fps = 1000.0 / max(mean_lat_ms, 1e-4)
    else:
        mean_lat_ms = 0.0
        p95_lat_ms = 0.0
        achieved_fps = 0.0

    det_latency = None
    if first_gt_threat_t is not None and first_pred_threat_t is not None:
        det_latency = max(0.0, first_pred_threat_t - first_gt_threat_t)

    return ScenarioRunResult(
        scenario=scenario,
        detector_mode=detector_mode,
        records_df=df,
        mean_latency_ms=mean_lat_ms,
        p95_latency_ms=p95_lat_ms,
        achieved_fps=achieved_fps,
        cpu_percent=res_stats.cpu_percent,
        memory_mb=res_stats.memory_mb,
        detection_latency_s=det_latency,
    )

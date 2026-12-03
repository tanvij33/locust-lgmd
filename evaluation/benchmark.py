"""Comparative benchmark comparing Frame-Difference, LGMD-No-Inhibition, and Full LGMD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from evaluation.metrics import compute_classification_metrics
from simulation.generate_scenarios import SCENARIOS, GeneratedScenario, generate_scenario_video
from simulation.test_scenarios import DETECTOR_LABELS, DetectorMode, run_scenario_pipeline


@dataclass
class BenchmarkResults:
    """Aggregated and per-scenario benchmark tables."""

    summary_df: pd.DataFrame
    per_scenario_df: pd.DataFrame


def run_benchmark_suite(
    scenario_ids: Optional[List[str]] = None,
    duration_s: float = 2.5,
    fps: float = 25.0,
) -> BenchmarkResults:
    """Execute all three detector configurations across selected synthetic scenarios.

    All metrics are measured directly from executing the algorithms on generated
    OpenCV synthetic videos (no hardcoded or illustrative numbers).
    """
    selected_ids = scenario_ids or list(SCENARIOS.keys())
    modes: List[DetectorMode] = ["frame_diff", "lgmd_no_inhibition", "lgmd_full"]

    # Generate each scenario once so all 3 detectors are tested on identical pixels
    generated_cache: Dict[str, GeneratedScenario] = {
        sid: generate_scenario_video(sid, duration_s=duration_s, fps=fps)
        for sid in selected_ids
    }

    per_scenario_rows: List[dict] = []
    summary_rows: List[dict] = []

    for mode in modes:
        all_gt: List[bool] = []
        all_pred: List[bool] = []
        latencies: List[float] = []
        fps_list: List[float] = []
        cpu_list: List[float] = []
        mem_list: List[float] = []
        det_latencies: List[float] = []

        for sid in selected_ids:
            run_res = run_scenario_pipeline(
                scenario_id=sid,
                detector_mode=mode,
                scenario=generated_cache[sid],
            )
            df = run_res.records_df
            m = compute_classification_metrics(df["gt_threat"], df["pred_threat"])

            all_gt.extend(df["gt_threat"].tolist())
            all_pred.extend(df["pred_threat"].tolist())
            latencies.append(run_res.mean_latency_ms)
            fps_list.append(run_res.achieved_fps)
            cpu_list.append(run_res.cpu_percent)
            mem_list.append(run_res.memory_mb)
            if run_res.detection_latency_s is not None:
                det_latencies.append(run_res.detection_latency_s)

            per_scenario_rows.append(
                {
                    "Algorithm": DETECTOR_LABELS[mode],
                    "Scenario": SCENARIOS[sid].display_name,
                    "Expected Threat": SCENARIOS[sid].expected_threat,
                    "Accuracy": m.accuracy,
                    "Precision": m.precision,
                    "Recall": m.recall,
                    "FPR": m.false_positive_rate,
                    "FNR": m.false_negative_rate,
                    "Mean Latency (ms)": round(run_res.mean_latency_ms, 2),
                    "FPS": round(run_res.achieved_fps, 1),
                    "Detection Latency (s)": (
                        round(run_res.detection_latency_s, 3)
                        if run_res.detection_latency_s is not None
                        else None
                    ),
                }
            )

        overall_m = compute_classification_metrics(all_gt, all_pred)
        summary_rows.append(
            {
                "Configuration": DETECTOR_LABELS[mode],
                "Accuracy": overall_m.accuracy,
                "Precision": overall_m.precision,
                "Recall": overall_m.recall,
                "F1 Score": overall_m.f1_score,
                "FPR": overall_m.false_positive_rate,
                "FNR": overall_m.false_negative_rate,
                "Avg Frame Latency (ms)": round(float(np.mean(latencies)), 2),
                "Avg FPS": round(float(np.mean(fps_list)), 1),
                "Avg CPU (%)": round(float(np.mean(cpu_list)), 1),
                "Memory (MB)": round(float(np.mean(mem_list)), 1),
                "Mean Detection Latency (s)": (
                    round(float(np.mean(det_latencies)), 3) if det_latencies else None
                ),
            }
        )

    return BenchmarkResults(
        summary_df=pd.DataFrame(summary_rows),
        per_scenario_df=pd.DataFrame(per_scenario_rows),
    )

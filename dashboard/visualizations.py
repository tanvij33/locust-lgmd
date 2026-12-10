"""Plotly charts and OpenCV visual overlays for the LOCUST LGMD dashboard."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.decision_engine import ThreatLevel
from core.looming_detector import LoomingEstimate

THREAT_COLORS = {
    ThreatLevel.SAFE.value: "#34D399",
    ThreatLevel.MONITOR.value: "#FBBF24",
    ThreatLevel.WARNING.value: "#FB923C",
    ThreatLevel.CRITICAL.value: "#F87171",
}

PLOTLY_LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(15, 26, 20, 0.0)",
    plot_bgcolor="rgba(13, 24, 18, 0.72)",
    font=dict(family="Inter, system-ui, sans-serif", color="#E2ECE6", size=12),
    margin=dict(l=48, r=20, t=55, b=78),
)


def render_annotated_original(
    frame_bgr: np.ndarray,
    looming: Optional[LoomingEstimate],
    threat_level: ThreatLevel,
    proc_size: tuple[int, int] = (160, 120),
) -> np.ndarray:
    """Overlay looming bounding box, path vector, and TTC HUD onto original frame."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    pw, ph = proc_size
    sx, sy = w / max(pw, 1), h / max(ph, 1)

    color_hex = THREAT_COLORS.get(threat_level.value, "#38BDF8")
    # Convert hex to BGR
    r_c = int(color_hex[1:3], 16)
    g_c = int(color_hex[3:5], 16)
    b_c = int(color_hex[5:7], 16)
    bgr_color = (b_c, g_c, r_c)

    # Central observer collision corridor reticle
    cx_img, cy_img = w // 2, h // 2
    cv2.circle(vis, (cx_img, cy_img), int(min(w, h) * 0.25), (100, 140, 180), 1, cv2.LINE_AA)
    cv2.drawMarker(vis, (cx_img, cy_img), (0, 229, 255), cv2.MARKER_CROSS, 12, 1)

    if looming is not None and looming.dominant_bbox is not None:
        bx, by, bw, bh = looming.dominant_bbox
        x1, y1 = int(bx * sx), int(by * sy)
        x2, y2 = int((bx + bw) * sx), int((by + bh) * sy)
        cv2.rectangle(vis, (x1, y1), (x2, y2), bgr_color, 2)

        ttc_txt = f"TTC: {looming.ttc_seconds:.2f}s" if looming.ttc_seconds is not None else "TTC: --"
        label = f"{threat_level.value} | {ttc_txt}"
        cv2.putText(
            vis,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            bgr_color,
            1,
            cv2.LINE_AA,
        )
    return vis


def render_heatmap_rgb(field_2d: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Convert a 2D float32 map in [0, 1] to an RGB image for Streamlit display."""
    norm = np.clip(field_2d * 3.0, 0.0, 1.0)
    u8 = (norm * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, colormap)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def plot_activation_timeline(df: pd.DataFrame) -> go.Figure:
    """Plot LGMD smoothed activation, excitation, and FFI over time."""
    fig = go.Figure()
    if df.empty:
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="LGMD Activation Over Time")
        return fig

    x = df["timestamp_s"] if "timestamp_s" in df else df.index
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["lgmd_activation"],
            name="LGMD Activation (Smoothed)",
            mode="lines",
            line=dict(color="#34D399", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(52, 211, 153, 0.14)",
        )
    )
    if "mean_excitation" in df:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["mean_excitation"],
                name="Mean Excitation",
                mode="lines",
                line=dict(color="#6EE7B7", width=1.5, dash="dot"),
            )
        )
    if "ffi_value" in df:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["ffi_value"],
                name="Feed-Forward Inhibition",
                mode="lines",
                line=dict(color="#FBBF24", width=1.5, dash="dash"),
            )
        )

    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="LGMD Neural Activation & Inhibition Over Time",
        xaxis_title="Time (s)",
        yaxis_title="Normalized Activity",
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def plot_ttc_timeline(df: pd.DataFrame) -> go.Figure:
    """Plot estimated Time-to-Contact (tau) vs ground-truth TTC when available."""
    fig = go.Figure()
    if df.empty:
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Estimated Time-to-Contact (TTC)")
        return fig

    x = df["timestamp_s"] if "timestamp_s" in df else df.index
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["ttc_seconds"],
            name="Estimated TTC (s)",
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#FB923C", width=2.2),
            connectgaps=False,
        )
    )
    if "true_ttc_s" in df and df["true_ttc_s"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["true_ttc_s"],
                name="Analytical Ground-Truth TTC (s)",
                mode="lines",
                line=dict(color="#10B981", width=2, dash="dash"),
            )
        )

    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="Time-to-Contact (τ = θ / θ̇) Estimation",
        xaxis_title="Time (s)",
        yaxis_title="TTC (seconds)",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def plot_latency_timeline(df: pd.DataFrame) -> go.Figure:
    """Plot per-frame processing latency in milliseconds."""
    fig = go.Figure()
    if df.empty or "frame_latency_ms" not in df:
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Frame Processing Latency")
        return fig

    x = df["timestamp_s"] if "timestamp_s" in df else df.index
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["frame_latency_ms"],
            name="Latency (ms)",
            mode="lines",
            line=dict(color="#38BDF8", width=2),
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="Per-Frame Processing Latency (ms)",
        xaxis_title="Time (s)",
        yaxis_title="Latency (ms)",
    )
    return fig


def plot_algorithm_comparison(summary_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, and FPR across algorithms."""
    fig = go.Figure()
    if summary_df.empty:
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Algorithm Comparison")
        return fig

    metrics = [
        ("Accuracy", "#34D399"),
        ("Precision", "#FBBF24"),
        ("Recall", "#6EE7B7"),
        ("FPR", "#F87171"),
    ]
    for col, color in metrics:
        fig.add_trace(
            go.Bar(
                name=col,
                x=summary_df["Configuration"],
                y=summary_df[col],
                marker_color=color,
            )
        )

    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        barmode="group",
        title="Measured Benchmark: Frame-Diff vs LGMD (No Inhibition) vs Complete LGMD",
        yaxis_title="Score [0 - 1]",
        yaxis=dict(range=[0, 1.08]),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig

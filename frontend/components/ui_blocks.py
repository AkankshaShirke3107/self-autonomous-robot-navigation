"""Reusable UI panels, camera renderer, telemetry tiles, and Plotly figures."""

from html import escape
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from frontend.components.shell import status_pill_html
from frontend.services.backend_service import format_utc
from python.system.controller import SystemCycleResult


def render_data_table(headers: List[str], rows: List[List[Any]]) -> None:
    """Render a clean tabular-numeral engineering HTML table without PyArrow."""
    th_html = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    tr_parts = []
    for row in rows:
        tds = "".join(f"<td>{escape(str(cell if cell is not None else '—'))}</td>" for cell in row)
        tr_parts.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div class="eng-table-wrap"><table class="eng-table"><thead><tr>{th_html}</tr></thead>'
        f'<tbody>{"".join(tr_parts)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def render_camera_panel(result: SystemCycleResult, *, large: bool = True) -> None:
    """Render actual BGR->RGB webcam/simulated frame or honest empty state."""
    sr = result.sensor_reading
    vis = result.assessment.visual
    ts_str = format_utc(vis.timestamp)

    st.markdown(
        f"""
        <div class="panel-header">
          <span class="panel-title">Forward Visual Feed ({escape(sr.camera_source.upper())})</span>
          <span>{status_pill_html(vis.status)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if sr.camera_valid and sr.camera_frame is not None and vis.valid:
        rgb = cv2.cvtColor(sr.camera_frame, cv2.COLOR_BGR2RGB)
        caption = (
            f"Simulated Camera Feed | Brightness: {vis.mean_brightness:.1f} | "
            f"Contrast: {vis.contrast_std:.1f} | Clarity: {vis.clarity_score:.1f}"
            if sr.is_simulated
            else f"Live Camera Feed | Captured: {ts_str}"
        )
        st.image(rgb, caption=caption, width="stretch")
    else:
        st.markdown(
            """
            <div class="camera-empty">
              <strong>Camera Frame Unavailable / Invalid</strong>
              No valid visual observation was received for this inspection cycle.<br/>
              Under Stage 7.1 safety rules, all vehicle movement is disabled until a valid frame is restored.
            </div>
            """,
            unsafe_allow_html=True,
        )

    avail = "Available (Simulated)" if (sr.camera_valid and sr.is_simulated) else ("Available" if sr.camera_valid else "Unavailable")
    st.markdown(
        f"""
        <div style="margin-top:0.55rem;">
          <div class="kv-row"><span class="kv-label">Camera Availability</span><span class="kv-value">{escape(avail)}</span></div>
          <div class="kv-row"><span class="kv-label">Frame Validity</span><span class="kv-value">{'Valid' if vis.valid else 'Invalid'}</span></div>
          <div class="kv-row"><span class="kv-label">Illumination State</span><span class="kv-value">{'Low-Light / Poor' if vis.is_low_light else 'Adequate'}</span></div>
          <div class="kv-row"><span class="kv-label">Capture Timestamp</span><span class="kv-value num-mono">{escape(ts_str)}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_edge_density_chart(result: SystemCycleResult) -> go.Figure:
    """Create a restrained engineering bar chart for sector edge densities."""
    vis = result.assessment.visual
    sectors = ["Left Sector", "Center Sector", "Right Sector"]
    values = (
        [vis.edge_density_left, vis.edge_density_center, vis.edge_density_right]
        if vis.valid
        else [0.0, 0.0, 0.0]
    )
    colors = ["#24476B", "#17365D", "#24476B"]
    fig = go.Figure(
        data=[
            go.Bar(
                x=sectors,
                y=values,
                marker_color=colors,
                text=[f"{v:.3f}" for v in values],
                textposition="outside",
                width=0.45,
            )
        ]
    )
    fig.update_layout(
        title=dict(text="OpenCV Sector Edge Density (Visual Feature Heuristic)", font=dict(size=13, color="#17365D")),
        height=245,
        margin=dict(l=18, r=18, t=38, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFBFD",
        yaxis=dict(range=[0, max(0.25, max(values) * 1.25)], title="Edge Fraction", gridcolor="#E1E6ED"),
        xaxis=dict(gridcolor="#E1E6ED"),
        font=dict(family="Inter, sans-serif", size=11, color="#172B4D"),
        showlegend=False,
    )
    return fig


def build_telemetry_trend_chart(rows: List[Dict[str, Any]]) -> go.Figure:
    """Create a multi-cycle forward ultrasonic distance & caution threshold chart."""
    cycles = [r["cycle"] for r in rows]
    distances = [r["distance_cm"] for r in rows]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cycles,
            y=distances,
            mode="lines+markers",
            name="Forward Ultrasonic (cm)",
            line=dict(color="#17365D", width=2.2),
            marker=dict(size=6, color="#17365D"),
            connectgaps=False,
        )
    )
    if cycles:
        fig.add_hline(y=20.0, line_dash="dot", line_color="#9E2A2B", annotation_text="Emergency Stop (20 cm)")
        fig.add_hline(y=35.0, line_dash="dash", line_color="#B54708", annotation_text="Obstacle Stop (35 cm)")
        fig.add_hline(y=55.0, line_dash="dash", line_color="#9A6700", annotation_text="Low-Light Caution (55 cm)")

    fig.update_layout(
        title=dict(text="Recent Forward Ultrasonic Clearance History (cm)", font=dict(size=13, color="#17365D")),
        height=265,
        margin=dict(l=18, r=18, t=38, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFBFD",
        xaxis=dict(title="Recorded Cycle Index", dtick=1, gridcolor="#E1E6ED"),
        yaxis=dict(title="Distance (cm)", range=[0, 220], gridcolor="#E1E6ED"),
        font=dict(family="Inter, sans-serif", size=11, color="#172B4D"),
        showlegend=False,
    )
    return fig

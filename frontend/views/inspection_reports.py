"""Page 4: Inspection Reports — review Stage 6 history records, preview, and download."""

from html import escape
import json
import streamlit as st

from frontend.components.shell import status_pill_html
from frontend.components.ui_blocks import render_data_table
from frontend.services.backend_service import (
    get_latest_cycle,
    load_persisted_history,
)
from python.inspection.history_store import InspectionHistoryStore
from python.inspection.assessment_engine import PERMANENT_LIMITATION_STATEMENT


def render() -> None:
    session_reports = dict(st.session_state.get("reports_by_id", {}))
    disk_records, corrupted, err_msg = load_persisted_history()

    if corrupted and err_msg:
        st.warning(f"Persisted inspection history notice: {err_msg}")

    # Combine session records (newest first) + persisted JSON history without duplicating IDs
    combined_records = []
    seen_ids = set()
    for rpt in reversed(list(session_reports.values())):
        if rpt.report_id not in seen_ids:
            rec = InspectionHistoryStore.report_to_record(rpt)
            rec["_origin"] = "Current Session"
            combined_records.append(rec)
            seen_ids.add(rpt.report_id)
    for rec in reversed(disk_records):
        rid = rec.get("report_id")
        if rid and rid not in seen_ids:
            copy_rec = dict(rec)
            copy_rec["_origin"] = "Saved History JSON"
            combined_records.append(copy_rec)
            seen_ids.add(rid)

    if not combined_records:
        st.info("No inspection reports recorded yet.")
        return

    with st.container(border=True):
        st.markdown(
            """
            <div class="panel-header">
              <span class="panel-title">Inspection History</span>
              <span class="panel-meta">Backed by Stage 6 InspectionReportGenerator & InspectionHistoryStore</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        statuses = sorted({str(r.get("overall_status", "UNKNOWN")) for r in combined_records})
        col_f1, col_f2 = st.columns([1.0, 2.0])
        with col_f1:
            status_filter = st.multiselect("Filter by Status", options=statuses, default=statuses)
        filtered = [r for r in combined_records if r.get("overall_status") in status_filter]

        if not filtered:
            st.info("No inspection reports match the active filter.")
            return

        labels = [
            f"{r['report_id']} | {r.get('timestamp_iso', '')} | {r.get('overall_status', '')}"
            for r in filtered
        ]
        with col_f2:
            chosen_idx = st.selectbox(
                "Select Report to Inspect",
                options=range(len(filtered)),
                format_func=lambda idx: labels[idx],
            )
        selected_rec = filtered[chosen_idx]
        selected_id = selected_rec["report_id"]

        render_data_table(
            ["Report ID", "Timestamp", "Origin", "Status", "Forward (cm)", "Obj Temp (C)", "Warnings"],
            [
                [
                    r.get("report_id"),
                    r.get("timestamp_iso"),
                    r.get("_origin"),
                    r.get("overall_status"),
                    r.get("sensor_readings", {}).get("forward_distance_cm"),
                    r.get("sensor_readings", {}).get("object_temp_c"),
                    len(r.get("warnings", [])),
                ]
                for r in filtered
            ],
        )

    # Full report preview & download
    full_report = session_reports.get(selected_id)
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="panel-header">
              <span class="panel-title">Report Detail: <span class="num-mono">{escape(selected_id)}</span></span>
              <span>{status_pill_html(str(selected_rec.get('overall_status', 'INSUFFICIENT DATA')))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if full_report is not None:
            rel = full_report.uncertainty_and_missing
            sv = full_report.sensor_validity
            c_left, c_right = st.columns(2, gap="medium")
            with c_left:
                st.markdown("**Reliability & Data Availability**")
                st.markdown(
                    f"""
                    <div class="kv-row"><span class="kv-label">Overall Certainty</span><span class="kv-value">{escape(str(rel.get('overall_certainty')))}</span></div>
                    <div class="kv-row"><span class="kv-label">Camera Valid</span><span class="kv-value">{'Yes' if sv.get('camera_valid') else 'No'}</span></div>
                    <div class="kv-row"><span class="kv-label">Ultrasonic Valid</span><span class="kv-value">{'Yes' if sv.get('ultrasonic_valid') else 'No'}</span></div>
                    <div class="kv-row"><span class="kv-label">Thermal Valid</span><span class="kv-value">{'Yes' if sv.get('thermal_valid') else 'No'}</span></div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_right:
                st.markdown("**Findings & Warnings**")
                if full_report.warnings:
                    for w_msg in full_report.warnings:
                        st.markdown(f"- {w_msg}")
                else:
                    st.markdown("- No active sensor warnings recorded.")
                st.markdown(f"**Recommendation:** {full_report.recommendation}")

            text_payload = full_report.to_text()
            json_payload = full_report.to_json()
        else:
            st.markdown(f"**Recommendation:** {selected_rec.get('recommendation', 'Unavailable')}")
            st.markdown(f"**Unavailable Sensors:** {', '.join(selected_rec.get('unavailable_sensors', [])) or 'None'}")
            clean_rec = {k: v for k, v in selected_rec.items() if k != "_origin"}
            json_payload = json.dumps(clean_rec, indent=2)
            text_payload = (
                f"INSPECTION REPORT SUMMARY\n"
                f"Report ID: {selected_id}\n"
                f"Timestamp: {selected_rec.get('timestamp_iso')}\n"
                f"Status: {selected_rec.get('overall_status')}\n"
                f"Recommendation: {selected_rec.get('recommendation')}\n\n"
                f"Limitations:\n- {PERMANENT_LIMITATION_STATEMENT}\n"
            )

        with st.expander("Formatted Report Text Preview", expanded=True):
            st.code(text_payload, language="text")

        dl1, dl2, _ = st.columns([1.0, 1.0, 2.0])
        with dl1:
            st.download_button(
                "Download JSON Report",
                data=json_payload,
                file_name=f"{selected_id}.json",
                mime="application/json",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "Download Text Report",
                data=text_payload,
                file_name=f"{selected_id}.txt",
                mime="text/plain",
                width="stretch",
            )

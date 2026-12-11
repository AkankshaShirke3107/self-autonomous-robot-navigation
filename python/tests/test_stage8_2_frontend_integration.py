"""Stage 8.2 frontend integration, session-state, and acceptance tests."""

import json
from pathlib import Path
import tempfile
import unittest
from streamlit.testing.v1 import AppTest

from python.config.settings import InspectionConfig
from python.inspection.history_store import InspectionHistoryStore

_APP_PATH = str(Path(__file__).resolve().parents[2] / "frontend" / "app.py")


class TestStage82FrontendIntegration(unittest.TestCase):
    """Verify Stage 8.1 Streamlit frontend against Stage 1-7.2 backend contracts."""

    @staticmethod
    def _all_text(at: AppTest) -> str:
        parts = [m.value for m in at.get("markdown") if getattr(m, "value", None)]
        return "\n".join(parts)

    def test_phase_b_all_five_pages_and_downloads(self) -> None:
        at = AppTest.from_file(_APP_PATH, default_timeout=25)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["cycle_history"]), 1)

        # Page 1: Overview traces backend latest cycle
        latest = at.session_state["cycle_history"][0]
        overview_md = self._all_text(at)
        self.assertIn("SIMULATION MODE", overview_md)
        self.assertIn(latest.assessment.overall_status, overview_md)
        self.assertIn(latest.controller_label, overview_md)
        self.assertIn(latest.requested_action_name, overview_md)
        self.assertIn(latest.executed_action_name, overview_md)
        self.assertNotIn("Mine Safe", overview_md)

        # Navigate across all remaining 4 pages without extra cycle acquisition
        for page_title in (
            "Live Monitoring",
            "Navigation & Safety",
            "Inspection Reports",
            "System Information",
        ):
            at.sidebar.radio[0].set_value(page_title).run()
            self.assertFalse(at.exception, f"Unhandled exception on {page_title}")
            txt = self._all_text(at)
            self.assertNotIn("Mine Safe", txt)

            if page_title == "Inspection Reports":
                dls = at.get("download_button")
                self.assertEqual(len(dls), 2)
                labels = {b.proto.label for b in dls}
                self.assertEqual(labels, {"Download JSON Report", "Download Text Report"})
                code_blocks = "\n".join(c.value for c in at.get("code"))
                self.assertIn("INSPECTION REPORT", code_blocks)
                self.assertIn(latest.report.report_id, code_blocks)
                parsed = json.loads(latest.report.to_json())
                self.assertEqual(parsed["report_id"], latest.report.report_id)
            elif page_title == "System Information":
                self.assertIn("DISABLED", txt)
                self.assertIn("DISARMED", txt)
                self.assertIn("methane", txt.lower())
                self.assertIn("thermal imaging camera", txt.lower())

        # Phase C check: navigation across all 5 pages never added duplicate cycles or reports
        self.assertEqual(len(at.session_state["cycle_history"]), 1)
        self.assertEqual(len(at.session_state["reports_by_id"]), 1)

    def test_phase_b_empty_and_corrupt_history_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            hist_file = Path(tmpdir) / "corrupt_history.json"
            hist_file.write_text("{not valid json", encoding="utf-8")
            corrupt_store = InspectionHistoryStore(str(hist_file))
            res = corrupt_store.load()
            self.assertTrue(res.corrupted)
            self.assertEqual(res.records, [])
            self.assertIsNotNone(res.error_message)

            empty_store = InspectionHistoryStore(str(Path(tmpdir) / "missing.json"))
            empty_res = empty_store.load()
            self.assertFalse(empty_res.corrupted)
            self.assertEqual(empty_res.records, [])

    def test_phase_c_session_state_controllers_and_source_isolation(self) -> None:
        at = AppTest.from_file(_APP_PATH, default_timeout=25)
        at.run()
        self.assertEqual(len(at.session_state["cycle_history"]), 1)

        # Switch to Deterministic Scenarios + PPO and acquire 1 cycle
        at.sidebar.selectbox(key="controller_mode").set_value("ppo").run()
        at.sidebar.selectbox(key="feed_source").set_value("Deterministic Scenarios").run()
        at.sidebar.selectbox(key="selected_scenario").set_value(
            "Stage 7 · 3_forward_obstacle"
        ).run()
        at.sidebar.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["cycle_history"]), 2)
        self.assertEqual(at.session_state["override_count"], 1)

        # Navigation & Safety shows requested TURN_LEFT vs executed STOP clearly
        at.sidebar.radio[0].set_value("Navigation & Safety").run()
        nav_md = self._all_text(at)
        self.assertIn("TURN_LEFT", nav_md)
        self.assertIn("STOP", nav_md)
        self.assertIn("Blocked Action Notice", nav_md)

        # Switch back to Overview does NOT run another cycle or duplicate overrides
        at.sidebar.radio[0].set_value("Overview").run()
        self.assertEqual(len(at.session_state["cycle_history"]), 2)
        self.assertEqual(at.session_state["override_count"], 1)

    def test_phase_d_acceptance_scenarios_match_backend(self) -> None:
        at = AppTest.from_file(_APP_PATH, default_timeout=30)
        at.run()
        at.sidebar.selectbox(key="feed_source").set_value("Deterministic Scenarios").run()

        # Verify representative acceptance scenarios via PPO & Rule-Based controllers
        checks = [
            # (controller, scenario_key, expected_status, expected_reliability, expected_req, expected_exec)
            ("rule_based", "Stage 7 · 1_normal_tunnel", "NORMAL OBSERVATIONS", "KNOWN", "MOVE_FORWARD", "MOVE_FORWARD"),
            ("ppo", "Stage 7 · 3_forward_obstacle", "WARNING", "KNOWN", "TURN_LEFT", "STOP"),
            ("rule_based", "Stage 7 · 4_very_close_obstacle", "CRITICAL", "KNOWN", "STOP", "STOP"),
            ("rule_based", "Stage 7 · 2_low_light_tunnel", "CAUTION", "UNCERTAIN", "MOVE_FORWARD", "MOVE_FORWARD"),
            ("ppo", "Stage 7.2 · 7_2_04_poor_light_insufficient_clearance", "CAUTION", "UNCERTAIN", "TURN_LEFT", "STOP"),
            ("ppo", "Stage 7 · 6_invalid_camera_frame", "CAUTION", "UNCERTAIN", "MOVE_FORWARD", "STOP"),
            ("rule_based", "Stage 7 · 5_missing_ultrasonic", "INSUFFICIENT DATA", "UNKNOWN", "STOP", "STOP"),
            ("ppo", "Stage 7 · 8_stale_sensor_data", "INSUFFICIENT DATA", "UNKNOWN", "MOVE_FORWARD", "STOP"),
            ("rule_based", "Stage 7.2 · 7_2_08_communication_loss", "INSUFFICIENT DATA", "UNKNOWN", "STOP", "STOP"),
            ("rule_based", "Stage 7 · emergency_stop_active", "CRITICAL", "KNOWN", "MOVE_FORWARD", "STOP"),
            ("ppo", "Stage 7 · emergency_stop_active", "CRITICAL", "KNOWN", "MOVE_FORWARD", "STOP"),
        ]

        for ctrl, sc_key, exp_status, exp_rel, exp_req, exp_exec in checks:
            at.sidebar.selectbox(key="controller_mode").set_value(ctrl).run()
            at.sidebar.selectbox(key="selected_scenario").set_value(sc_key).run()
            at.sidebar.button[0].click().run()
            self.assertFalse(at.exception, f"Exception on {ctrl} + {sc_key}")

            res = at.session_state["cycle_history"][0]
            self.assertEqual(res.assessment.overall_status, exp_status, sc_key)
            self.assertEqual(res.assessment.reliability.overall_certainty, exp_rel, sc_key)
            self.assertEqual(res.requested_action_name, exp_req, sc_key)
            self.assertEqual(res.executed_action_name, exp_exec, sc_key)

        # Verify Live Monitoring displays camera empty state after invalid camera scenario
        at.sidebar.selectbox(key="selected_scenario").set_value(
            "Stage 7 · 6_invalid_camera_frame"
        ).run()
        at.sidebar.button[0].click().run()
        at.sidebar.radio[0].set_value("Live Monitoring").run()
        self.assertIn("Camera Frame Unavailable / Invalid", self._all_text(at))


if __name__ == "__main__":
    unittest.main()

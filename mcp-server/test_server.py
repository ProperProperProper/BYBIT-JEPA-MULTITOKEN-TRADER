import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import server


class ServerTests(unittest.TestCase):
    def test_tools_are_typed_and_safe(self):
        names = {tool["name"] for tool in server.tool_definitions()}
        self.assertIn("start_paper_session", names)
        self.assertIn("start_backtest", names)
        self.assertIn("read_logs", names)
        self.assertNotIn("exec", names)
        self.assertNotIn("submit_order", names)

    def test_paths_cannot_escape_workspace(self):
        with self.assertRaises(ValueError):
            server._safe_relative(server.BACKTESTER, "../../etc/passwd")

    def test_job_metadata_and_log_are_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            class FakeProcess:
                pid = 12345

            with patch.object(server, "JOBS_DIR", Path(directory)), patch.object(server.subprocess, "Popen", return_value=FakeProcess()):
                job = server._start_job("test", ["fixed-binary"], server.ROOT)
                self.assertTrue(Path(directory, f"{job['job_id']}.json").is_file())
                self.assertTrue(Path(job["log_file"]).is_file())

    def test_live_status_is_disabled(self):
        result = server.handle_tool("live_trading_status", {})
        self.assertIn("no credentials", result["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.compare_topic_kv_snapkv import resolve_archived_path


class ResolveArchivedPathTest(unittest.TestCase):
    def test_existing_recorded_path_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.txt"
            path.write_text("prompt", encoding="utf-8")
            self.assertEqual(resolve_archived_path(path, Path(tmp)), path)

    def test_remote_path_falls_back_to_pulled_task_directory(self) -> None:
        task_dir = Path("pulled") / "qasper"
        resolved = resolve_archived_path(
            "/share/home/user/run/qasper/sample000_prompt.txt", task_dir
        )
        self.assertEqual(resolved, task_dir / "sample000_prompt.txt")


if __name__ == "__main__":
    unittest.main()

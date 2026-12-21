"""Protect previously generated models and logs from accidental overwrites."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scratch.train import check_output_directory
from scripts.train_lora import ensure_fresh_output


class TrainingSafetyTests(unittest.TestCase):
    def test_lora_refuses_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            sentinel = output / "weights.safetensors"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ensure_fresh_output(output, root / "new.log")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_scratch_rejects_resuming_behind_newer_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            older = output / "checkpoint-001000.pt"
            newer = output / "checkpoint-002000.pt"
            older.touch()
            newer.touch()
            with self.assertRaises(ValueError):
                check_output_directory(output, older, 1000)
            self.assertTrue(newer.exists())


if __name__ == "__main__":
    unittest.main()

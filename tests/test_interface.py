"""Tests for user-facing prompt validation and stale-input protection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import gradio as gr

from app import generate_image, prepare_prompt, switch_mode
from backend import MODE_BASE, MODE_SCRATCH, MODE_VECTOR, LocalImageEngine


class InterfaceTests(unittest.TestCase):
    def test_prepare_scratch_preserves_validated_condition(self) -> None:
        prompt, snapshot, _ = prepare_prompt(MODE_SCRATCH, "綠色 三角形 左側留白", "中文")
        self.assertEqual(prompt, "綠色 三角形 左側留白")
        self.assertEqual(snapshot["mode"], MODE_SCRATCH)

    def test_prepare_object_prompt(self) -> None:
        prompt, _, _ = prepare_prompt(MODE_SCRATCH, "藍色 咖啡杯 右側留白", "中文")
        self.assertEqual(prompt, "藍色 杯子 右側留白")

    def test_vector_mode_prepares_prompt_and_shows_svg_control(self) -> None:
        prompt, snapshot, _ = prepare_prompt(MODE_VECTOR, "紫色 燈泡 右側留白", "中文")
        self.assertEqual(prompt, "紫色 燈泡 右側留白")
        self.assertEqual(snapshot["mode"], MODE_VECTOR)
        self.assertTrue(switch_mode(MODE_VECTOR)[12]["visible"])
        self.assertFalse(switch_mode(MODE_VECTOR)[10]["visible"])
        self.assertFalse(switch_mode(MODE_SCRATCH)[12]["visible"])
        self.assertTrue(switch_mode(MODE_SCRATCH)[10]["visible"])

    def test_changed_input_cannot_reuse_old_prepared_prompt(self) -> None:
        old = {"mode": MODE_SCRATCH, "original": "藍色 圓形 右側留白", "language": "中文"}
        with self.assertRaises(gr.Error):
            generate_image(MODE_SCRATCH, "綠色 三角形 左側留白", "中文", "藍色 圓形 右側留白", old,
                           False, 42, 30, 1.0, "方形 512 × 512")

    def test_mode_change_clears_prior_output(self) -> None:
        result = switch_mode(MODE_BASE)
        self.assertEqual(result[6], "尚未生成圖片。")
        self.assertIsNone(result[7])
        self.assertEqual(result[8], [])

    def test_missing_models_fail_without_downloading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = LocalImageEngine(Path(directory))
            with self.assertRaises(FileNotFoundError):
                engine._load_pipeline(with_lora=False)

    def test_object_checkpoint_is_preferred_without_deleting_older_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_dir = root / "models/scratch/coarse"
            new_dir = root / "models/scratch/objects"
            old_dir.mkdir(parents=True)
            new_dir.mkdir(parents=True)
            old_checkpoint = old_dir / "checkpoint-010000.pt"
            new_checkpoint = new_dir / "checkpoint-012000.pt"
            old_checkpoint.touch()
            new_checkpoint.touch()
            self.assertEqual(LocalImageEngine(root)._scratch_file(), new_checkpoint)
            self.assertTrue(old_checkpoint.exists())


if __name__ == "__main__":
    unittest.main()

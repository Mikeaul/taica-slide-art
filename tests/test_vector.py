"""Behavioral tests for vector prompts, training data, model, and renderer."""

from __future__ import annotations

import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch

from scripts.create_vector_dataset import make_sample
from vector_art.inference import generate, load_model
from vector_art.model import VectorGenerator
from vector_art.prompts import normalize_prompt
from vector_art.render import render_png, render_svg


class VectorPromptTests(unittest.TestCase):
    def test_supported_and_default_conditions(self) -> None:
        self.assertEqual(normalize_prompt("請生成一個紫色相機、右側留白的圖示"), "紫色 相機 右側留白")
        self.assertEqual(normalize_prompt("盆栽植物"), "藍色 盆栽 均衡分布")

    def test_unsupported_or_multiple_objects_are_rejected(self) -> None:
        for prompt in ("藍色 貓咪 右側留白", "相機和書本", "藍色紅色 相機"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                normalize_prompt(prompt)

    def test_data_samples_are_deterministic_and_bounded(self) -> None:
        first = make_sample("燈泡", 42)
        second = make_sample("燈泡", 42)
        self.assertTrue(np.array_equal(first["coords"], second["coords"]))
        self.assertTrue(np.all((first["coords"] >= 0) & (first["coords"] <= 1)))


class VectorModelTests(unittest.TestCase):
    def test_model_supports_forward_and_backward(self) -> None:
        model = VectorGenerator(hidden=32, embedding=8)
        output = model(torch.tensor([0, 7]), torch.zeros(2, 3))
        self.assertEqual(tuple(output["coords"].shape), (2, 24, 8))
        loss = output["coords"].square().mean() + output["kind"].square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.subject_embedding.weight.grad)

    def test_svg_is_valid_and_png_has_real_transparency(self) -> None:
        shapes = [{"type": "ellipse", "points": [.2, .2, .8, .8, 0, 0, 0, 0],
                   "fill": "primary", "stroke": "dark", "width": .02}]
        image = render_png(shapes, "藍色", 128, 128, "均衡分布", True)
        self.assertEqual(image.mode, "RGBA")
        self.assertEqual(image.getpixel((0, 0))[3], 0)
        self.assertGreater(image.getpixel((64, 64))[3], 0)
        root = ET.fromstring(render_svg(shapes, "藍色", 128, 128, "均衡分布", True))
        self.assertEqual(root.attrib["viewBox"], "0 0 128 128")
        self.assertEqual([item.tag.rsplit("}", 1)[-1] for item in root], ["ellipse"])

    @unittest.skipUnless(Path("models/vector/final.pt").is_file(), "trained vector checkpoint is not available")
    def test_trained_bulb_uses_the_requested_theme(self) -> None:
        model, _ = load_model(Path("models/vector/final.pt"))
        shapes = generate(model, "燈泡", 42)
        image = render_png(shapes, "紫色", 128, 128, "均衡分布", True)
        self.assertEqual(image.getpixel((64, 51))[:3], (130, 99, 189))
        self.assertEqual(shapes, generate(model, "燈泡", 42))


if __name__ == "__main__":
    unittest.main()

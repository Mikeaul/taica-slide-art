"""Checks for the original object-training drawings."""

from __future__ import annotations

import unittest

from scripts.create_dataset import make_image
from scripts.create_object_dataset import make_object_image


class ObjectDrawingTests(unittest.TestCase):
    def test_object_drawings_are_repeatable_and_have_supported_size(self) -> None:
        for subject in ("杯子", "書本", "盆栽"):
            with self.subTest(subject=subject):
                first = make_object_image("藍色", subject, "右側留白", 42)
                second = make_object_image("藍色", subject, "右側留白", 42)
                self.assertEqual(first.size, (64, 64))
                self.assertEqual(first.tobytes(), second.tobytes())

    def test_geometric_generator_does_not_mislabel_an_object(self) -> None:
        with self.assertRaises(ValueError):
            make_image("藍色", "杯子", "右側留白", 42)


if __name__ == "__main__":
    unittest.main()

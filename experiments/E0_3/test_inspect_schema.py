"""Synthetic schema fixtures; no private data required."""
import json
import tempfile
import unittest
from pathlib import Path
from inspect_schema import inspect_split

class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        (self.root / "labels").mkdir()
        # Inventory only: image bytes must never be decoded.
        (self.root / "images" / "private.jpg").touch()
        self.data = {"images": [{"id": 1, "file_name": "private.jpg", "width": 800, "height": 600}],
                     "categories": [{"id": 7, "name": "Ascaris"}],
                     "annotations": [{"id": 2, "image_id": 1, "category_id": 7,
                                      "bbox": [10, 20, 30, 40]}]}

    def report(self):
        (self.root / "test.json").write_text(json.dumps(self.data), encoding="utf-8")
        return inspect_split(self.root)

    def test_valid_and_private(self):
        result = self.report()
        self.assertTrue(result["passed"])
        self.assertNotIn("private.jpg", json.dumps(result))

    def test_orphan_and_invalid_box(self):
        self.data["annotations"][0].update(image_id=9, category_id=99, bbox=[0, 0, -1, 2])
        result = self.report()
        self.assertFalse(result["passed"])
        self.assertEqual(result["orphan_image_ids"], 1)
        self.assertEqual(result["orphan_category_ids"], 1)
        self.assertEqual(result["invalid_xywh_boxes"], 1)

    def test_outside(self):
        self.data["annotations"][0]["bbox"] = [799, 0, 10, 10]
        self.assertEqual(self.report()["out_of_bounds_xywh_boxes"], 1)

    def test_missing_and_unreferenced(self):
        self.data["images"][0]["file_name"] = "missing.jpg"
        result = self.report()
        self.assertEqual(result["missing_image_references"], 1)
        self.assertEqual(result["unreferenced_image_files"], 1)
        self.assertFalse(result["passed"])

    def test_unknown_schema(self):
        self.data = {"objects": []}
        self.assertFalse(self.report()["passed"])

if __name__ == "__main__":
    unittest.main()

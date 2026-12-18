"""Synthetic schema fixtures; no private data required."""
import json
import tempfile
import unittest
from pathlib import Path
from inspect_schema import inspect_split, clip_xywh, is_outside, close_box, parse_yolo, evaluation_policy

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

class BoundaryTests(unittest.TestCase):
    def test_clip_and_overlap(self):
        self.assertEqual(clip_xywh([-5, 10, 20, 30], 100, 100), [0, 10, 15, 30])
        self.assertEqual(clip_xywh([110, 10, 20, 30], 100, 100)[2], 0)
        self.assertTrue(is_outside([90, 10, 20, 30], 100, 100))
        self.assertFalse(is_outside([90, 10, 10, 30], 100, 100))

    def test_yolo_conversion(self):
        category, box = parse_yolo("1 0.5 0.5 0.2 0.4", 100, 200)[0]
        self.assertEqual(category, 1)
        self.assertTrue(close_box(box, [40, 60, 20, 80], 1e-6))
        self.assertFalse(close_box(box, [40, 60, 22, 80]))

    def test_invalid_yolo(self):
        for text in ("0 0.5 0.5 0.2", "0 0.5 0.5 nan 0.2", "0 0.5 0.5 0 0.2"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_yolo(text, 100, 100)

class PolicyTests(unittest.TestCase):
    def test_documented_exception_and_fail_closed(self):
        n, a, extra, outside = 752, 1781, 1, 167
        row = dict(schema="coco_like", json_images=n, json_annotations=a,
                   json_categories=4, unreferenced_image_files=extra,
                   out_of_bounds_xywh_boxes=outside, image_files=n+extra,
                   txt_label_files=n, duplicate_ids={"images":0,"annotations":0,"categories":0},
                   categories=[{"id":i,"name":name} for i,name in enumerate(
                       ("A. lumbricoides","T. trichuria","Hookworm","S. mansoni"))])
        for k in ("missing_image_references","duplicate_image_paths","invalid_image_dimensions",
                  "orphan_image_ids","orphan_category_ids","invalid_xywh_boxes"):
            row[k]=0
        counts = dict(headers_read=n,yolo_label_files_read=n,out_of_bounds=outside,
                      positive_image_overlap=outside,outside_yolo_both=132,outside_yolo_raw_only=35)
        for k in ("header_dimension_mismatches","header_read_failures","unsafe_image_paths",
                  "unsafe_label_paths","missing_yolo_labels","invalid_yolo_label_files",
                  "extra_images_with_yolo_label","zero_image_overlap",
                  "outside_boxes_without_readable_yolo","outside_yolo_clipped_only","outside_yolo_neither"):
            counts[k]=0
        row["boundary_diagnostics"]={"counts":counts}
        self.assertTrue(evaluation_policy("p1.5v2_test",row))
        counts["zero_image_overlap"]=1
        self.assertFalse(evaluation_policy("p1.5v2_test",row))
        counts["zero_image_overlap"]=0
        row["unreferenced_image_files"]=2
        self.assertFalse(evaluation_policy("p1.5v2_test",row))

if __name__ == "__main__":
    unittest.main()

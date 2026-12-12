"""Read-only structural inspection; never decode images or emit image identifiers."""
import json
import hashlib
import math
from collections import Counter
from statistics import median
from pathlib import Path

SPLITS = ("p1.5v2_test", "p3.0_test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)

def inspect_split(root):
    images_dir = root / "images"
    labels_dir = root / "labels"
    annotation = root / "test.json"
    images = [p for p in images_dir.rglob("*")
              if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    image_paths = {p.relative_to(images_dir).as_posix() for p in images}
    report = {
        "directory_present": root.is_dir(),
        "images_directory_present": images_dir.is_dir(),
        "labels_directory_present": labels_dir.is_dir(),
        "image_files": len(images),
        "txt_label_files": sum(p.is_file() for p in labels_dir.rglob("*.txt")),
        "test_json_present": annotation.is_file(),
        "schema": "unverified",
        "passed": False,
    }
    if not annotation.is_file():
        return report
    try:
        data = json.loads(annotation.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report["read_error_type"] = type(exc).__name__
        return report
    report["json_root_type"] = type(data).__name__
    # Only report conventional structural fields, not arbitrary user keys.
    if not isinstance(data, dict):
        return report
    report["recognized_root_fields"] = sorted(set(data) & {
        "images", "annotations", "categories", "info", "licenses", "type"})
    if not all(isinstance(data.get(key), list)
               for key in ("images", "annotations", "categories")):
        return report
    report["schema"] = "coco_like"
    image_rows, anns, cats = (data[key] for key in ("images", "annotations", "categories"))
    report.update(json_images=len(image_rows), json_annotations=len(anns),
                  json_categories=len(cats))
    if not all(isinstance(row, dict) for row in image_rows + anns + cats):
        report["invalid_row_type"] = True
        return report
    if not all(type(row.get("id")) is int for row in image_rows + anns + cats):
        report["invalid_id_type"] = True
        return report
    image_by_id = {row["id"]: row for row in image_rows}
    category_ids = {row["id"] for row in cats}
    report["duplicate_ids"] = {
        "images": len(image_rows) - len(image_by_id),
        "annotations": len(anns) - len({row["id"] for row in anns}),
        "categories": len(cats) - len(category_ids),
    }
    # Category IDs and names describe the schema, not individual observations.
    report["categories"] = [{"id": row["id"], "name": row.get("name")
                            if isinstance(row.get("name"), str) else None}
                            for row in cats]
    referenced_paths = set()
    missing = invalid_dimensions = 0
    for row in image_rows:
        filename = row.get("file_name")
        if isinstance(filename, str):
            normalized = filename.replace("\\", "/")
            if normalized.startswith("images/"):
                normalized = normalized[len("images/"):]
            if normalized in image_paths:
                referenced_paths.add(normalized)
            else:
                missing += 1
        else:
            missing += 1
        if not all(type(row.get(k)) is int and row[k] > 0 for k in ("width", "height")):
            invalid_dimensions += 1
    report.update(missing_image_references=missing,
                  unreferenced_image_files=len(image_paths - referenced_paths),
                  duplicate_image_paths=len(image_rows)-missing-len(referenced_paths),
                  invalid_image_dimensions=invalid_dimensions)
    orphan_images = orphan_categories = invalid_boxes = outside_boxes = 0
    for row in anns:
        iid, cid = row.get("image_id"), row.get("category_id")
        image = image_by_id.get(iid) if type(iid) is int else None
        if image is None:
            orphan_images += 1
        if type(cid) is not int or cid not in category_ids:
            orphan_categories += 1
        box = row.get("bbox")
        if not isinstance(box, list) or len(box) != 4 or not all(map(numeric, box)):
            invalid_boxes += 1
            continue
        x, y, w, h = box
        if w <= 0 or h <= 0:
            invalid_boxes += 1
            continue
        if image and all(type(image.get(k)) is int and image[k] > 0
                         for k in ("width", "height")):
            if x < -1e-6 or y < -1e-6 or x+w > image["width"]+1e-6 or y+h > image["height"]+1e-6:
                outside_boxes += 1
    report.update(orphan_image_ids=orphan_images, orphan_category_ids=orphan_categories,
                  invalid_xywh_boxes=invalid_boxes, out_of_bounds_xywh_boxes=outside_boxes)
    report["passed"] = bool(
        images and cats and not any(report["duplicate_ids"].values())
        and not any(report[k] for k in (
            "missing_image_references", "unreferenced_image_files",
            "duplicate_image_paths", "invalid_image_dimensions",
            "orphan_image_ids", "orphan_category_ids",
            "invalid_xywh_boxes", "out_of_bounds_xywh_boxes"))
        and all(row["name"] for row in report["categories"]))
    return report

def clip_xywh(box, width, height):
    x, y, w, h = box
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(width, x+w), min(height, y+h)
    return [x1, y1, max(0.0, x2-x1), max(0.0, y2-y1)]

def is_outside(box, width, height):
    x, y, w, h = box
    return x < -1e-6 or y < -1e-6 or x+w > width+1e-6 or y+h > height+1e-6

def close_box(a, b, tolerance=1.0):
    # Compare both corners, not independent width/height errors.
    return max(abs(a[0]-b[0]), abs(a[1]-b[1]),
               abs(a[0]+a[2]-b[0]-b[2]),
               abs(a[1]+a[3]-b[1]-b[3])) <= tolerance

def parse_yolo(text, width, height):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError("Not a five-field detection label")
        category = int(fields[0])
        cx, cy, w, h = map(float, fields[1:])
        if not all(map(math.isfinite, (cx, cy, w, h))) or w <= 0 or h <= 0:
            raise ValueError("Invalid YOLO dimensions")
        rows.append((category, [(cx-w/2)*width, (cy-h/2)*height, w*width, h*height]))
    return rows

def boundary_diagnostics(root):
    """Metadata-only investigation. No annotations changed; no image pixels decoded."""
    from PIL import Image
    counts = Counter()
    sides = Counter()
    overlap_fractions = []
    extra_suffixes = Counter()
    images_dir, labels_dir = root / "images", root / "labels"
    data = json.loads((root / "test.json").read_text(encoding="utf-8"))
    image_by_id = {}
    referenced = set()
    labels = {}
    for row in data["images"]:
        name = row["file_name"].replace("\\", "/")
        if name.startswith("images/"):
            name = name[len("images/"):]
        width, height = row["width"], row["height"]
        path = images_dir / name
        referenced.add(name)
        image_by_id[row["id"]] = (width, height)
        # Do not follow unexpected paths outside the split.
        if not path.resolve().is_relative_to(images_dir.resolve()):
            counts["unsafe_image_paths"] += 1
            continue
        try:
            with Image.open(path) as image:
                if image.size != (width, height):
                    counts["header_dimension_mismatches"] += 1
                counts["headers_read"] += 1
        except (OSError, ValueError, Image.DecompressionBombError):
            counts["header_read_failures"] += 1
        label = labels_dir / Path(name).with_suffix(".txt")
        if not label.resolve().is_relative_to(labels_dir.resolve()):
            counts["unsafe_label_paths"] += 1
            continue
        if not label.is_file():
            counts["missing_yolo_labels"] += 1
            continue
        try:
            labels[row["id"]] = parse_yolo(label.read_text(encoding="utf-8"), width, height)
            counts["yolo_label_files_read"] += 1
        except (OSError, ValueError):
            counts["invalid_yolo_label_files"] += 1
    for path in images_dir.rglob("*"):
        if (path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                and path.relative_to(images_dir).as_posix() not in referenced):
            extra_suffixes[path.suffix.lower()] += 1
            label = labels_dir / path.relative_to(images_dir).with_suffix(".txt")
            if label.is_file():
                counts["extra_images_with_yolo_label"] += 1
    for ann in data["annotations"]:
        if ann["image_id"] not in image_by_id:
            continue
        width, height = image_by_id[ann["image_id"]]
        box = ann["bbox"]
        if not isinstance(box, list) or len(box) != 4 or not all(map(numeric, box)):
            continue
        x, y, w, h = box
        if w <= 0 or h <= 0 or not is_outside(box, width, height):
            continue
        counts["out_of_bounds"] += 1
        for side, crosses in (("left", x < -1e-6), ("top", y < -1e-6),
                              ("right", x+w > width+1e-6), ("bottom", y+h > height+1e-6)):
            if crosses:
                sides[side] += 1
        clipped = clip_xywh(box, width, height)
        fraction = clipped[2]*clipped[3]/(w*h)
        overlap_fractions.append(fraction)
        if fraction == 0:
            counts["zero_image_overlap"] += 1
        else:
            counts["positive_image_overlap"] += 1
        if ann["image_id"] not in labels:
            counts["outside_boxes_without_readable_yolo"] += 1
            continue
        candidates = [candidate for category, candidate in labels[ann["image_id"]]
                      if category == ann["category_id"]]
        raw = any(close_box(box, candidate) for candidate in candidates)
        clipped_match = fraction > 0 and any(close_box(clipped, candidate) for candidate in candidates)
        key = ("both" if raw and clipped_match else "raw_only" if raw
               else "clipped_only" if clipped_match else "neither")
        counts["outside_yolo_"+key] += 1
    keys = ("headers_read", "header_dimension_mismatches", "header_read_failures",
            "unsafe_image_paths", "unsafe_label_paths", "missing_yolo_labels",
            "invalid_yolo_label_files", "yolo_label_files_read", "extra_images_with_yolo_label",
            "out_of_bounds", "zero_image_overlap", "positive_image_overlap",
            "outside_boxes_without_readable_yolo", "outside_yolo_both",
            "outside_yolo_raw_only", "outside_yolo_clipped_only", "outside_yolo_neither")
    return {"counts": {key: counts[key] for key in keys},
            "crossed_sides": {key: sides[key] for key in ("left", "top", "right", "bottom")},
            "unreferenced_image_extensions": dict(sorted(extra_suffixes.items())),
            "visible_area_fraction": ({
                "minimum": round(min(overlap_fractions), 6),
                "median": round(median(overlap_fractions), 6),
                "maximum": round(max(overlap_fractions), 6),
            } if overlap_fractions else None),
            "yolo_comparison": "same category, corners within 1 pixel; existence only, not one-to-one",
            "annotations_modified": False}

EXPECTED_INVENTORY = {
    "p1.5v2_test": (752, 1781, 1, 167),
    "p3.0_test": (1009, 7199, 0, 207),
}
CATEGORY_ALIASES = {
    0: {"A. lumbricoides"},
    1: {"T. trichuria", "T. trichiura"},
    2: {"Hookworm"},
    3: {"S. mansoni"},
}

def evaluation_policy(split, row):
    """Qualify only the documented exceptions; preserve the strict raw result."""
    if row.get("schema") != "coco_like" or "boundary_diagnostics" not in row:
        return False
    d = row["boundary_diagnostics"]["counts"]
    n, a, extra, outside = EXPECTED_INVENTORY[split]
    if tuple(row.get(k) for k in ("json_images", "json_annotations",
                                  "unreferenced_image_files", "out_of_bounds_xywh_boxes")) != (n, a, extra, outside):
        return False
    if (row.get("image_files") != n+extra or row.get("txt_label_files") != n
            or row.get("json_categories") != 4 or row.get("invalid_row_type")
            or row.get("invalid_id_type")
            or any(row.get("duplicate_ids", {}).values())):
        return False
    categories = row.get("categories", [])
    if len(categories) != 4 or {c["id"] for c in categories} != set(CATEGORY_ALIASES):
        return False
    if not all(c["name"] in CATEGORY_ALIASES[c["id"]] for c in categories):
        return False
    if any(row.get(k, -1) != 0 for k in (
        "missing_image_references", "duplicate_image_paths", "invalid_image_dimensions",
        "orphan_image_ids", "orphan_category_ids", "invalid_xywh_boxes")):
        return False
    if any(d.get(k, -1) != 0 for k in (
        "header_dimension_mismatches", "header_read_failures", "unsafe_image_paths",
        "unsafe_label_paths", "missing_yolo_labels", "invalid_yolo_label_files",
        "extra_images_with_yolo_label", "zero_image_overlap",
        "outside_boxes_without_readable_yolo", "outside_yolo_clipped_only", "outside_yolo_neither")):
        return False
    return (d.get("headers_read") == n and d.get("yolo_label_files_read") == n
            and d.get("out_of_bounds") == outside and d.get("positive_image_overlap") == outside
            and d.get("outside_yolo_both", -1) + d.get("outside_yolo_raw_only", -1) == outside)

def main():
    root = Path(DATASET_ROOT)
    report = {"qualification": "E0.3.1-policy-check", "source_sha256": SOURCE_SHA256,
              "inference_performed": False, "images_decoded": False,
              "splits": {split: inspect_split(root / split) for split in SPLITS}}
    for split, row in report["splits"].items():
        try:
            row["boundary_diagnostics"] = boundary_diagnostics(root / split)
        except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            row["boundary_diagnostics_error_type"] = type(exc).__name__
    report["passed"] = all(row["passed"] and "boundary_diagnostics" in row
                           and not any(row["boundary_diagnostics"]["counts"][key]
                                       for key in ("header_dimension_mismatches", "header_read_failures", "unsafe_image_paths", "unsafe_label_paths"))
                           for row in report["splits"].values())
    report["strict_raw_passed"] = report["passed"]
    report["evaluation_policy"] = "coco_manifest_visible_box_clip_v1"
    for split, row in report["splits"].items():
        row["policy_passed"] = evaluation_policy(split, row)
        annotation = root / split / "test.json"
        if annotation.is_file():
            row["annotation_sha256"] = hashlib.sha256(annotation.read_bytes()).hexdigest()
    report["passed"] = all(row["policy_passed"] for row in report["splits"].values())
    payload = json.dumps(report, indent=2, allow_nan=False)
    Path("/kaggle/working/schema_report.json").write_text(payload+"\n", encoding="utf-8")
    print(payload)

if __name__ == "__main__":
    main()

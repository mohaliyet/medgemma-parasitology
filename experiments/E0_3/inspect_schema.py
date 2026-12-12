"""Read-only structural inspection; never decode images or emit image identifiers."""
import json
import math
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

def main():
    root = Path(DATASET_ROOT)
    report = {"qualification": "E0.3.1", "source_sha256": SOURCE_SHA256,
              "inference_performed": False, "images_decoded": False,
              "splits": {split: inspect_split(root / split) for split in SPLITS}}
    report["passed"] = all(row["passed"] for row in report["splits"].values())
    payload = json.dumps(report, indent=2, allow_nan=False)
    Path("/kaggle/working/schema_report.json").write_text(payload+"\n", encoding="utf-8")
    print(payload)

if __name__ == "__main__":
    main()

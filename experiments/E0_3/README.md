# E0.3.1: dataset schema qualification

P1.5v2 and P3.0 are independent final evaluation datasets. This CPU-only step inspects their structural metadata, without image decoding, model inference, prompt tuning or publishing per-image data. Use the actual private Kaggle dataset identifier locally; it is not stored in the public source.

```bash
python3 -m unittest discover -s experiments/E0_3 -p 'test_*.py'
read -rp "Kaggle username: " KAGGLE_USER
read -rp "Private dataset owner/slug: " KAGGLE_DATASET
python3 experiments/E0_3/prepare.py "$KAGGLE_USER" --dataset "$KAGGLE_DATASET"
kaggle kernels push -p .kaggle/e0-3-schema --no-run
```

Open the new private medgemma-microscopy-schema notebook, verify the attached dataset and disable internet and GPU. Run All. Share the printed schema_report.json after checking category names are only parasite labels. The report contains aggregate counts, standard field names, category IDs/names and integrity counters; it emits no individual image names, IDs, annotation rows or coordinates. It does not enumerate image content or class frequencies. No secret is needed.

Expected mount: /kaggle/input/datasets/OWNER/SLUG, with p1.5v2_test and p3.0_test, images/, labels/ and test.json. The inspector assumes COCO-like JSON with integer IDs, exact relative image paths (optional images/ prefix), integer image dimensions and absolute xywh boxes. If schema differs or integrity checks fail, do not modify or drop final data; document the result and implement the appropriate adapter after inspection. A pass does not verify decoded dimensions, annotation accuracy or dataset authorization. YOLO text files are counted, not parsed; the COCO-like JSON is the candidate evaluation source, pending confirmation. Pin dataset versions and manifest digests before final evaluation.

E0.3.2 will use a separate development-only dataset for microscopy inference. The final test images are not a pilot or prompt-development set.

## Boundary diagnostics after initial inspection

Rerun the same generator and private CPU notebook. The updated inspector reads image headers with Pillow (no pixel decoding), compares declared dimensions, and quantifies each out-of-bounds box's intersection fraction and crossed sides. It also compares each affected COCO box against same-class YOLO boxes, before and after hypothetical clipping, using corner differences <=1 pixel. This is an existence diagnostic, not a one-to-one annotation equivalence test. It reports aggregate counts only, including whether extra images have matching YOLO labels. No data are changed; the original strict schema gate remains. The report's `qualification` is `E0.3.1-boundary-diagnostics`. The next decision on clipping, exclusion or correction depends on the evidence and historical evaluation convention. Pillow must already be available in the Kaggle CPU environment.

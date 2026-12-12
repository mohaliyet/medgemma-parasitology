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

## Policy check

The reported diagnostics support COCO-manifest evaluation (752 and 1,009 images) with in-memory clipping of all ground-truth boxes to visible image extent. Preserve the raw boxes for a prespecified sensitivity analysis. The single unreferenced P1.5v2 JPEG has no YOLO label and is not a negative sample. The policy check preserves `strict_raw_passed` and separately checks the documented exception counts, category aliases and integrity counters; it records SHA-256 of each original JSON. A changed inventory requires investigation, not automatic acceptance. No final inference or data mutation. Rerun the same CPU notebook to verify the candidate gate; full image-content manifest and Kaggle dataset version must still be pinned before final evaluation.

**Final E0.3.1 status:** PASS under the documented policy on the researcher-reported run; strict raw validation remains false. Both annotation JSON fingerprints are available in the private report. No repeat inspection is required unless data or policy changes. Next: implement and qualify the development-only microscopy adapter, including visible-box clipping and raw-coordinate sensitivity analysis. The development dataset must be separate from both final manifests.

## E0.3.2a: CPU detection and evaluation core

Run from repository root:

```bash
python3 -m unittest discover -s experiments/E0_3 -p 'test_*.py' -v
```

The core uses only the Python standard library; the earlier boundary notebook also uses Pillow. The draft prompt asks for four exact species labels and visible-part normalized yxyx boxes. Parser rejects entire malformed responses, including duplicate keys and invalid classes/coordinates; single complete Markdown fence allowed. No NMS, score fabrication or semantic repair. The COCO manifest includes empty-annotation images and ignores unreferenced files; GT raw and visible clipped coordinates are both retained. Crowd/ignore flags require a separate policy. Matching uses deterministic min-cost max-flow, maximizing match count before total IoU among class-compatible edges at threshold 0.5. Undefined ratios are null, not zero. Count MAE/bias computed per image, including invalid model responses as empty; positive bias means overcount. Missing/infrastructure failures block aggregation. Both raw and clipped analyses use identical predictions. The prompt is provisional and requires development-only testing. No final inference is authorized; the next implementation is a checkpointed inference runner with separate development manifest and frozen final protocol.

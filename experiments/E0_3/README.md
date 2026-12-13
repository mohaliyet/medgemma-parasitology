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

## E0.3.2b: checkpointed microscopy pilot

Prepare a separate private development dataset with at most 50 unique authorized fields of view, ideally 20–50, in a directory containing images/ and a COCO valid.json (or another explicit non-test/non-calibration filename). Select independently of final test predictions; document source partition and slide/participant separation where possible. Do not attach final datasets to the pilot notebook. The generator requires both final JSON SHA-256 digests from the private E0.3.1 report and a development attestation; it rejects exact final annotation digests and test/calibration path names, but cannot prove lack of image overlap. Before final evaluation, compare private image-content hashes and provenance across partitions.

```bash
python3 -m unittest discover -s experiments/E0_3 -p 'test_*.py' -v
read -rp "Kaggle username: " KAGGLE_USER
read -rp "Private development dataset owner/slug: " DEV_DATASET
read -rp "Development relative directory (or .): " DEV_SPLIT
read -rp "Development annotation filename: " DEV_JSON
read -rp "P1.5v2 final JSON SHA256: " FINAL1
read -rp "P3.0 final JSON SHA256: " FINAL2
python3 experiments/E0_3/prepare_pilot.py "$KAGGLE_USER" --dataset "$DEV_DATASET" --split "$DEV_SPLIT" --annotation "$DEV_JSON" --budget 1120 --final-annotation-sha256 "$FINAL1" "$FINAL2" --confirm-development
kaggle kernels push -p .kaggle/e0-3-pilot-1120 --no-run --accelerator NvidiaTeslaT4
```

Open private medgemma-development-1120, enable internet and two T4 GPUs, attach Hugging_Face secret, Run All. Repeat with budget 280 and corresponding directory for the matched control. Both use vision SDPA efficient-only, pinned revision and package versions, FP16, explicit placement, greedy decoding, no thinking, provisional 1024 new-token cap. The 280 SDPA and longer generation cap remain unqualified. Each completed image is atomically persisted under /kaggle/working/development_checkpoint_BUDGET, bound to source/runtime/model/prompt/data digests. Resume in the same runtime by rerunning the last cell. For a new Kaggle session, preserve and restore the complete private checkpoint directory (e.g. private notebook output or private upload) before invoking run; /kaggle/working is not guaranteed persistent. Do not publish checkpoint files or generated notebooks. Different run identities fail closed; use a new directory/session for a changed configuration. Infrastructure errors interrupt and leave prior rows intact, malformed or truncated responses are recorded as invalid (empty for primary scoring). Only aggregate pilot_report.json is printed; share that report, not raw responses. Completion PASS is engineering only, not an accuracy threshold. No final inference authorized.

## E1: direct final evaluation (supersedes development-pilot requirement)

Founder approved direct zero-shot evaluation on both qualified final manifests with frozen E1-zero-shot-v1. No separate development dataset required. Run CPU tests first. Set the actual Kaggle dataset version shown in its UI, and verify notebook attachment uses that version; the generator does not query or enforce Kaggle version selection. Original JSON fingerprints and full image-content digest guard the run. Use prepare_final.py USER --dataset OWNER/SLUG --dataset-version VERSION --split p1.5v2_test --annotation-sha256 HASH --budget 1120. Push .kaggle/e1-p1.5v2_test-1120 with --no-run --accelerator NvidiaTeslaT4. Open private notebook, attach Hugging_Face secret, enable internet and dual T4. Run only through the operational-check cell (not Run All). Expected stage operational_stop, operational_passed true, completed 10, passed false, no accuracy metrics. Share only aggregate report. Run last cell to continue exact configuration to completion; first ten predictions retained. For a fresh kernel/session preserve and restore entire private E1_checkpoint_SPLIT_BUDGET folder and rerun setup through operational check; cumulative stop does not discard results. Repeat for p3.0_test, then matched 280 control for both. No interim tuning. Full report contains primary and raw-coordinate sensitivity metrics. Any version change or run identity mismatch blocks resumption. Kaggle working storage is not guaranteed durable across sessions; export checkpoints privately before ending. No raw responses or per-image identifiers should be shared publicly.

## Current workflow: one existing notebook, smoke50 only

Supersedes the earlier per-run notebook creation and full-manifest execution instructions. Use prepare_smoke.py --notebook-id EXISTING_OWNER/SLUG --dataset OWNER/SLUG --dataset-version VERSION --annotation-sha256 P15_HASH P30_HASH. Push .kaggle/e1-smoke with --no-run --accelerator NvidiaTeslaT4. Verify the exact existing notebook ID before push; never generate a new slug. Run interactively after attaching Hugging_Face, private dataset version and dual T4. Run All executes at most the first 50 images of each dataset (cumulative, retains existing exact-identity checkpoints); no full-run cell. Individual aggregate reports smoke50_p1.5v2_test_1120.json and smoke50_p3.0_test_1120.json, combined smoke50_report.json. Download the small aggregate JSON directly from interactive output, without committing a run. Checkpoints remain private; if the runtime is reset, restore privately if available or rerun the bounded subset. Source changes confined to smoke orchestration; original E1 runner, parser and prepare_final source hashes unchanged. Version is manually attested. Full manifest hashes are checked but only 50 image inputs per split enter inference. Smoke metrics are exploratory and not population estimates. Future notebook changes should target the same explicit ID.

"""CPU-only detection evaluation; no model, image decoding or private data required."""
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

CLASSES = ("Ascaris lumbricoides", "Trichuris trichiura", "Hookworm", "Schistosoma mansoni")
SOURCE_ALIASES = (
    {"A. lumbricoides", CLASSES[0]},
    {"T. trichuria", "T. trichiura", CLASSES[1]},
    {"Hookworm"},
    {"S. mansoni", CLASSES[3]},
)
PROMPT = (
    "This is a stool microscopy field of view. Detect all visible eggs of the following "
    "four target classes: Ascaris lumbricoides, Trichuris trichiura, Hookworm, "
    "Schistosoma mansoni. Include partially visible target eggs if recognizable. "
    "Do not label other objects or species. Return only a JSON array, one item per "
    'egg, with exactly "label" (one of the four names above) and "box_2d" '
    "([ymin, xmin, ymax, xmax], integer coordinates from 0 to 1000 relative "
    "to the entire image). Use a tight box around the visible part of each egg. "
    "Return [] if no target eggs are visible. No explanations."
)

@dataclass(frozen=True)
class Detection:
    category: int
    box: tuple

@dataclass(frozen=True)
class Sample:
    image_id: int
    path: Path
    width: int
    height: int
    raw: tuple
    visible: tuple

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result

def invalid_constant(_):
    raise ValueError("Non-finite JSON constant")

def strict_json(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_constant)

def parse_response(text, width, height):
    """Return detections, wrapper and bare JSON status; reject entire invalid response."""
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("Invalid image dimensions")
    if not isinstance(text, str):
        raise ValueError("Expected response text")
    text = text.strip()
    match = re.fullmatch(r"\x60\x60\x60(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60\x60\x60", text,
                         flags=re.DOTALL | re.IGNORECASE)
    payload = match.group(1).strip() if match else text
    rows = strict_json(payload)
    if not isinstance(rows, list):
        raise ValueError("Expected JSON array")
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"label", "box_2d"}:
            raise ValueError("Unexpected detection fields")
        if row["label"] not in CLASSES:
            raise ValueError("Unknown class")
        b = row["box_2d"]
        if not isinstance(b, list) or len(b) != 4 or any(type(v) is not int or not 0 <= v <= 1000 for v in b):
            raise ValueError("Invalid normalized coordinates")
        y1, x1, y2, x2 = b
        if x1 >= x2 or y1 >= y2:
            raise ValueError("Degenerate prediction")
        result.append(Detection(CLASSES.index(row["label"]),
                                (x1*width/1000, y1*height/1000, x2*width/1000, y2*height/1000)))
    return tuple(result), "markdown_fence" if match else "bare", match is None

def visible_box(box, width, height):
    x1, y1, x2, y2 = box
    clipped = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        raise ValueError("Ground truth has zero visible area")
    return clipped

def load_coco(root, annotation_name="test.json"):
    """Read the authoritative COCO manifest, with original and clipped boxes."""
    root = Path(root)
    annotation = root / annotation_name
    if not annotation.resolve().is_relative_to(root.resolve()):
        raise ValueError("Unsafe annotation path")
    raw_bytes = annotation.read_bytes()
    data = strict_json(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected COCO object")
    tables = {}
    for key in ("images", "annotations", "categories"):
        rows = data.get(key)
        if not isinstance(rows, list):
            raise ValueError("Missing COCO table")
        index = {}
        for row in rows:
            if not isinstance(row, dict) or type(row.get("id")) is not int or row["id"] in index:
                raise ValueError("Invalid or duplicate COCO ID")
            index[row["id"]] = row
        tables[key] = index
    if set(tables["categories"]) != set(range(4)) or any(
        row.get("name") not in SOURCE_ALIASES[i] for i, row in tables["categories"].items()
    ):
        raise ValueError("Unexpected category mapping")
    images = {}
    paths = set()
    image_root = (root / "images").resolve()
    for iid, row in tables["images"].items():
        w, h = row["width"], row["height"]
        if type(w) is not int or type(h) is not int or min(w, h) <= 0:
            raise ValueError("Invalid image dimensions")
        name = row["file_name"].replace("\\", "/")
        if name.startswith("images/"):
            name = name[7:]
        path = (image_root / name).resolve()
        if not path.is_relative_to(image_root) or not path.is_file() or path in paths:
            raise ValueError("Missing, duplicate or unsafe image")
        paths.add(path)
        images[iid] = (path, w, h, [], [])
    if not images:
        raise ValueError("Empty image manifest")
    for aid, row in sorted(tables["annotations"].items()):
        iid, cid = row["image_id"], row["category_id"]
        if type(iid) is not int or iid not in images or type(cid) is not int or cid not in range(4):
            raise ValueError("Orphan annotation")
        if row.get("iscrowd", 0) != 0 or row.get("ignore", 0) != 0:
            raise ValueError("Crowd/ignored annotation needs explicit policy")
        box = row["bbox"]
        if not isinstance(box, list) or len(box) != 4 or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in box):
            raise ValueError("Invalid COCO box")
        x, y, bw, bh = box
        if min(bw, bh) <= 0:
            raise ValueError("Nonpositive COCO box")
        _, w, h, raw, visible = images[iid]
        xyxy = (x, y, x+bw, y+bh)
        if not all(map(math.isfinite, xyxy)):
            raise ValueError("Nonfinite box endpoint")
        raw.append(Detection(cid, xyxy))
        visible.append(Detection(cid, visible_box(xyxy, w, h)))
    samples = tuple(Sample(iid, path, w, h, tuple(raw), tuple(visible))
                    for iid, (path,w,h,raw,visible) in sorted(images.items()))
    return samples, hashlib.sha256(raw_bytes).hexdigest()

def iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/union if union > 0 else 0.0

def optimal_matching(n, m, edges):
    """Unit-capacity min-cost max-flow: maximum cardinality then maximum summed IoU.

    Edges are (GT index, prediction index, IoU). Stable node/edge ordering
    breaks exact ties; rational costs preserve the supplied floating-point IoUs.
    """
    source, sink = n+m, n+m+1
    graph = [[] for _ in range(n+m+2)]
    def add(u, v, cost):
        forward = [v, len(graph[v]), 1, cost]
        graph[u].append(forward)
        graph[v].append([u, len(graph[u])-1, 0, -cost])
        return forward
    for i in range(n):
        add(source, i, Fraction(0))
    for j in range(m):
        add(n+j, sink, Fraction(0))
    refs = [(i,j,score,add(i,n+j,-Fraction(score))) for i,j,score in sorted(edges)]
    while True:
        dist = [None]*len(graph)
        previous = [None]*len(graph)
        dist[source] = Fraction(0)
        for _ in range(len(graph)-1):
            changed = False
            for u, adjacency in enumerate(graph):
                if dist[u] is None:
                    continue
                for k, (v, rev, cap, cost) in enumerate(adjacency):
                    if cap and (dist[v] is None or dist[u]+cost < dist[v]):
                        dist[v] = dist[u]+cost
                        previous[v] = (u,k)
                        changed = True
            if not changed:
                break
        if previous[sink] is None:
            break
        v = sink
        while v != source:
            u,k = previous[v]
            edge = graph[u][k]
            edge[2] -= 1
            graph[v][edge[1]][2] += 1
            v = u
    return [(i,j,s) for i,j,s,edge in refs if edge[2] == 0]

def match_detections(gt, pred, threshold=0.5):
    edges = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            if g.category == p.category:
                score = iou(g.box, p.box)
                if score >= threshold:
                    edges.append((i,j,score))
    return optimal_matching(len(gt), len(pred), edges)

def ratio(a, b):
    return a/b if b else None

def scores(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn))

def evaluate(samples, responses, *, raw_geometry=False, threshold=0.5):
    """Responses map every manifest ID to (detections, valid).

    Invalid outputs count as no predictions. Missing/infrastructure failures
    block aggregation; they must not be conflated with invalid model outputs.
    """
    ids = {s.image_id for s in samples}
    if not ids or len(ids) != len(samples) or set(responses) != ids:
        raise ValueError("Incomplete or duplicate evaluation manifest")
    tp, fp, fn, gt_counts, pred_counts = (Counter() for _ in range(5))
    abs_errors, signed_errors = Counter(), Counter()
    total_abs, total_signed, invalid, negatives, negative_fp = 0,0,0,0,0
    matched = []
    for sample in samples:
        gt = sample.raw if raw_geometry else sample.visible
        pred, valid = responses[sample.image_id]
        if type(valid) is not bool:
            raise ValueError("Missing response validity")
        if not valid:
            invalid += 1
            pred = ()
        matches = match_detections(gt, pred, threshold)
        gc, pc = Counter(d.category for d in gt), Counter(d.category for d in pred)
        tc = Counter(gt[i].category for i,j,s in matches)
        matched.extend(s for i,j,s in matches)
        for cid in range(4):
            tp[cid] += tc[cid]
            fp[cid] += pc[cid]-tc[cid]
            fn[cid] += gc[cid]-tc[cid]
            gt_counts[cid] += gc[cid]
            pred_counts[cid] += pc[cid]
            abs_errors[cid] += abs(pc[cid]-gc[cid])
            signed_errors[cid] += pc[cid]-gc[cid]
        total_abs += abs(len(pred)-len(gt))
        total_signed += len(pred)-len(gt)
        if not gt:
            negatives += 1
            negative_fp += len(pred)
    n = len(samples)
    per_class = {}
    for cid, name in enumerate(CLASSES):
        per_class[name] = dict(scores(tp[cid],fp[cid],fn[cid]),
                               gt_count=gt_counts[cid], predicted_count=pred_counts[cid],
                               count_mae=abs_errors[cid]/n, count_bias=signed_errors[cid]/n)
    return dict(images=n, geometry="raw" if raw_geometry else "visible_clipped",
                iou_threshold=threshold, micro=scores(sum(tp.values()),sum(fp.values()),sum(fn.values())),
                per_class=per_class, matched_mean_iou=ratio(sum(matched),len(matched)),
                invalid_responses=invalid, invalid_response_rate=invalid/n,
                negative_images=negatives, negative_false_positives=negative_fp,
                false_positives_per_negative=ratio(negative_fp,negatives),
                total_count_mae=total_abs/n, total_count_bias=total_signed/n)

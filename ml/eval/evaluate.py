"""COCO box/mask AP and labelled-attribute F1 for saved baseline predictions."""

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.utils.fashionpedia import build_garments, load_json, load_yaml


def load_dataset(path, taxonomy, mapping=None):
    """Accept COCO with taxonomy category names and optional attributes dicts.

    Fashionpedia uses its existing mapping, including part-to-garment matching.
    Boxes are COCO pixel xywh; masks are COCO polygons or RLE.
    """
    raw = load_json(path)
    categories = [{"id": i + 1, "name": name}
                  for i, name in enumerate(taxonomy["categories"])]
    category_ids = {c["name"]: c["id"] for c in categories}
    if mapping:
        rows = build_garments(raw, load_yaml(mapping), taxonomy).set_index("ann_id")
        annotations = []
        for ann in raw["annotations"]:
            if ann["id"] not in rows.index:
                continue
            row = rows.loc[ann["id"]]
            attrs = {name: str(row[name]) for name in taxonomy["attributes"]
                     if name in row and not pd.isna(row[name])}
            annotations.append({**ann, "category_id": category_ids[row["category"]],
                                "attributes": attrs, "iscrowd": ann.get("iscrowd", 0)})
    else:
        source_names = {c["id"]: c["name"] for c in raw["categories"]}
        annotations = []
        for ann in raw["annotations"]:
            category = source_names[ann["category_id"]]
            if category not in category_ids:
                raise ValueError(f"Category {category!r} is outside the taxonomy")
            attrs = ann.get("attributes", {})
            if not isinstance(attrs, dict):
                raise ValueError("COCO annotation attributes must be a name/value object")
            for name, value in attrs.items():
                if name not in taxonomy["attributes"]:
                    raise ValueError(f"Unknown attribute: {name}")
                spec = taxonomy["attributes"][name]
                values = attribute_values(taxonomy, category, name)
                if category not in spec["applies_to"] or str(value) not in values:
                    raise ValueError(f"Invalid {category}/{name}: {value!r}")
            annotations.append({**ann, "category_id": category_ids[category],
                                "attributes": {k: str(v) for k, v in attrs.items()},
                                "iscrowd": ann.get("iscrowd", 0)})
    result = {"images": raw["images"], "categories": categories, "annotations": annotations}
    if not result["images"] or not annotations:
        raise ValueError("Dataset must contain images and garment annotations")
    for key in ("images", "annotations"):
        ids = [entry["id"] for entry in result[key]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate {key} IDs")
    images = {im["id"]: im for im in result["images"]}
    for ann in annotations:
        if ann["image_id"] not in images:
            raise ValueError("Annotation references an unknown image")
        if len(ann["bbox"]) != 4 or not all(np.isfinite(ann["bbox"])) or min(ann["bbox"][2:]) <= 0:
            raise ValueError("Annotation needs a finite, positive-size xywh box")
        if not ann.get("segmentation"):
            raise ValueError("Every garment needs a segmentation for mask AP")
        ann.setdefault("area", ann["bbox"][2] * ann["bbox"][3])
    return result


def attribute_values(taxonomy, category, name):
    spec = taxonomy["attributes"][name]
    if name == "subtype":
        return [str(v) for v in taxonomy["categories"][category]]
    if "range" in spec:
        return [str(v) for v in range(spec["range"][0], spec["range"][1] + 1)]
    return [str(v) for v in spec["values"]]


def box_iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - x)
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - y)
    intersection = w * h
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union else 0.0


def attribute_metrics(dataset, predictions):
    """Category-aware greedy box matching at IoU .5, one prediction per GT.

    Unlabelled attributes are ignored; missed garments count as missing predictions.
    Per-value F1 includes values seen in ground truth or predictions for labelled GT.
    """
    ground = defaultdict(list)
    predicted = defaultdict(list)
    for ann in dataset["annotations"]:
        if not ann.get("iscrowd", 0):
            ground[ann["image_id"]].append(ann)
    for pred in predictions:
        predicted[pred["image_id"]].append(pred)
    pairs = defaultdict(list)
    for image_id, annotations in ground.items():
        matches = {}
        for pred in sorted(predicted[image_id], key=lambda p: p["score"], reverse=True):
            candidates = [(box_iou(gt["bbox"], pred["bbox"]), i)
                          for i, gt in enumerate(annotations)
                          if i not in matches and gt["category_id"] == pred["category_id"]]
            if candidates:
                overlap, index = max(candidates)
                if overlap >= 0.5:
                    matches[index] = pred
        for i, gt in enumerate(annotations):
            for name, value in gt.get("attributes", {}).items():
                pairs[name].append((str(value), matches.get(i, {}).get("attributes", {}).get(name)))
    metrics = {}
    for name, values in pairs.items():
        labels = sorted({str(v) for pair in values for v in pair if v is not None})
        per_value = {}
        for label in labels:
            tp = sum(g == p == label for g, p in values)
            fp = sum(p == label and g != label for g, p in values)
            fn = sum(g == label and p != label for g, p in values)
            per_value[label] = {"f1": 2 * tp / (2 * tp + fp + fn),
                                "support": sum(g == label for g, _ in values)}
        metrics[name] = {"macro_f1": float(np.mean([v["f1"] for v in per_value.values()])),
                         "labelled_garments": len(values),
                         "predicted_fraction": sum(p is not None for _, p in values) / len(values),
                         "per_value": per_value}
    return metrics


def evaluate(dataset, predictions):
    gt = COCO()
    gt.dataset = copy.deepcopy(dataset)
    gt.createIndex()
    # Normalize polygon and uncompressed masks once so both COCO paths agree.
    for ann in gt.dataset["annotations"]:
        ann["segmentation"] = gt.annToRLE(ann)
        ann["area"] = float(mask_utils.area(ann["segmentation"]))
    valid_images = set(gt.imgs)
    valid_categories = set(gt.cats)
    for pred in predictions:
        if pred["image_id"] not in valid_images or pred["category_id"] not in valid_categories:
            raise ValueError("Prediction references an unknown image or category")
        if not np.isfinite(pred["score"]) or not 0 <= pred["score"] <= 1:
            raise ValueError("Prediction score must be finite and in [0, 1]")
        if not pred.get("segmentation"):
            raise ValueError("Prediction is missing a mask")
    result = {"images": len(gt.imgs), "garments": len(gt.anns), "predictions": len(predictions)}
    for kind in ("bbox", "segm"):
        # COCO.loadRes takes its first result to infer format; empty detections need an explicit index.
        if predictions:
            detections = [{k: p[k] for k in ("image_id", "category_id", "score", kind if kind == "bbox" else "segmentation")}
                          for p in predictions]
            dt = gt.loadRes(detections)
        else:
            dt = COCO()
            dt.dataset = {**gt.dataset, "annotations": []}
            dt.createIndex()
        scoring = COCOeval(gt, dt, kind)
        scoring.evaluate()
        scoring.accumulate()
        scoring.summarize()
        per_class = {}
        for i, category_id in enumerate(scoring.params.catIds):
            precision = scoring.eval["precision"][:, :, i, 0, -1]
            present = precision[precision >= 0]
            per_class[gt.cats[category_id]["name"]] = float(present.mean()) if present.size else None
        result[kind] = {"map50_95": float(scoring.stats[0]), "map50": float(scoring.stats[1]),
                        "per_class_map50_95": per_class}
    result["attributes"] = attribute_metrics(dataset, predictions)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Baseline output directory")
    args = parser.parse_args()
    manifest = load_json(args.run / "manifest.json")
    if manifest["status"] != "complete":
        parser.error("Cannot rescore an incomplete run: predictions may only cover part of the dataset")
    previous = load_json(args.run / "metrics.json")
    metrics = evaluate(load_json(args.run / "ground_truth.json"), load_json(args.run / "predictions.json"))
    if "latency_seconds" in previous:
        metrics["latency_seconds"] = previous["latency_seconds"]
    (args.run / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")

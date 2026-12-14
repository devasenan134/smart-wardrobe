"""YOLO-World + SAM 2 masks + FashionCLIP attributes; no training or hosted inference."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from eval.evaluate import attribute_values, evaluate, load_dataset
from src.utils.fashionpedia import load_yaml

ML_ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def attribute_prompts(taxonomy, prompts, category):
    groups = {}
    for name, spec in taxonomy["attributes"].items():
        if category not in spec["applies_to"] or name == "color_secondary":
            continue
        # shortcut: secondary colour needs an abstention rule; forced-choice CLIP invents one on solid garments.
        values = attribute_values(taxonomy, category, name)
        template = prompts.get("attribute_templates", {}).get(name, prompts["attribute_template"])
        descriptions = prompts.get("value_text", {}).get(name, {})
        texts = [template.format(category=category, value=str(descriptions.get(int(v) if v.isdigit() else v, v)).replace("_", " "))
                 for v in values]
        groups[name] = (values, texts)
    return groups


def align_masks(segmented, count, height, width):
    """SAM's placeholder class IDs retain prompt indices after quality filtering."""
    import torch.nn.functional as functional

    masks = np.zeros((count, height, width), dtype=bool)
    if segmented.masks is not None and len(segmented.masks.data):
        data = segmented.masks.data
        if tuple(data.shape[1:]) != (height, width):
            data = functional.interpolate(data[:, None].float(), size=(height, width), mode="nearest")[:, 0]
        indices = segmented.boxes.cls.long().cpu().numpy()
        if len(set(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= count):
            raise RuntimeError("SAM returned invalid prompt indices")
        masks[indices] = data.cpu().numpy() > 0.5
    return masks


class ZeroShotBaseline:
    def __init__(self, taxonomy, prompts, detector, segmenter, fashion_clip, device, confidence, image_size):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        from ultralytics import SAM, YOLOWorld

        self.device = device
        self.confidence = confidence
        self.image_size = image_size
        self.taxonomy = taxonomy
        self.prompt_config = prompts
        self.detector = YOLOWorld(str(detector)).to(device)
        self.classes = [(text, category) for category, texts in prompts["detector"].items() for text in texts]
        if set(prompts["detector"]) != set(taxonomy["categories"]):
            raise ValueError("Detector prompts must cover exactly the taxonomy categories")
        self.detector.set_classes([text for text, _ in self.classes])
        self.segmenter = SAM(str(segmenter))
        self.processor = CLIPProcessor.from_pretrained(fashion_clip, use_fast=False)
        self.clip = CLIPModel.from_pretrained(fashion_clip, use_safetensors=True).to(device).eval()
        self.text_features = {}
        self.groups = {}
        with torch.inference_mode():
            for category in taxonomy["categories"]:
                groups = attribute_prompts(taxonomy, prompts, category)
                self.groups[category] = groups
                texts = [text for _, descriptions in groups.values() for text in descriptions]
                encoded = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True,
                                         max_length=self.clip.config.text_config.max_position_embeddings).to(device)
                features = self.clip.get_text_features(**encoded)
                self.text_features[category] = features / features.norm(dim=-1, keepdim=True)

    def predict(self, image_path, image_id, category_ids):
        import torch

        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size
        # shortcut: class-agnostic NMS can suppress tightly overlapping layers; measure this on the golden set.
        detection = self.detector.predict(image, device=self.device, conf=self.confidence,
                                          imgsz=self.image_size, agnostic_nms=True, verbose=False)[0]
        if detection.boxes is None or not len(detection.boxes):
            return []
        boxes = detection.boxes.xyxy.cpu().numpy()
        segmented = self.segmenter.predict(image, bboxes=boxes.tolist(), device=self.device,
                                           conf=0.0, verbose=False)[0]
        masks = align_masks(segmented, len(boxes), height, width)
        predictions = []
        for index, (box, mask) in enumerate(zip(boxes, masks)):
            x1, y1, x2, y2 = [float(v) for v in box]
            category = self.classes[int(detection.boxes.cls[index])][1]
            attrs, offset = {}, 0
            if mask.any():
                # White background follows FashionCLIP's product-image training domain.
                pixels = np.array(image).copy()
                pixels[~mask] = 255
                crop = Image.fromarray(pixels).crop((int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))))
                with torch.inference_mode():
                    encoded = self.processor(images=crop, return_tensors="pt").to(self.device)
                    features = self.clip.get_image_features(**encoded)
                    features = features / features.norm(dim=-1, keepdim=True)
                    scores = (features @ self.text_features[category].T)[0]
                for name, (values, _) in self.groups[category].items():
                    attrs[name] = values[int(scores[offset:offset + len(values)].argmax())]
                    offset += len(values)
            rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            predictions.append({"image_id": image_id, "category_id": category_ids[category],
                                "score": float(detection.boxes.conf[index]),
                                "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "segmentation": rle, "attributes": attrs})
        return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory; never overwrites a run")
    parser.add_argument("--fashionpedia", action="store_true", help="Map Fashionpedia labels into the taxonomy")
    parser.add_argument("--limit", type=int, default=50, help="Seeded sample size; 0 means all images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="cpu, mps, or CUDA device index")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--detector", type=Path, default=ML_ROOT / "weights/yolov8s-worldv2.pt")
    parser.add_argument("--segmenter", type=Path, default=ML_ROOT / "weights/sam2.1_t.pt")
    parser.add_argument("--fashion-clip", default="patrickjohncyh/fashion-clip")
    args = parser.parse_args()
    if args.limit < 0 or not 0 < args.confidence <= 1 or args.image_size <= 0:
        parser.error("limit must be nonnegative, confidence in (0, 1], and image-size positive")
    taxonomy_path, prompts_path = ML_ROOT / "configs/taxonomy.yaml", ML_ROOT / "configs/prompts.yml"
    mapping_path = ML_ROOT / "configs/fashionpedia_map.yaml" if args.fashionpedia else None
    taxonomy, prompts = load_yaml(taxonomy_path), load_yaml(prompts_path)
    dataset = load_dataset(args.annotations, taxonomy, mapping_path)
    images = sorted(dataset["images"], key=lambda im: im["id"])
    if args.limit and len(images) > args.limit:
        images = random.Random(args.seed).sample(images, args.limit)
    ids = {im["id"] for im in images}
    dataset["images"] = images
    dataset["annotations"] = [ann for ann in dataset["annotations"] if ann["image_id"] in ids]
    if not dataset["annotations"]:
        raise ValueError("Selected sample has no garment annotations; choose a larger sample")
    for image in images:
        path = (args.images / image["file_name"]).resolve()
        if not path.is_relative_to(args.images.resolve()):
            raise ValueError(f"Image path escapes image directory: {image['file_name']}")
        with Image.open(path) as source:
            if source.size != (image["width"], image["height"]):
                raise ValueError(f"Image dimensions differ from annotations: {path}")
            source.verify()
    args.output.mkdir(parents=True, exist_ok=False)
    cache = ML_ROOT / "weights"
    cache.mkdir(exist_ok=True)
    (cache / "ultralytics").mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache / "ultralytics"))
    # Seed our private settings before Ultralytics imports and freezes its weights directory.
    settings_path = Path(os.environ["YOLO_CONFIG_DIR"]) / "Ultralytics/settings.json"
    if not settings_path.exists():
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(settings_path, {"weights_dir": str(cache), "sync": False})
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    manifest = {"status": "incomplete", "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "taxonomy_version": taxonomy["version"], "image_ids": [im["id"] for im in images],
                "input_sha256": {str(p): sha256(p) for p in [args.annotations, taxonomy_path, prompts_path] + ([mapping_path] if mapping_path else [])},
                "code_sha256": {str(p.relative_to(ML_ROOT)): sha256(p) for p in
                                [Path(__file__), ML_ROOT / "eval/evaluate.py", ML_ROOT / "src/utils/fashionpedia.py"]},
                "image_sha256": {im["file_name"]: sha256(args.images / im["file_name"]) for im in images},
                "versions": {name: importlib.metadata.version(name) for name in ["torch", "ultralytics", "transformers", "pycocotools"]}}
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "ground_truth.json", dataset)
    started = time.perf_counter()
    model = ZeroShotBaseline(taxonomy, prompts, args.detector, args.segmenter, args.fashion_clip,
                             args.device, args.confidence, args.image_size)
    manifest["initialization_seconds"] = time.perf_counter() - started
    manifest["weight_sha256"] = {str(p): sha256(p) for p in [args.detector, args.segmenter]}
    from ultralytics.utils import WEIGHTS_DIR
    text_checkpoint = WEIGHTS_DIR / "clip/ViT-B-32.pt"
    manifest["weight_sha256"][str(text_checkpoint)] = sha256(text_checkpoint)
    manifest["fashion_clip_revision"] = model.clip.config._commit_hash
    category_ids = {c["name"]: c["id"] for c in dataset["categories"]}
    predictions, seconds = [], []
    for i, image in enumerate(images):
        started = time.perf_counter()
        predictions.extend(model.predict(args.images / image["file_name"], image["id"], category_ids))
        seconds.append(time.perf_counter() - started)
        write_json(args.output / "predictions.json", predictions)
        print(f"[{i + 1}/{len(images)}] {image['file_name']}: {seconds[-1]:.2f}s", flush=True)
    metrics = evaluate(dataset, predictions)
    metrics["latency_seconds"] = {"p50": float(np.percentile(seconds, 50)), "p95": float(np.percentile(seconds, 95)),
                                  "per_image": seconds, "includes": "detection, masks, crop attributes; excludes model initialization"}
    write_json(args.output / "metrics.json", metrics)
    manifest["status"] = "complete"
    write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()

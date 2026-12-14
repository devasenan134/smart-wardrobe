"""Private Label Studio interactive backend for the Smart Wardrobe golden set."""

import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import cv2
import numpy as np
import torch
from flask import Flask, abort, request
from label_studio_sdk.converter.brush import mask2rle
from ultralytics import SAM

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
VERSION = "sam2.1-t-clicks-v1"
CATEGORIES = {"shirt", "top", "skirt", "pants", "shoes", "accessory", "dress", "outerwear", "bag"}
IMAGE_ROOT = Path(os.environ["WARDROBE_LABEL_IMAGES"]).resolve(strict=True)
torch.set_num_threads(2)
model = SAM(os.environ["WARDROBE_SAM_WEIGHTS"])


def image_path(data):
    source = data.get("image") or data.get("$undefined$")
    if not isinstance(source, str):
        abort(400, "Task is missing its image")
    url = urlsplit(source)
    prefix = "smart-wardrobe/"
    relative = parse_qs(url.query).get("d", [""])[0]
    if url.path != "/data/local-files/" or not relative.startswith(prefix):
        abort(400, "Only Smart Wardrobe local storage images are supported")
    path = (IMAGE_ROOT / relative.removeprefix(prefix)).resolve()
    if not path.is_relative_to(IMAGE_ROOT) or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        abort(400, "Invalid image path")
    if not path.is_file():
        abort(404, "Task image was not found in local storage")
    return path


@app.get("/")
@app.get("/health")
def health():
    return {"status": "UP", "model_class": "SamClickMasks"}


@app.post("/setup")
def setup():
    return {"model_version": VERSION}


@app.post("/predict")
def predict():
    payload = request.get_json()
    context = payload.get("params", {}).get("context") or {}
    clicks = [result for result in context.get("result", []) if result.get("from_name") == "sam_points"]
    if not clicks:
        return {"results": []}
    tasks = payload.get("tasks", [])
    if len(tasks) != 1 or len(clicks) > 100:
        abort(400, "Expected one task and up to 100 clicks")
    image = cv2.imread(str(image_path(tasks[0]["data"])))
    if image is None:
        abort(422, "Could not decode task image")
    height, width = image.shape[:2]
    points = []
    labels = []
    category = None
    for click in clicks:
        value = click.get("value", {})
        categories = value.get("keypointlabels", [])
        x, y = value.get("x"), value.get("y")
        if (
            click.get("type") != "keypointlabels"
            or click.get("image_rotation", 0)
            or len(categories) != 1
            or categories[0] not in CATEGORIES
            or (category is not None and categories[0] != category)
            or not all(isinstance(coord, (int, float)) and 0 <= coord <= 100 for coord in (x, y))
        ):
            abort(400, "Expected unrotated clicks for one garment category")
        category = categories[0]
        points.append([min(x * width / 100, width - 1), min(y * height / 100, height - 1)])
        labels.append(int(bool(click.get("is_positive", True))))
    if not any(labels):
        return {"results": []}

    result, = model.predict(image, points=[points], labels=[labels], device="cpu", verbose=False)
    if result.masks is None or not len(result.masks.data):
        return {"results": []}
    mask = result.masks.data[0].cpu().numpy().astype(np.uint8)
    if mask.shape != (height, width) or not mask.any():
        return {"results": []}
    region = {
        "id": uuid4().hex[:10],
        "from_name": "sam_mask",
        "to_name": "image",
        "type": "brushlabels",
        "original_width": width,
        "original_height": height,
        "image_rotation": 0,
        "value": {"format": "rle", "rle": mask2rle(mask * 255), "brushlabels": [category]},
    }
    return {"results": [{"result": [region], "model_version": VERSION}]}

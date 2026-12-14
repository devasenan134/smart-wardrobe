# ML workspace

Run commands from `ml/`. Install the locked environment with `uv sync --locked`.
The API environment is separate.

## Zero-shot baseline

Recorded development benchmark: [100-image Fashionpedia validation result](baselines/results/fashionpedia-val-100-v1.json).

The baseline runs locally: YOLO-World detects garments, SAM 2.1 tiny produces a
mask for each box, and FashionCLIP chooses attributes on masked garment crops.
Detector synonyms map back to the nine taxonomy categories. Class-agnostic NMS
suppresses duplicate boxes from overlapping synonyms. No model is trained.
SAM mask outputs are aligned by their original prompt index. If SAM produces no
usable mask for a box, the box still counts in detection AP; its empty mask and
missing attributes count as failures rather than silently dropping the detection.

```bash
uv run python -m baselines.zero_shot \
  --annotations data/fashionpedia/annotations/instances_attributes_val2020.json \
  --images data/fashionpedia/images/test --fashionpedia \
  --limit 20 --seed 42 --device cpu \
  --output experiments/runs/zero-shot-fashionpedia-val-20
```

The first run downloads public weights; photos are processed locally. Checkpoints
and caches live under `weights/` and are ignored by Git. `--device 0` selects a
CUDA GPU; `--device mps` selects Apple GPU support where available. `--limit 0`
scores the entire dataset. Output must be a new directory to preserve prior runs.
After the initial download, prefix the command with `HF_HUB_OFFLINE=1` to use cached
FashionCLIP weights without metadata requests. Use `--limit 100 --seed 42` to
reproduce the recorded development sample with a new output directory.

Each run saves:

- `ground_truth.json`: exact evaluated images, mapped categories and labels.
- `predictions.json`: pixel-space COCO xywh boxes, confidence, compressed RLE masks
  and attribute dictionaries. Saved after each image, so partial work survives a failure.
- `manifest.json`: completion status, arguments, selected image IDs, input/image and
  weight SHA-256 hashes, FashionCLIP revision and package versions.
- `metrics.json`: COCO box/mask mAP at IoU .50–.95, AP50, per-category AP,
  per-attribute macro-F1, per-value F1/support and inference p50/p95 latency.

Attribute evaluation matches predictions to ground truth once per image, in
confidence order, requiring the same category and box IoU ≥ .5. A missed garment
counts as a missing attribute prediction. Missing ground-truth labels are ignored;
they are never treated as negative examples. Macro-F1 averages values seen in the
labelled targets or their predictions. Extra detections are penalized by COCO AP,
not attribute F1. These are end-to-end attribute scores, not scores on oracle crops.

FashionCLIP uses forced choice among applicable taxonomy values, including subtype;
its similarity scores are not calibrated probabilities. Secondary colour is omitted
because forced choice would invent one for solid garments. Material, warmth and
formality are hypotheses, not reliable measurements. Fashionpedia has no colour,
formality or warmth ground truth, so it cannot evaluate those attributes. Retrieval
metrics need separate identity/relevance labels and are outside this baseline.

### Golden-set input

The [GoldenSet project in Loom](https://loom.craftingtable.cc/projects/1/data?tab=1)
supports click-assisted masks. Enable **Auto-Annotation**, pick a category under
**Smart points**, and click inside one garment. Add include or exclude points to
refine the mask, accept it, then use **Brush and eraser** to fix its edge before
submitting. Start a fresh mask for each item. Keep the rejected `agy` drafts on
tasks 44, 64 and 79 out of evaluation.

The CPU backend is `label_studio_sam.py` with the existing `sam2.1_t.pt`
weights. On `craftingtable` it runs as the `smart-wardrobe-sam` user service.
The model proxy is private to the Label Studio Docker network. The Compose
override excludes that single proxy IP from the installed version's blocked
subnets. Recheck those subnets when upgrading Label Studio. The service resolves
images only from the Smart Wardrobe folder in Loom's local file storage.

Preserve brush masks by exporting native Label Studio JSON. The evaluator needs
COCO mask RLE and boxes derived from the masks. Label Studio brush RLE requires
conversion before scoring.

The golden set is held out from training and tuning. Export COCO instance
segmentation with category **names** from `configs/taxonomy.yaml`; category IDs may
be arbitrary. Each garment needs a pixel xywh box, COCO polygon/RLE segmentation,
image ID, category ID and unique annotation ID. Optional `attributes` is a JSON
object using taxonomy names/values, for example:

```json
{"id": 1, "image_id": 1, "category_id": 7, "bbox": [10, 20, 100, 200],
 "segmentation": [[10,20,110,20,110,220,10,220]], "area": 20000,
 "iscrowd": 0, "attributes": {"pattern": "solid", "color_primary": "navy"}}
```

Include standard COCO `images`, `categories` and `annotations` arrays. Image records
need `id`, `file_name`, `width` and `height`; image paths are relative to `--images`.
Only label attributes you can establish. Numeric formality/warmth values are accepted
as numbers or strings. Do not pass `--fashionpedia` for a taxonomy-labelled golden set.

```bash
uv run python -m baselines.zero_shot \
  --annotations data/goldenset/annotations.json --images data/goldenset/images \
  --limit 0 --output experiments/runs/zero-shot-golden-v1
```

A Fashionpedia validation run is a development benchmark, **not** evidence of
performance on hanging clothes, flat lays, screenshots or real user uploads.
Do not tune prompts on the golden set after inspecting its results.

### Checks and rescoring

```bash
uv run python -m unittest discover -s tests -v
uv run python -m eval.evaluate experiments/runs/zero-shot-fashionpedia-val-20
```

Rescoring uses saved labels/predictions without loading models and preserves the
original latency measurements. It rejects incomplete runs because a failed run can
contain partial predictions.

Model references: [YOLO-World](https://docs.ultralytics.com/models/yolo-world/),
[SAM 2](https://docs.ultralytics.com/models/sam-2/),
[FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip).
These research dependencies retain their own licenses; see [NOTICE](../NOTICE)
before using this stack commercially.

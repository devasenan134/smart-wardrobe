"""Small, model-free checks for the benchmark's scoring and label handling."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from pycocotools import mask as mask_utils

from baselines.zero_shot import align_masks, attribute_prompts
from eval.evaluate import attribute_metrics, evaluate, load_dataset
from src.utils.fashionpedia import load_yaml

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    rle = mask_utils.encode(np.asfortranarray(np.ones((10, 10), dtype=np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    ann = {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10],
           "segmentation": rle, "area": 100, "iscrowd": 0,
           "attributes": {"pattern": "solid"}}
    dataset = {"images": [{"id": 1, "file_name": "x.png", "width": 10, "height": 10}],
               "categories": [{"id": 1, "name": "shirt"}], "annotations": [ann]}
    return dataset, [{**ann, "score": 0.9}]


class EvaluationTests(unittest.TestCase):
    def test_filtered_sam_masks_keep_original_box_indices(self):
        import torch

        segmented = SimpleNamespace(masks=SimpleNamespace(data=torch.tensor([[[0., 1.], [0., 1.]],
                                                                            [[1., 0.], [1., 0.]]])),
                                    boxes=SimpleNamespace(cls=torch.tensor([2., 0.])))
        masks = align_masks(segmented, 3, 4, 4)
        self.assertEqual(masks.shape, (3, 4, 4))
        self.assertFalse(masks[1].any())
        self.assertTrue(masks[0, :, :2].all())
        self.assertTrue(masks[2, :, 2:].all())
        segmented.boxes.cls = torch.tensor([2., 2.])
        with self.assertRaisesRegex(RuntimeError, "invalid prompt indices"):
            align_masks(segmented, 3, 4, 4)

    def test_all_sam_masks_filtered_returns_empty_masks(self):
        masks = align_masks(SimpleNamespace(masks=None), 3, 4, 4)
        self.assertEqual(masks.shape, (3, 4, 4))
        self.assertFalse(masks.any())

    def test_perfect_predictions_and_masks(self):
        dataset, predictions = fixture()
        original = copy.deepcopy(dataset)
        result = evaluate(dataset, predictions)
        self.assertAlmostEqual(result["bbox"]["map50_95"], 1.0)
        self.assertAlmostEqual(result["segm"]["map50_95"], 1.0)
        self.assertEqual(result["attributes"]["pattern"]["macro_f1"], 1)
        self.assertEqual(dataset, original)

    def test_empty_predictions_count_as_misses(self):
        dataset, _ = fixture()
        result = evaluate(dataset, [])
        self.assertEqual(result["bbox"]["map50_95"], 0)
        self.assertEqual(result["segm"]["map50_95"], 0)
        self.assertEqual(result["attributes"]["pattern"]["macro_f1"], 0)

    def test_polygon_ground_truth_matches_rle_prediction(self):
        dataset, predictions = fixture()
        dataset["annotations"][0]["segmentation"] = [[0, 0, 10, 0, 10, 10, 0, 10]]
        self.assertAlmostEqual(evaluate(dataset, predictions)["segm"]["map50_95"], 1)

    def test_duplicate_cannot_cover_two_garments(self):
        dataset, predictions = fixture()
        dataset["annotations"].append({**dataset["annotations"][0], "id": 2})
        result = attribute_metrics(dataset, predictions)["pattern"]
        self.assertEqual(result["labelled_garments"], 2)
        self.assertEqual(result["predicted_fraction"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)

    def test_wrong_category_or_low_overlap_cannot_match(self):
        dataset, predictions = fixture()
        predictions[0]["category_id"] = 2
        self.assertEqual(attribute_metrics(dataset, predictions)["pattern"]["macro_f1"], 0)
        predictions[0]["category_id"] = 1
        predictions[0]["bbox"] = [20, 20, 10, 10]
        self.assertEqual(attribute_metrics(dataset, predictions)["pattern"]["macro_f1"], 0)

    def test_wrong_value_and_unlabelled_attributes(self):
        dataset, predictions = fixture()
        predictions[0]["attributes"] = {"pattern": "striped", "material": "cotton"}
        result = attribute_metrics(dataset, predictions)
        self.assertEqual(result["pattern"]["macro_f1"], 0)
        self.assertNotIn("material", result)
        self.assertEqual(set(result["pattern"]["per_value"]), {"solid", "striped"})

    def test_coco_taxonomy_ids_are_remapped(self):
        dataset, _ = fixture()
        dataset["categories"][0]["id"] = 73
        dataset["annotations"][0]["category_id"] = 73
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            path.write_text(json.dumps(dataset))
            taxonomy = load_yaml(ROOT / "configs/taxonomy.yaml")
            result = load_dataset(path, taxonomy)
            self.assertEqual(result["annotations"][0]["category_id"], 1)
            dataset["annotations"][0]["attributes"]["pattern"] = "invalid"
            path.write_text(json.dumps(dataset))
            with self.assertRaisesRegex(ValueError, "Invalid"):
                load_dataset(path, taxonomy)

    def test_prompts_respect_category_applicability(self):
        taxonomy = load_yaml(ROOT / "configs/taxonomy.yaml")
        prompts = load_yaml(ROOT / "configs/prompts.yml")
        for category in taxonomy["categories"]:
            groups = attribute_prompts(taxonomy, prompts, category)
            self.assertEqual(groups["subtype"][0], taxonomy["categories"][category])
            self.assertNotIn("color_secondary", groups)
            self.assertTrue(all(text for _, texts in groups.values() for text in texts))
        self.assertNotIn("sleeve_length", attribute_prompts(taxonomy, prompts, "shoes"))


if __name__ == "__main__":
    unittest.main()

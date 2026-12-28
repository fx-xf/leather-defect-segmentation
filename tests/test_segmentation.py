import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cnn.data import ROOT, build, sample
from cnn.demo import scores
from cnn.evaluate import verify_report
from cnn.model import load_model, predict_mask
from cnn.train import Patches


class SegmentationTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(scores([0], [0]), {"f1": 1.0, "iou": 1.0})
        self.assertEqual(scores([1], [0])["iou"], 0.0)
        self.assertAlmostEqual(scores([1, 1, 0], [1, 0, 1])["iou"], 1 / 3)
        self.assertEqual(scores([1, 1, 0], [1, 0, 1])["f1"], 0.5)
        with self.assertRaises(ValueError):
            scores([0], [0, 1])

    def test_report(self):
        self.assertEqual(len(verify_report()), 4)

    def test_masks_do_not_depend_on_noise(self):
        a, m = sample(12, 100, 0.05)
        b, n = sample(12, 100, 0.5)
        np.testing.assert_array_equal(m, n)
        self.assertFalse(np.array_equal(a, b))

    def test_checkpoint_and_edges(self):
        torch.set_num_threads(2)
        model = load_model(ROOT / "weights/unet.pt", "cpu")
        image, truth = sample()
        out = predict_mask(model, image, "cpu")
        self.assertGreater(scores(truth, out)["f1"], 0.7)
        cropped = image[:131, :189]
        a = predict_mask(model, cropped, "cpu", tile=96, batch_size=1)
        b = predict_mask(model, cropped, "cpu", tile=96, batch_size=4)
        self.assertEqual(a.shape, cropped.shape)
        np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            predict_mask(model, cropped, "cpu", tile=101)

    def test_packbits_non_aligned_crop(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "data"
            build(folder, size=117, count=10)
            manifest = json.loads((folder / "manifest.json").read_text())
            dataset = Patches(folder, manifest, "train", 96, 1)
            for i in range(len(dataset)):
                entry = manifest["records"][dataset.ids[i]]
                x, y = sample(2026 + dataset.ids[i], 117, entry["variance"])
                top, left = np.random.default_rng([318, 0, i]).integers(0, 22, size=2)
                image, mask = dataset[i]
                np.testing.assert_array_equal(mask[0], y[top : top + 96, left : left + 96])
                np.testing.assert_array_equal(image[0], x[top : top + 96, left : left + 96])


if __name__ == "__main__":
    unittest.main()

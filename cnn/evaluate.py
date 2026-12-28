"""Evaluate the local fixture, or recalculate means from the archived report."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import ROOT


def summarize(rows):
    summary = {}
    for variance in sorted({r["vard"] for r in rows}):
        part = [r["scores"] for r in rows if r["vard"] == variance]
        summary[str(variance)] = {
            method: {
                score: float(np.mean([p[method][score] for p in part])) for score in ("f1", "iou")
            }
            for method in part[0]
        }
    return summary


def verify_report():
    report = json.loads((ROOT / "results/evaluation.json").read_text())
    rows = report["images"]
    pairs = {(r["mask_id"], r["vard"]) for r in rows}
    expected = {(i, v) for i in report["test_ids"] for v in (0.05, 0.1, 0.3, 0.5)}
    if pairs != expected or len(rows) != 80 or len(pairs) != len(rows):
        raise ValueError("Expected 20 test masks at each of four noise levels.")
    table = summarize(rows)
    for var, methods in table.items():
        for name, metrics in methods.items():
            for key, value in metrics.items():
                if not np.isclose(report["summary"][var][name][key], value, atol=1e-12, rtol=0):
                    raise ValueError(f"Inconsistent mean for {var=} {name=} {key=}")
    return table


def evaluate(directory, weights, compare):
    import torch
    from .demo import scores
    from .model import load_model, predict_mask

    info = json.loads((directory / "manifest.json").read_text())
    images = np.load(directory / "images.npy", mmap_mode="r", allow_pickle=False)
    masks = np.load(directory / "masks_packed.npy", mmap_mode="r", allow_pickle=False)

    def pair(i):
        return images[i], np.unpackbits(masks[i], axis=-1, count=info["size"]).astype(bool)

    if compare:
        from .baselines import features, fit_boosting, kmeans_baseline
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=2):
            clf = fit_boosting(pair(r["mask_id"]) for r in info["records"] if r["split"] == "train")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(weights, "cpu")
    rows = []
    for r in info["records"]:
        if r["split"] != "test":
            continue
        image, mask = pair(r["mask_id"])
        metrics = {"cnn": scores(mask, predict_mask(model, image, "cpu"))}
        if compare:
            with threadpool_limits(limits=2):
                pred = clf.predict(features(image)).reshape(mask.shape)
                metrics.update(
                    boosting=scores(mask, pred),
                    kmeans=scores(mask, kmeans_baseline(image).reshape(mask.shape)),
                )
        rows.append(metrics)
    if not rows:
        raise ValueError("No test images.")
    return {k: {m: float(np.mean([r[k][m] for r in rows])) for m in ("f1", "iou")} for k in rows[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, help="Use this fixture instead of the archived report."
    )
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/unet.pt")
    parser.add_argument(
        "--compare", action="store_true", help="Fit boosting and run k-means on the fixture."
    )
    args = parser.parse_args()
    if not args.dataset and args.compare:
        parser.error("--compare requires --dataset")
    result = evaluate(args.dataset, args.weights, args.compare) if args.dataset else verify_report()
    print(json.dumps(result, indent=2))

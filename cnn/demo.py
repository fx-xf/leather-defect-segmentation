"""Run the saved U-Net against one reproducible synthetic defect field."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import ROOT, sample
from .model import get_device, load_model, predict_mask


def scores(target, prediction):
    target, prediction = np.asarray(target, bool), np.asarray(prediction, bool)
    if target.shape != prediction.shape:
        raise ValueError("Masks must have the same shape.")
    common = np.count_nonzero(target & prediction)
    union = np.count_nonzero(target | prediction)
    if not union:
        return {"f1": 1.0, "iou": 1.0}
    return {"f1": 2 * common / (union + common), "iou": common / union}


def write_panels(out, image, truth, prediction):
    out.mkdir(exist_ok=True, parents=True)
    for name, array in (("image", image), ("target", truth), ("prediction", prediction)):
        pixels = array if name == "image" else array.astype("uint8") * 255
        Image.fromarray(pixels).save(out / f"{name}.png")
    overlay = np.stack([image] * 3, axis=-1)
    overlay[prediction] = 0.43 * overlay[prediction] + 0.57 * np.array([200, 255, 46])
    overlay[prediction & ~truth] = [252, 118, 68]
    overlay[~prediction & truth] = [145, 106, 255]
    Image.fromarray(overlay).save(out / "overlay.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/unet.pt")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--variance", type=float, default=0.10)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = get_device(args.device)
    model = load_model(args.weights, device)
    x, y = sample(args.seed, args.size, args.variance)
    pred = predict_mask(model, x, device)
    write_panels(args.out, x, y, pred)
    result = scores(y, pred)
    print(f"seed={args.seed}  F1={result['f1']:.4f}  IoU={result['iou']:.4f}  {args.out}")


if __name__ == "__main__":
    main()

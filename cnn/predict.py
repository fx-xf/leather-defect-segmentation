"""Segment a grayscale or RGB image and save its binary mask as PNG."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .data import ROOT
from .model import get_device, load_model, predict_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "unet.pt")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    device = get_device(args.device)
    model = load_model(args.weights, device)
    with Image.open(args.image) as source:
        image = np.array(source.convert("L"))
    mask = predict_mask(model, image, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output, format="PNG")
    print(f"Доля пикселей, выделенных сетью: {mask.mean():.2%}")


if __name__ == "__main__":
    main()

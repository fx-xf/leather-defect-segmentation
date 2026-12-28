"""Small reproducible fixture for training without the original texture or masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def sample(seed=17, size=256, variance=0.1):
    """Return a grayscale texture and the mask where local variance is increased."""
    if not (64 <= size <= 2048 and 0 <= variance <= 1):
        raise ValueError("Expected 64..2048 pixels and a variance between zero and one.")
    rng = np.random.default_rng(seed)
    grain = rng.normal(123, 6, (size, size))
    for cell, amplitude in [(5, 8), (14, 7), (55, 11)]:
        n = max(2, size // cell)
        field = Image.fromarray(rng.standard_normal((n, n)).astype(np.float32))
        grain += amplitude * np.asarray(field.resize((size, size), Image.Resampling.BICUBIC))
    target = Image.new("L", (size, size))
    draw = ImageDraw.Draw(target)
    # An irregular edge is more revealing than a perfectly rectangular target.
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    for cx, cy, rx, ry in [
        (0.52, 0.48, 0.30, 0.12),
        (0.30, 0.80, 0.12, 0.045),
        (0.76, 0.21, 0.07, 0.06),
    ]:
        theta = rng.uniform(-0.9, 0.9)
        phase = rng.uniform(0, 2 * np.pi)
        r = (
            1
            + 0.16 * np.sin(3 * t + phase)
            + 0.11 * np.cos(7 * t - phase)
            + rng.normal(0, 0.03, t.shape)
        )
        x, y = rx * np.cos(t) * r, ry * np.sin(t) * r
        center = np.array([cx, cy]) + rng.uniform(-0.052, 0.052, 2)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        outline = size * (center[:, None] + rot @ np.stack((x, y)))
        draw.polygon([tuple(pt) for pt in outline.T], fill=1)
    mask = np.asarray(target, dtype=bool)
    image = grain + mask * rng.normal(0, 255 * np.sqrt(variance), mask.shape)
    image = Image.fromarray(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(0.5))), mask


def build(out, size=192, count=64, seed=2026):
    if count < 10 or not 96 <= size <= 1024:
        raise ValueError("Expected at least 10 images sized 96..1024.")
    out.mkdir(parents=True, exist_ok=False)
    images = np.lib.format.open_memmap(
        out / "images.npy", mode="w+", dtype="u1", shape=(count, size, size)
    )
    masks = np.lib.format.open_memmap(
        out / "masks_packed.npy", mode="w+", dtype="u1", shape=(count, size, (size + 7) // 8)
    )
    rng = np.random.default_rng(seed)
    records = []
    for i in range(count):
        variance = float(np.exp(rng.uniform(np.log(0.02), np.log(0.5))))
        images[i], mask = sample(seed + i, size, variance)
        masks[i] = np.packbits(mask, axis=1)
        split = {0: "test", 1: "val"}.get(i % 10, "train")
        records.append({"mask_id": i, "split": split, "variance": variance})
    images.flush()
    masks.flush()
    manifest = {"version": 1, "size": size, "seed": seed, "records": records}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dataset_cnn")
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    build(args.out, args.size, args.count)

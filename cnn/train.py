"""Train U-Net on native-resolution crops and select by validation F1."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import ROOT
from .model import UNet, get_device


class Patches(Dataset):
    def __init__(self, directory, manifest, subset, patch, copies):
        self.directory = directory
        self.ids = [row["mask_id"] for row in manifest["records"] if row["split"] == subset]
        self.seed = 318 if subset == "train" else 927
        self.patch = patch
        self.size = manifest["size"]
        self.copies = copies
        self.epoch = 0
        self.images = self.masks = None

    def __len__(self):
        return len(self.ids) * self.copies

    def __getitem__(self, index):
        if self.images is None:
            self.images = np.load(self.directory / "images.npy", mmap_mode="r", allow_pickle=False)
            self.masks = np.load(
                self.directory / "masks_packed.npy", mmap_mode="r", allow_pickle=False
            )
        mask_id = self.ids[index // self.copies]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        y, x = rng.integers(0, self.size - self.patch + 1, size=2)
        image = self.images[mask_id, y : y + self.patch, x : x + self.patch]
        packed = self.masks[mask_id, y : y + self.patch, x // 8 : (x + self.patch + 7) // 8]
        mask = np.unpackbits(packed, axis=-1)[:, x % 8 : x % 8 + self.patch]
        return image[None].copy(), mask[None].copy()


def criterion(logits, targets):
    scores = logits.float().sigmoid()
    dims = (1, 2, 3)
    overlap = (scores * targets).sum(dims)
    total = scores.sum(dims) + targets.sum(dims)
    dice_loss = 1 - ((2 * overlap + 1) / (total + 1)).mean()
    return F.binary_cross_entropy_with_logits(logits.float(), targets) + dice_loss


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device)
    counts = torch.zeros(3, dtype=torch.int64, device=device)
    for images, masks in loader:
        images = (
            images.to(
                device=device,
                dtype=torch.float32,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            / 255
        )
        masks = masks.to(device=device, dtype=torch.float32, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(images)
            loss = criterion(logits, masks)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        loss_sum += loss.detach() * len(images)
        if not training:
            predicted, expected = logits >= 0, masks > 0
            counts += torch.stack(((predicted & expected).sum(), predicted.sum(), expected.sum()))
    tp, predicted, expected = counts.tolist()
    return (loss_sum / len(loader.dataset)).item(), (
        2 * tp / (predicted + expected) if predicted + expected else 1.0
    )


def save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset_cnn")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "cnn")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--patches-per-mask", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest_bytes = (args.dataset / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["version"] != 1 or not 16 <= args.patch <= manifest["size"] or args.patch % 8:
        parser.error("Проверь версию датасета и размер патча. Размер должен делиться на 8.")
    if min(args.epochs, args.width, args.batch_size, args.patches_per_mask, args.threads) < 1:
        parser.error("Числовые параметры обучения должны быть положительными.")
    if args.workers < 0:
        parser.error("Число workers должно быть неотрицательным.")
    args.out.mkdir(parents=True, exist_ok=True)
    latest, best_path = args.out / "last.pt", args.out / "best.pt"
    if args.resume and not latest.is_file():
        parser.error("В указанном --out отсутствует last.pt.")
    if not args.resume and (latest.exists() or best_path.exists()):
        parser.error("Выбери новый --out или укажи --resume.")
    config = {
        "manifest": hashlib.sha256(manifest_bytes).hexdigest(),
        "width": args.width,
        "patch": args.patch,
        "batch_size": args.batch_size,
        "patches_per_mask": args.patches_per_mask,
    }
    device = get_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Устройство: {device_name}", flush=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    model = UNet(args.width).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best, history = 0, -1.0, []
    if args.resume:
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            parser.error("Датасет или параметры отличаются от сохранённой контрольной точки.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler.is_enabled() and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
        start, best, history = checkpoint["epoch"], checkpoint["best"], checkpoint["history"]
    train = Patches(args.dataset, manifest, "train", args.patch, args.patches_per_mask)
    val = Patches(args.dataset, manifest, "val", args.patch, 2)
    options = dict(
        batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(val, **options)
    for epoch in range(start, args.epochs):
        started = perf_counter()
        train.epoch = epoch
        order = torch.Generator().manual_seed(2026 + epoch)
        train_loader = DataLoader(train, shuffle=True, generator=order, **options)
        train_loss, _ = run_epoch(model, train_loader, device, optimizer, scaler)
        val_loss, val_f1 = run_epoch(model, val_loader, device)
        row = dict(
            epoch=epoch + 1,
            train_loss=train_loss,
            val_loss=val_loss,
            val_f1=val_f1,
            seconds=round(perf_counter() - started, 2),
            device=device_name,
        )
        history.append(row)
        print(row, flush=True)
        payload = {"model": model.state_dict(), "width": args.width}
        if val_f1 > best:
            best = val_f1
            save(best_path, payload)
        save(
            latest,
            {
                **payload,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": config,
                "epoch": epoch + 1,
                "best": best,
                "history": history,
            },
        )
        (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

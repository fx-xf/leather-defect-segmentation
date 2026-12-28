"""A compact U-Net that retains fine texture through skip connections."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def block(n_in, n_out):
    return nn.Sequential(
        nn.Conv2d(n_in, n_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(n_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(n_out, n_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(n_out),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        channels = [width * 2**i for i in range(4)]
        self.encoder = nn.ModuleList(block(a, b) for a, b in zip([1] + channels, channels))
        self.upsample = nn.ModuleList(
            nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in zip(channels[:0:-1], channels[-2::-1])
        )
        self.decoder = nn.ModuleList(block(2 * c, c) for c in channels[-2::-1])
        self.output = nn.Conv2d(width, 1, 1)

    def forward(self, image):
        x = self.encoder[0](image)
        skips = []
        for encoder in self.encoder[1:]:
            skips.append(x)
            x = encoder(F.max_pool2d(x, 2))
        for up, decoder, skip in zip(self.upsample, self.decoder, reversed(skips)):
            x = decoder(torch.cat((up(x), skip), dim=1))
        return self.output(x)


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("PyTorch не видит CUDA. Проверь сборку PyTorch и драйвер NVIDIA.")
    return torch.device(name)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet(checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device=device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def predict_mask(model, image, device, tile=256, batch_size=4):
    """Predict at native resolution with context around each tile."""
    if tile <= 0 or tile % 8 or batch_size < 1:
        raise ValueError("Use a tile divisible by 8 and a positive batch size.")
    if image.ndim != 2 or min(image.shape) == 0 or image.dtype != np.uint8:
        raise ValueError("Expected a non-empty grayscale uint8 image.")
    halo = 64
    height, width = image.shape
    full_h, full_w = ((side + tile - 1) // tile * tile for side in image.shape)
    padded = np.pad(
        image, ((halo, halo + full_h - height), (halo, halo + full_w - width)), mode="edge"
    )
    coords = [(y, x) for y in range(0, full_h, tile) for x in range(0, full_w, tile)]
    result = np.empty((full_h, full_w), dtype=bool)
    for start in range(0, len(coords), batch_size):
        batch = coords[start : start + batch_size]
        extent = tile + 2 * halo
        patches = np.stack([padded[y : y + extent, x : x + extent] for y, x in batch])
        images = (
            torch.from_numpy(patches[:, None]).to(
                device=device, dtype=torch.float32, memory_format=torch.channels_last
            )
            / 255
        )
        logits = model(images)
        masks = (logits[:, 0, halo : halo + tile, halo : halo + tile] >= 0).cpu().numpy()
        for (y, x), mask in zip(batch, masks):
            result[y : y + tile, x : x + tile] = mask
    return result[:height, :width]

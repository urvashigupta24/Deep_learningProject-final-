"""Shared helpers: seeding, device, GPU-side preprocessing, model, evaluation."""
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import f1_score

CROP = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NUM_CLASSES = 37


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize(x_uint8):
    """uint8 NCHW on any device -> normalized float32."""
    x = x_uint8.float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def center_crop(x, crop=CROP):
    h, w = x.shape[-2:]
    t, l = (h - crop) // 2, (w - crop) // 2
    return x[..., t:t + crop, l:l + crop]


def random_crop_flip(x, crop=CROP):
    """Per-sample random crop + horizontal flip on a uint8 batch (uses global RNG)."""
    n, _, h, w = x.shape
    tops = torch.randint(0, h - crop + 1, (n,)).tolist()
    lefts = torch.randint(0, w - crop + 1, (n,)).tolist()
    flips = (torch.rand(n) < 0.5).tolist()
    out = torch.empty(n, x.shape[1], crop, crop, dtype=x.dtype, device=x.device)
    for i in range(n):
        patch = x[i, :, tops[i]:tops[i] + crop, lefts[i]:lefts[i] + crop]
        out[i] = patch.flip(-1) if flips[i] else patch
    return out


def pretrained_enabled():
    # Set PETS_PRETRAINED=0 only for offline smoke tests of the code path.
    return os.environ.get("PETS_PRETRAINED", "1") != "0"


def make_resnet18(num_classes=NUM_CLASSES):
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained_enabled() else None
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def metrics_from_preds(preds, labels):
    preds, labels = np.asarray(preds), np.asarray(labels)
    return {
        "acc": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


@torch.no_grad()
def predict_images(model, images, idx, device, batch=256):
    """Center-crop evaluation. Returns logits for images[idx]."""
    model.eval()
    use_amp = device.type == "cuda"
    all_logits = []
    for i in range(0, len(idx), batch):
        x = images[idx[i:i + batch]].to(device)
        x = normalize(center_crop(x)).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            all_logits.append(model(x).float())
    return torch.cat(all_logits)

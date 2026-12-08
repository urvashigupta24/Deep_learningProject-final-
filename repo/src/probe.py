"""Baseline: linear probe (logistic regression) on frozen ImageNet ResNet-18 features."""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (center_crop, normalize, make_resnet18, set_seed,
                     metrics_from_preds, NUM_CLASSES)


@torch.no_grad()
def extract_features(images, device, batch=256):
    """512-d penultimate features, center crop, no augmentation. Run once."""
    model = make_resnet18()
    model.fc = nn.Identity()
    model.to(device).eval()
    feats = []
    for i in range(0, len(images), batch):
        x = normalize(center_crop(images[i:i + batch].to(device)))
        feats.append(model(x).float().cpu())
    return torch.cat(feats)


def train_probe(ftr, ytr, fva, yva, fte, yte, cfg, seed, device, steps):
    """Full-batch AdamW on a single linear layer; the final-step model is evaluated
    (no early stopping, same rule as fine-tuning)."""
    set_seed(seed)
    t0 = time.time()
    ftr, ytr = ftr.to(device), ytr.to(device)
    head = nn.Linear(ftr.shape[1], NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(ftr), ytr).backward()
        opt.step()
    with torch.no_grad():
        val_logits = head(fva.to(device))
        val_pred = val_logits.argmax(1).cpu()
        val_loss = F.cross_entropy(val_logits, yva.to(device)).item()
        te_pred = head(fte.to(device)).argmax(1).cpu()
    return {
        "val_acc": metrics_from_preds(val_pred, yva)["acc"],
        "val_loss": val_loss,
        "test_acc": metrics_from_preds(te_pred, yte)["acc"],
        "test_macro_f1": metrics_from_preds(te_pred, yte)["macro_f1"],
        "test_preds": te_pred.tolist(),
        "seconds": time.time() - t0,
    }

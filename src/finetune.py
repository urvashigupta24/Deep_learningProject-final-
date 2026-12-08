"""Proposed method: full end-to-end fine-tuning of ImageNet ResNet-18."""
import time
import torch
import torch.nn.functional as F

from .common import (make_resnet18, normalize, random_crop_flip, set_seed,
                     predict_images, metrics_from_preds)


def train_finetune(images_tv, labels_tv, images_te, labels_te, tr_idx, va_idx,
                   cfg, seed, device, epochs, batch_size):
    """Train all layers with random-crop + flip augmentation, AdamW, cosine decay.
    Evaluates the FINAL-epoch model (no checkpoint picking on validation)."""
    set_seed(seed)
    t0 = time.time()
    use_amp = device.type == "cuda"
    model = make_resnet18().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    tr_idx_t = torch.as_tensor(tr_idx, device=images_tv.device)
    n = len(tr_idx)
    bs = min(batch_size, n)
    steps_per_epoch = n // bs  # drop_last: avoids size-1 batches that break BatchNorm
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for _ in range(epochs):
        model.train()
        perm = tr_idx_t[torch.randperm(n)]
        for b in range(steps_per_epoch):
            idx = perm[b * bs:(b + 1) * bs]
            x = normalize(random_crop_flip(images_tv[idx].to(device)))
            x = x.contiguous(memory_format=torch.channels_last)
            y = labels_tv[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

    va_logits = predict_images(model, images_tv, torch.as_tensor(va_idx), device).cpu()
    va_y = labels_tv[torch.as_tensor(va_idx)].cpu()
    te_logits = predict_images(model, images_te, torch.arange(len(images_te)), device).cpu()
    te_pred = te_logits.argmax(1)
    te_y = labels_te.cpu()
    return {
        "val_acc": metrics_from_preds(va_logits.argmax(1), va_y)["acc"],
        "val_loss": F.cross_entropy(va_logits, va_y).item(),
        "test_acc": metrics_from_preds(te_pred, te_y)["acc"],
        "test_macro_f1": metrics_from_preds(te_pred, te_y)["macro_f1"],
        "test_preds": te_pred.tolist(),
        "seconds": time.time() - t0,
    }

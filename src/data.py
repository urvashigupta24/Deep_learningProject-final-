"""Oxford-IIIT Pet loading. Images are decoded and resized ONCE into a uint8
tensor cache (short side 256, center crop 256x256) so training never touches
JPEG decoding; random 224 crops are taken from the cache on the GPU."""
import json
import os
import torch
import torchvision
from torchvision import transforms as T

CACHE_SIZE = 256


def build_cache(data_root, cache_path, meta_path, size=CACHE_SIZE):
    tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.PILToTensor()])
    out = {}
    classes = None
    for split in ("trainval", "test"):
        ds = torchvision.datasets.OxfordIIITPet(
            root=data_root, split=split, target_types="category",
            download=True, transform=tf)
        classes = ds.classes
        images = torch.empty(len(ds), 3, size, size, dtype=torch.uint8)
        labels = torch.empty(len(ds), dtype=torch.long)
        for i in range(len(ds)):
            x, y = ds[i]
            images[i], labels[i] = x, y
        out[split] = {"images": images, "labels": labels}
        print(f"cached {split}: {len(ds)} images")
    out["classes"] = classes
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(out, cache_path)
    with open(meta_path, "w") as f:
        json.dump({"classes": classes, "test_labels": out["test"]["labels"].tolist()}, f)
    return out


def load_cache(data_root, cache_dir, meta_path):
    cache_path = os.path.join(cache_dir, f"pets_{CACHE_SIZE}.pt")
    if os.path.exists(cache_path) and os.path.exists(meta_path):
        return torch.load(cache_path)
    return build_cache(data_root, cache_path, meta_path)

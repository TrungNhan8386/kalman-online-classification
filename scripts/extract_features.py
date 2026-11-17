"""Extract fixed features of CIFAR-100 (train split) with a randomly initialised ResNet-18.

The paper's "no backbone finetuning" regime uses a randomly initialised ResNet-18 whose
features stay fixed (Sec. 4.2.1), so the readout is a purely linear model. One feature
file is written per seed because the seed also sets the random backbone.
"""
import argparse
import os

import numpy as np
import torch
import yaml
from torchvision import models, transforms
from tqdm import tqdm

from kfoc.data import load_cifar100
from kfoc.seed import set_seed

CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)


def build_backbone(name: str, seed: int):
    """Return a randomly initialised torchvision backbone without its classification head.

    Args:
        name: Backbone name (only "resnet18" is supported).
        seed: Seed of the random initialisation.

    Returns:
        The backbone in eval mode, mapping images to feature vectors.
    """
    if name != "resnet18":
        raise ValueError(f"Unsupported backbone: {name}")
    torch.manual_seed(seed)
    net = models.resnet18(weights=None)
    net.fc = torch.nn.Identity()
    return net.eval()


@torch.no_grad()
def extract(ds, net, label_column: str, batch_size: int):
    """Compute features and labels for a whole Hugging Face split.

    Returns:
        Tuple (features of shape (N, m), labels of shape (N,)).
    """
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)])
    feats, labels = [], []
    for i in tqdm(range(0, len(ds), batch_size)):
        batch = ds[i : i + batch_size]
        x = torch.stack([tf(img.convert("RGB")) for img in batch["img"]])
        feats.append(net(x).numpy().astype(np.float32))
        labels.append(np.asarray(batch[label_column]))
    return np.concatenate(feats), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar100.yaml")
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    os.makedirs(d["features_dir"], exist_ok=True)
    ds = load_cifar100(d["hf_dataset"], "train")
    for seed in cfg["seeds"]:
        path = os.path.join(d["features_dir"], f"train_seed{seed}.npz")
        if os.path.exists(path):
            continue
        set_seed(seed)
        x, y = extract(ds, build_backbone(d["backbone"], seed), d["label_column"], args.batch_size)
        np.savez(path, x=x, y=y)
        print(f"seed {seed}: features {x.shape} -> {path}")


if __name__ == "__main__":
    main()

"""Unstructured magnitude pruning
    python compression/prune.py --model MODEL --sparsity 0.5 --out OUT [--fake]
"""
import argparse
import os

import torch
from safetensors.torch import save_file

from common import keep_16bit, load_base_unet, pack_mask


def prune_(unet, sparsity):
    """Zero the smallest-|w| weights in each prunable layer; returns the names of the pruned weights."""
    pruned = []
    for name, m in unet.named_modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)) and not keep_16bit(name):
            w = m.weight.data.view(-1)
            k = round(w.numel() * sparsity)
            if k:
                w[torch.topk(w.abs().float(), k, largest=False).indices] = 0
            pruned.append(f"{name}.weight")
    return pruned


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="diffusers SDXL folder")
    p.add_argument("--sparsity", type=float, required=True, help="fraction of weights set to zero per layer")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--fake", action="store_true", help="store dense (zeros included) instead of values + mask")
    args = p.parse_args()

    unet = load_base_unet(args.model)
    pruned = prune_(unet, args.sparsity)
    sd = {k: v.contiguous() for k, v in unet.state_dict().items()}
    os.makedirs(args.out, exist_ok=True)
    if args.fake:
        path = os.path.join(args.out, "unet_pruned.safetensors")
        save_file(sd, path)
    else:
        for k in pruned:
            w = sd.pop(k).view(-1)
            mask = w != 0
            sd[f"{k}.values"] = w[mask]
            sd[f"{k}.mask"] = pack_mask(mask)
        path = os.path.join(args.out, "unet_sparse.safetensors")
        save_file(sd, path)
    n_pruned = sum(unet.get_parameter(k).numel() for k in pruned)
    n_zero = sum((unet.get_parameter(k) == 0).sum().item() for k in pruned)
    n_all = sum(t.numel() for t in unet.parameters())
    print(f"{len(pruned)} layers pruned, {n_zero / n_pruned:.3f} of their weights zero "
          f"({n_zero / n_all:.3f} of all UNet parameters); {os.path.getsize(path) / 1e9:.2f} GB written to {path}")


if __name__ == "__main__":
    main()

"""Quality Metrics
"""
import argparse 
import json
import os

import ImageReward as RM
import lpips
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import pil_to_tensor
from transformers import Dinov2Model

DEVICE = "cuda"
DINO_ID = "facebook/dinov2-large"
IR_ID = "ImageReward-v1.0"
LPIPS_NET = "alex"
PSNR_CAP = 100.0  # dB, for identical images
KD_SUBSETS, KD_SUBSET_SIZE = 100, 1000
DINO_TF = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


# --- inputs -------------------------------------------------------------------------------------------------------

def read_prompts(path, num=None):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()][:num]
    ids = [str(r["id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("ids in the prompts file are not unique")
    return rows, ids


def image_paths(rows, dirs):
    """{"real" | "fp" | "quant": [path per row]}; fails early if any image is missing."""
    paths = {k: [os.path.join(d, r[k]) for r in rows] for k, d in dirs.items()}
    for k, ps in paths.items():
        missing = [p for p in ps if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"{len(missing)} {k} images missing, e.g. {missing[0]}")
    return paths


class RealImages(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return DINO_TF(Image.open(self.paths[i]).convert("RGB"))


class ImagePairs(Dataset):
    """fp and quant image of one id, each as full-resolution uint8 tensor + DINOv2 input + ImageReward input."""

    def __init__(self, fp_paths, quant_paths, ir_transform):
        self.fp, self.quant, self.ir_transform = fp_paths, quant_paths, ir_transform

    def __len__(self):
        return len(self.fp)

    def _load(self, path):
        img = Image.open(path).convert("RGB")
        return {"full": pil_to_tensor(img), "dino": DINO_TF(img), "ir": self.ir_transform(img)}

    def __getitem__(self, i):
        fp, quant = self._load(self.fp[i]), self._load(self.quant[i])
        if fp["full"].shape != quant["full"].shape:
            raise ValueError(f"size mismatch: {self.fp[i]} vs {self.quant[i]}")
        return {"fp": fp, "quant": quant, "index": i}


# --- metrics ------------------------------------------------------------------------------------------------------

def dino_features(dino, x):
    return dino(pixel_values=x.to(DEVICE)).pooler_output.float().cpu()


def imagereward(model, images, prompts):
    """Batched version of ImageReward.score(prompt, image) (same computation)."""
    text = model.blip.tokenizer(list(prompts), padding="max_length", truncation=True, max_length=35,
                                return_tensors="pt").to(DEVICE)
    emb = model.blip.visual_encoder(images.to(DEVICE))
    att = torch.ones(emb.shape[:-1], dtype=torch.long, device=DEVICE)
    out = model.blip.text_encoder(text.input_ids, attention_mask=text.attention_mask, encoder_hidden_states=emb,
                                  encoder_attention_mask=att, return_dict=True)
    return ((model.mlp(out.last_hidden_state[:, 0, :].float()) - model.mean) / model.std).flatten().cpu()


def psnr(a, b):
    """per image, uint8 range; capped at PSNR_CAP for identical images."""
    mse = ((a.float() - b.float()) ** 2).mean(dim=(1, 2, 3))
    return (10 * torch.log10(255.0 ** 2 / mse.clamp_min(1e-12))).clamp(max=PSNR_CAP)


def lpips_distance(net, a, b):
    return net(b.float() / 127.5 - 1, a.float() / 127.5 - 1).flatten()


def kd_paired(real, fp, quant, seed=0):
    """KD(fp, real), KD(quant, real) and their difference on identical disjoint-id subsets."""
    n, d = real.shape
    m = min(KD_SUBSET_SIZE, n // 2)
    rng = np.random.default_rng(seed)

    def mmd2(a, b):  # unbiased MMD^2, cubic polynomial kernel
        kaa, kbb, kab = ((x @ y.T / d + 1) ** 3 for x, y in ((a, a), (b, b), (a, b)))
        return ((kaa.sum() - np.trace(kaa)) + (kbb.sum() - np.trace(kbb))) / (m * (m - 1)) - 2 * kab.mean()

    vals = []
    for _ in range(KD_SUBSETS):
        idx = rng.permutation(n)
        r, g = idx[:m], idx[m:2 * m]
        vals.append((mmd2(real[r], fp[g]), mmd2(real[r], quant[g])))
    v = np.array(vals)

    def stat(x):
        return {"mean": float(x.mean()), "std": float(x.std(ddof=1))}

    return {"fp": stat(v[:, 0]), "quant": stat(v[:, 1]), "delta": stat(v[:, 1] - v[:, 0]),
            "subsets": KD_SUBSETS, "subset_size": m}


def summary(x):
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)),
            "sem": float(x.std(ddof=1) / np.sqrt(len(x))), "median": float(np.median(x))}


# --- pipeline -----------------------------------------------------------------------------------------------------

@torch.no_grad()
def real_features(dino, paths, workers):
    loader = DataLoader(RealImages(paths), batch_size=64, num_workers=workers)
    return torch.cat([dino_features(dino, x) for x in loader]).numpy().astype(np.float64)


@torch.no_grad()
def score_pairs(dino, ir_model, lpips_net, paths, prompts, batch_size, workers):
    """Per-sample values for all fp/quant pairs: DINOv2 features, ImageReward, PSNR, LPIPS."""
    out = {k: [] for k in ("dino_fp", "dino_quant", "ir_fp", "ir_quant", "psnr", "lpips")}
    loader = DataLoader(ImagePairs(paths["fp"], paths["quant"], ir_model.preprocess),
                        batch_size=batch_size, num_workers=workers)
    for b, batch in enumerate(loader):
        batch_prompts = [prompts[i] for i in batch["index"].tolist()]
        for key in ("fp", "quant"):
            out[f"dino_{key}"].append(dino_features(dino, batch[key]["dino"]))
            out[f"ir_{key}"].append(imagereward(ir_model, batch[key]["ir"], batch_prompts))
        fp, quant = batch["fp"]["full"].to(DEVICE), batch["quant"]["full"].to(DEVICE)
        out["psnr"].append(psnr(fp, quant).cpu())
        out["lpips"].append(lpips_distance(lpips_net, fp, quant).cpu())
        if b % 20 == 0:
            print(f"  pairs {min((b + 1) * batch_size, len(prompts))}/{len(prompts)}", flush=True)
    out = {k: torch.cat(v).numpy() for k, v in out.items()}
    out["dino_fp"], out["dino_quant"] = out["dino_fp"].astype(np.float64), out["dino_quant"].astype(np.float64)
    return out


def print_table(result):
    k, i = result["kd_dinov2"], result["imagereward"]
    print(f"\n{'':14}{'fp':>10}{'quant':>10}{'delta':>10}{'± ':>9}")
    print(f"{'ImageReward':14}{i['fp']['mean']:>10.3f}{i['quant']['mean']:>10.3f}"
          f"{i['delta']['mean']:>+10.3f}{i['delta']['sem']:>9.3f}  (sem)")
    print(f"{'KD-DINOv2':14}{k['fp']['mean']:>10.4f}{k['quant']['mean']:>10.4f}"
          f"{k['delta']['mean']:>+10.4f}{k['delta']['std']:>9.4f}  (std over subsets)")
    print(f"{'PSNR [dB]':14}{'':>10}{result['psnr']['mean']:>10.2f}")
    print(f"{'LPIPS':14}{'':>10}{result['lpips']['mean']:>10.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", required=True)
    p.add_argument("--fp", required=True)
    p.add_argument("--quant", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True, help="results JSON (per-sample values go to the .npz next to it)")
    p.add_argument("--num", type=int, default=None, help="use only the first N lines of the prompts file")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    rows, ids = read_prompts(args.prompts, args.num)
    paths = image_paths(rows, {"real": args.real, "fp": args.fp, "quant": args.quant})
    print(f"{len(rows)} samples", flush=True)

    dino = Dinov2Model.from_pretrained(DINO_ID).to(DEVICE).eval()
    ir_model = RM.load(IR_ID, device=DEVICE).eval()
    lpips_net = lpips.LPIPS(net=LPIPS_NET, verbose=False).to(DEVICE).eval()

    real = real_features(dino, paths["real"], args.workers)
    print("real features done", flush=True)
    s = score_pairs(dino, ir_model, lpips_net, paths, [r["prompt"] for r in rows], args.batch_size, args.workers)

    result = {
        "num_samples": len(rows),
        "inputs": {k: getattr(args, k) for k in ("real", "fp", "quant", "prompts")},
        "imagereward": {"fp": summary(s["ir_fp"]), "quant": summary(s["ir_quant"]),
                        "delta": summary(s["ir_quant"] - s["ir_fp"])},
        "kd_dinov2": kd_paired(real, s["dino_fp"], s["dino_quant"]),
        "psnr": summary(s["psnr"]),
        "lpips": summary(s["lpips"]),
        "settings": {"dinov2": DINO_ID, "imagereward": IR_ID, "lpips": LPIPS_NET, "psnr_cap_db": PSNR_CAP},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    np.savez(os.path.splitext(args.out)[0] + ".npz", ids=np.array(ids), ir_fp=s["ir_fp"], ir_quant=s["ir_quant"],
             psnr=s["psnr"], lpips=s["lpips"], dino_real=real.astype(np.float32),
             dino_fp=s["dino_fp"].astype(np.float32), dino_quant=s["dino_quant"].astype(np.float32))

    print_table(result)
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()

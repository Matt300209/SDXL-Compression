"""
    python compression/dequantize.py --model MODEL --quantized Quantized_model --out OUT
"""
import argparse
import os
import shutil

import torch

from common import load_base_unet, load_unet

LINKED = ["text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "vae", "scheduler"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--quantized", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    qunet = load_unet(args.quantized, args.model, device="cpu")
    unet = load_base_unet(args.model, device="cpu")
    n = 0
    for name, m in qunet.named_modules():
        if getattr(m, "qweight", None) is not None:  # quanto QLinear / QConv2d
            unet.get_submodule(name).weight.data.copy_(m.qweight.dequantize().to(torch.float16))
            n += 1

    os.makedirs(args.out, exist_ok=True)
    unet.save_pretrained(os.path.join(args.out, "unet"))  # fp16, no variant suffix
    shutil.copy(os.path.join(args.model, "model_index.json"), args.out)
    for name in LINKED:
        link = os.path.join(args.out, name)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(args.model, name)), link)
    print(f"{n} weights dequantized, written to {args.out}", flush=True)


if __name__ == "__main__":
    main()
